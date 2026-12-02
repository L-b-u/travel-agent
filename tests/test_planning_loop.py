"""结构化规划闭环的离线测试：规划 → 校验 → 修订 → 渲染。

全部用例不联网、不调用真实 LLM：
- 规划走 ``plan_llm_enabled=False`` 的规则拼装；
- 外部数据（高德/天气）由 conftest 的 ``stub_external_tools`` 打桩。
"""

from types import SimpleNamespace

import pytest

from app.core.travel.agents.planner import build_deterministic_plan
from app.core.travel.plan import Plan
from app.core.travel.verifier import verify_plan

PREFS = {
    "destination": "杭州",
    "days": 2,
    "budget": 1000,
    "interests": ["景点", "美食"],
    "start_date": "2026-12-05",
}


def stub_settings(**overrides):
    """构造配置替身（只含被读取的字段）。"""
    base = {
        "plan_verify_enabled": True,
        "plan_llm_enabled": False,
        "plan_max_revise_rounds": 1,
        "agent_research_enabled": False,
        "amap_api_key": "",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture(autouse=True)
def _reset_graph():
    from app.core.travel.graph import reset_travel_graph

    reset_travel_graph()
    yield
    reset_travel_graph()


# ---------------------------------------------------------------- 规则规划器


class TestDeterministicPlanner:
    def test_basic_structure(self, fake_pois):
        plan = build_deterministic_plan(PREFS, fake_pois)
        assert len(plan.days) == 2
        assert plan.item_count() >= 2
        assert all(day.items for day in plan.days)
        assert all(len(day.items) <= 4 for day in plan.days)

    def test_days_have_dates(self, fake_pois):
        plan = build_deterministic_plan(PREFS, fake_pois)
        assert plan.days[0].date == "2026-12-05"
        assert plan.days[1].date == "2026-12-06"

    def test_no_time_overlap(self, fake_pois):
        plan = build_deterministic_plan(PREFS, fake_pois)
        result = verify_plan(plan, candidates=fake_pois, budget_limit=1000)
        assert not result.has("TIME_OVERLAP")

    def test_transport_attached_for_consecutive_items(self, fake_pois):
        plan = build_deterministic_plan(PREFS, fake_pois)
        for day in plan.days:
            for i, item in enumerate(day.sorted_items()):
                if i == 0:
                    assert item.transport is None
                else:
                    assert item.transport is not None
                    assert item.transport.duration_min > 0

    def test_plan_passes_verification_within_budget(self, fake_pois):
        plan = build_deterministic_plan(PREFS, fake_pois)
        result = verify_plan(plan, candidates=fake_pois, budget_limit=1000)
        assert result.passed, f"规则规划应满足约束，实际违规: {[str(v) for v in result.errors]}"

    def test_empty_pois_gives_empty_plan(self):
        plan = build_deterministic_plan(PREFS, [])
        assert plan.item_count() == 0
        assert len(plan.days) == 1

    def test_duplicate_pois_deduped(self, fake_pois):
        plan = build_deterministic_plan(PREFS, fake_pois + fake_pois)
        names = plan.poi_names()
        assert len(names) == len(set(names))


# ---------------------------------------------------------------- 图与闭环


class TestStructuredGraph:
    def test_graph_can_be_built(self):
        from app.core.travel.graph import build_travel_graph

        assert build_travel_graph(use_structured_planning=True) is not None
        assert build_travel_graph(use_structured_planning=False) is not None

    @pytest.mark.asyncio
    async def test_end_to_end_passes_and_renders(self, monkeypatch, stub_external_tools):
        settings = stub_settings()
        monkeypatch.setattr("app.core.travel.agents.planner.get_settings", lambda: settings)
        monkeypatch.setattr("app.core.travel.graph.get_settings", lambda: settings)

        from app.core.travel.graph import run_travel_agent

        state = await run_travel_agent("想去杭州玩2天，预算1000元，喜欢博物馆和美食", session_id="ok")

        assert state["plan"]["days"], "应产出结构化行程"
        assert state["verify_result"], "应写入校验结果"
        assert state["verify_result"]["passed"] is True
        assert "## 📅 每日详细计划" in state["itinerary"]
        assert state["revision_round"] == 1, "一次通过时不应触发修订"

    @pytest.mark.asyncio
    async def test_revision_loop_stops_at_limit(self, monkeypatch, stub_external_tools):
        settings = stub_settings(plan_max_revise_rounds=1)
        monkeypatch.setattr("app.core.travel.agents.planner.get_settings", lambda: settings)
        monkeypatch.setattr("app.core.travel.graph.get_settings", lambda: settings)

        from app.core.travel.graph import run_travel_agent

        # 预算压到 50 元，规则规划必然超支 → 校验不通过 → 进入修订
        state = await run_travel_agent("想去杭州玩2天，预算50元", session_id="loop")

        assert state["verify_result"]["passed"] is False
        assert state["verify_result"]["count_by_code"].get("BUDGET_EXCEEDED")
        # 1 次初规划 + 1 次修订 = 2 轮
        assert state["revision_round"] == 2
        assert "## 📅 每日详细计划" in state["itinerary"], "达到轮次上限后仍应交付行程"

    @pytest.mark.asyncio
    async def test_no_llm_still_produces_itinerary(self, monkeypatch, stub_external_tools):
        settings = stub_settings(plan_verify_enabled=True, plan_llm_enabled=True)
        monkeypatch.setattr("app.core.travel.agents.planner.get_settings", lambda: settings)
        monkeypatch.setattr("app.core.travel.graph.get_settings", lambda: settings)

        from app.core.travel.graph import run_travel_agent

        # llm=None 时应走规则拼装，不抛异常
        state = await run_travel_agent("去杭州两天", session_id="no-llm")
        assert state["plan_meta"]["mode"] == "deterministic"
        assert state["itinerary"]


# ---------------------------------------------------------------- LLM 路径


class _ScriptedLLM:
    """按调用顺序返回不同结构化结果的假 LLM，用于验证"违规回传修订"。"""

    def __init__(self, results):
        self._results = list(results)
        self.calls = 0

    async def ainvoke_structured(self, messages, schema, **kwargs):
        self.calls += 1
        return self._results.pop(0)

    async def ainvoke(self, messages, **kwargs):  # pragma: no cover
        raise AssertionError("规划节点不应调用纯文本接口")


def _structured_plan(*names):
    from app.core.travel.agents.planner import PlannedDay, PlannedItem, StructuredPlan

    return StructuredPlan(
        days=[PlannedDay(items=[
            PlannedItem(poi_name=n, start="09:00", end="10:30", category="景点", cost=0)
            for n in names
        ])],
        summary="测试用行程",
    )


class TestLLMPlanner:
    @pytest.mark.asyncio
    async def test_hallucinated_poi_triggers_revision(self, monkeypatch):
        settings = stub_settings(plan_llm_enabled=True, plan_max_revise_rounds=1)
        monkeypatch.setattr("app.core.travel.agents.planner.get_settings", lambda: settings)
        monkeypatch.setattr("app.core.travel.graph.get_settings", lambda: settings)

        from app.core.travel.agents.planner import plan_node
        from app.core.travel.graph import build_travel_graph

        llm = _ScriptedLLM([
            _structured_plan("不存在的景点"),   # 第一轮：幻觉景点
            _structured_plan("西湖风景区"),     # 修订后：合法景点
        ])
        state = {
            "preferences": PREFS,
            "pois": [
                {"name": "西湖风景区", "category": "旅游景点", "rating": 4.8,
                 "lat": 30.24, "lon": 120.15},
            ],
            "routes": [],
            "weather": [],
            "budget": {},
            "tips": [],
        }
        first = await plan_node(state, {"configurable": {"llm": llm}})
        state.update(first)

        from app.core.travel.graph import verify_node

        verified = await verify_node(state, {})
        state.update(verified)
        assert verified["verify_result"]["passed"] is False
        assert "POI_UNKNOWN" in verified["verify_result"]["count_by_code"]

        # 修订轮：把上一轮违规清单交给规划节点
        second = await plan_node(state, {"configurable": {"llm": llm}})
        assert second["plan_meta"]["round"] == 2
        plan = Plan.from_dict(second["plan"])
        result = verify_plan(plan, candidates=state["pois"], budget_limit=1000)
        assert result.passed, "修订后应使用候选集中的景点"
        assert build_travel_graph(use_structured_planning=True) is not None
