"""离线冒烟脚本：验证 Plan 模型与 Verifier 的约束检查。

不依赖 pytest / pydantic / 任何 API Key，直接 python scripts/smoke_plan_verifier.py 运行。
用于在装依赖前先确认逻辑正确，也可作为答辩时的演示脚本。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.travel.plan import DayPlan, Plan, PlanItem, TransportLeg  # noqa: E402
from app.core.travel.verifier import verify_plan  # noqa: E402

CANDIDATES = [
    {"name": "宽窄巷子"},
    {"name": "武侯祠"},
    {"name": "杜甫草堂"},
    {"name": "成都大熊猫繁育研究基地"},
]

ROUTES = [
    {"origin": "宽窄巷子", "destination": "武侯祠", "duration_min": 25},
    {"origin": "武侯祠", "destination": "成都大熊猫繁育研究基地", "duration_min": 45},
]


def build_conflicting_plan() -> Plan:
    """构造一份"典型冲突"行程：时间重叠、通勤不足、闭馆前到达、幻觉景点、重复游览、超预算。"""
    day1 = DayPlan(
        day=1,
        date="2027-01-04",  # 周一，杜甫草堂标注周一闭馆
        items=[
            PlanItem(day=1, start="08:00", end="09:30", poi_name="杜甫草堂",
                     category="景点", cost=50, opening_hours="09:00-17:00（周一闭馆）"),
            # 与上一项首尾相接但需要 25 分钟车程 → 通勤不足
            PlanItem(day=1, start="09:30", end="11:00", poi_name="宽窄巷子",
                     category="景点", cost=0, transport=TransportLeg(
                         mode="drive", duration_min=25, origin="杜甫草堂", destination="宽窄巷子")),
            # 与宽窄巷子时间重叠（11:00 前开始）→ 时间重叠
            PlanItem(day=1, start="10:45", end="12:00", poi_name="武侯祠",
                     category="景点", cost=60),
            # 候选集中没有"锦里夜市" → 幻觉景点；且没有交通段 → 交通信息缺失
            PlanItem(day=1, start="12:00", end="13:30", poi_name="锦里夜市",
                     category="美食", cost=80),
        ],
    )
    day2 = DayPlan(
        day=2,
        date="2027-01-05",
        items=[
            # 跨天重复
            PlanItem(day=2, start="09:00", end="10:30", poi_name="宽窄巷子",
                     category="景点", cost=0),
            PlanItem(day=2, start="10:30", end="13:00", poi_name="成都大熊猫繁育研究基地",
                     category="景点", cost=55, opening_hours="07:30-18:00"),
        ],
    )
    return Plan(
        destination="成都",
        days=[day1, day2],
        budget_limit=200,
        preferences={"interests": ["美食", "大熊猫"], "start_date": "2027-01-04"},
    )


def main() -> int:
    plan = build_conflicting_plan()
    result = verify_plan(plan, candidates=CANDIDATES, routes=ROUTES)

    print("=" * 72)
    print(f"行程项 {result.checked_items} 个，天数 {result.checked_days} 天")
    print(f"错误 {len(result.errors)} 条，提醒 {len(result.warnings)} 条，通过={result.passed}")
    print("=" * 72)
    for v in result.violations:
        print(" ", v)
    print("-" * 72)
    print("按规则统计:", result.count_by_code())
    print("-" * 72)
    print("给规划 Agent 的修订依据：")
    for line in result.as_prompt_lines(limit=6):
        print("  ·", line)

    # ---- 渲染与序列化自检 ----
    md = plan.to_markdown()
    assert "## 📅 每日详细计划" in md, "Markdown 缺少每日计划段"
    assert "Day 1（1月4日 周一）" in md, "Markdown 日期标签不正确"
    assert "## 💰 预算拆分" in md, "Markdown 缺少预算段"

    restored = Plan.from_dict(plan.to_dict())
    assert restored.item_count() == plan.item_count(), "序列化往返丢失行程项"
    assert restored.days[0].items[1].transport.duration_min == 25, "交通段未正确还原"

    expected = {
        "TIME_OVERLAP", "OPENING_HOURS", "TRAVEL_INFEASIBLE",
        "POI_UNKNOWN", "POI_DUPLICATE", "BUDGET_EXCEEDED", "TRANSPORT_MISSING",
    }
    missing = expected - set(result.count_by_code())
    assert not missing, f"以下规则未被触发: {missing}"
    assert not result.passed, "存在 error 时 passed 应为 False"

    # ---- 第二组：单日过载 + 预算分项不一致 ----
    overload_plan = Plan(
        destination="成都",
        budget_limit=1000,
        budget={"transport": 100, "accommodation": 200, "total": 400},  # 分项 300 ≠ 总计 400
        days=[
            DayPlan(day=1, date="2027-01-06", items=[
                PlanItem(day=1, start="08:00", end="09:00", poi_name="杜甫草堂"),
                PlanItem(day=1, start="20:00", end="21:00", poi_name="武侯祠"),
            ])
        ],
    )
    overload = verify_plan(overload_plan, candidates=CANDIDATES, routes=[])
    print("-" * 72)
    print(f"第二组：错误 {len(overload.errors)} 条，提醒 {len(overload.warnings)} 条")
    for v in overload.violations:
        print(" ", v)
    for code in ("DAY_OVERLOAD", "BUDGET_INCONSISTENT"):
        assert overload.has(code), f"第二组未触发 {code}"

    print("-" * 72)
    print(f"✅ 冒烟检查通过：{len(expected)} 类约束全部按预期触发，序列化与渲染正常")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
