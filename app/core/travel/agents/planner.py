"""规划 Agent：把「偏好 + POI + 路线 + 天气 + 预算」转成结构化 ``Plan``。

与旧版 ``itinerary_synthesizer`` 的差别：
- 旧版：LLM 直接输出 Markdown，时间、交通、费用都由模型自由发挥，无法校验；
- 新版：LLM 只负责「选景点 + 排时段 + 给理由」，输出结构化 JSON，
  之后统一由 ``verifier`` 做确定性校验，违规项回传本节点修订。

两条生成路径：
- ``_plan_with_llm``：LLM 结构化输出（需要 ModelRouter）；
- ``build_deterministic_plan``：纯规则拼装（无 LLM / LLM 失败时兜底，也是实验基线）。

修订闭环由 ``graph.py`` 的条件边驱动：本节点通过 ``state["verify_result"]``
拿到上一轮违规清单，把它作为「必须修正的问题」写进提示词。
"""

from __future__ import annotations

import json
import time
from typing import Any

from langchain_core.runnables import RunnableConfig
from loguru import logger
from pydantic import BaseModel, Field

from app.config import get_settings
from app.core.travel.plan import (
    DayPlan,
    Plan,
    PlanItem,
    TransportLeg,
    date_after,
    fmt_hhmm,
    parse_hhmm,
)

# 默认停留时长与票价（无外部票价数据时的估算口径，论文中需说明）
STAY_MINUTES = {"景点": 120, "博物馆": 90, "美食": 60, "公园": 90}
DEFAULT_STAY = 90
DEFAULT_PRICE = {"景点": 60.0, "博物馆": 30.0, "美食": 80.0, "公园": 0.0}
DEFAULT_PRICE_OTHER = 40.0

MAX_ITEMS_PER_DAY = 4
DAY_START = 9 * 60          # 09:00
DAY_END_LIMIT = 21 * 60     # 最晚 21:00 收尾


# ---------------------------------------------------------------- LLM Schema


class PlannedItem(BaseModel):
    """LLM 输出的单个行程项。"""

    poi_name: str = Field(description="景点名称，必须来自候选景点列表，不得编造")
    start: str = Field(description="开始时间，24 小时制 HH:MM，如 09:00")
    end: str = Field(description="结束时间，24 小时制 HH:MM，必须晚于开始时间")
    category: str = Field(default="", description="类别，如 景点/博物馆/美食")
    cost: float = Field(default=0, description="预计花费（元），不确定时填 0")
    note: str = Field(default="", description="一句话说明，如预约要求、游览重点")


class PlannedDay(BaseModel):
    """LLM 输出的一天。"""

    date: str | None = Field(default=None, description="该天日期 YYYY-MM-DD，未知填 null")
    items: list[PlannedItem] = Field(default_factory=list, description="该天的行程项，按时间顺序")
    lodging: str | None = Field(default=None, description="住宿区域或酒店，未知填 null")


class StructuredPlan(BaseModel):
    """LLM 结构化输出的整体行程。"""

    days: list[PlannedDay] = Field(default_factory=list, description="按天排列的行程")
    summary: str = Field(default="", description="两三句话概括行程思路与地理分布")
    notes: list[str] = Field(default_factory=list, description="注意事项，3 条以内")


PLANNER_SYSTEM_PROMPT = """你是行程规划师，需要在硬约束下排出可执行的行程。

必须遵守：
1. 只能使用「候选景点」列表中的地点，不得编造或使用列表之外的地点；
2. 每个行程项给出 24 小时制 HH:MM 的开始与结束时间，前一项结束到后一项开始之间，
   必须留出足够的交通时间（参见「已知路线耗时」，未给出的按同城 20 分钟估算）；
3. 景点开放时段必须包含行程的起止时间，闭馆日不要安排（参见候选景点的开放时段字段）；
4. 每天安排 2—4 个行程项，全天从第一项开始到最后一项结束不超过 10 小时；
5. 全程花费合计不得超过用户预算（预算为 0 表示不限）；
6. 行程项按时间从早到晚排列，同一天内时间不得重叠。

输出要求：只输出结构化数据，不要解释过程。"""


# ---------------------------------------------------------------- 节点入口


async def plan_node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
    """规划节点：生成或修订结构化行程。

    修订轮次由 ``state["revision_round"]`` 决定，上一轮的违规清单在
    ``state["verify_result"]`` 中，会作为修订要求写进提示词。
    """
    prefs = state.get("preferences", {}) or {}
    pois = state.get("pois", []) or []
    routes = state.get("routes", []) or []
    round_no = int(state.get("revision_round", 0) or 0)
    feedback = state.get("verify_result") if round_no > 0 else None

    llm = (config.get("configurable") or {}).get("llm")
    settings = get_settings()

    plan: Plan | None = None
    mode = "deterministic"
    t0 = time.perf_counter()

    if llm is not None and getattr(settings, "plan_llm_enabled", True) and pois:
        try:
            plan = await _plan_with_llm(state, config, llm, feedback)
            mode = "llm"
        except Exception as exc:  # noqa: BLE001 - 任何 LLM 异常都退回规则路径
            logger.warning("结构化规划失败，退回规则拼装: {}", exc)

    if plan is None:
        plan = build_deterministic_plan(prefs, pois, routes, feedback)

    _attach_metadata(plan, pois, routes)
    duration_ms = round((time.perf_counter() - t0) * 1000)

    logger.info(
        "规划完成: 模式={}, 轮次={}, {} 天 / {} 个行程项, 耗时 {}ms",
        mode, round_no + 1, len(plan.days), plan.item_count(), duration_ms,
    )
    return {
        "plan": plan.to_dict(),
        "plan_meta": {
            "mode": mode,
            "round": round_no + 1,
            "duration_ms": duration_ms,
            "items": plan.item_count(),
        },
    }


async def render_node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
    """渲染节点：结构化 Plan → Markdown（保持原输出格式与引用来源）。"""
    plan = Plan.from_dict(state.get("plan") or {})
    tips = state.get("tips", []) or []
    markdown = plan.to_markdown() if plan.item_count() else _empty_plan_text(state)
    return {"itinerary": _append_tips_footer(markdown, tips)}


# ---------------------------------------------------------------- LLM 路径


async def _plan_with_llm(
    state: dict[str, Any],
    config: RunnableConfig,
    llm: Any,
    feedback: dict[str, Any] | None,
) -> Plan:
    prefs = state.get("preferences", {}) or {}
    context = _build_context(state)
    if feedback and feedback.get("violations"):
        context += "\n\n## 上一轮校验发现的问题（必须逐条修正）\n"
        context += "\n".join(
            f"{i}. [{v.get('code')}] {v.get('message')}"
            for i, v in enumerate(feedback["violations"][:12], start=1)
        )

    messages = [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": context},
    ]
    structured: StructuredPlan = await llm.ainvoke_structured(
        messages, StructuredPlan, temperature=0.2
    )

    days: list[DayPlan] = []
    for idx, raw_day in enumerate(structured.days, start=1):
        day = DayPlan(
            day=idx,
            date=raw_day.date or date_after(prefs.get("start_date"), idx - 1),
            lodging=raw_day.lodging,
        )
        for raw_item in raw_day.items:
            day.items.append(
                PlanItem(
                    day=idx,
                    start=_safe_time(raw_item.start, "09:00"),
                    end=_safe_time(raw_item.end, "10:30"),
                    poi_name=raw_item.poi_name.strip(),
                    category=raw_item.category,
                    cost=float(raw_item.cost or 0),
                    notes=raw_item.note,
                )
            )
        days.append(day)

    return Plan(
        destination=str(prefs.get("destination") or ""),
        days=days,
        budget_limit=float(prefs.get("budget") or 0),
        preferences=dict(prefs),
        summary=structured.summary,
        notes=list(structured.notes),
    )


def _build_context(state: dict[str, Any]) -> str:
    prefs = state.get("preferences", {}) or {}
    pois = state.get("pois", []) or []
    routes = state.get("routes", []) or []
    weather = state.get("weather", []) or []
    budget = state.get("budget", {}) or {}
    tips = state.get("tips", []) or []

    parts = [
        "## 用户需求\n" + json.dumps(prefs, ensure_ascii=False, indent=2),
        "## 候选景点（只能从这里选）",
    ]
    for i, poi in enumerate(pois[:20], start=1):
        parts.append(
            f"{i}. {poi.get('name', '')}｜类别: {poi.get('category', '-')}｜"
            f"评分: {poi.get('rating', 'N/A')}｜开放时段: {poi.get('opening_hours') or '未知'}"
        )

    if routes:
        parts.append("## 已知路线耗时")
        for r in routes[:20]:
            parts.append(
                f"- {r.get('origin')} → {r.get('destination')}: "
                f"{float(r.get('duration_min') or 0):.0f} 分钟"
            )

    if weather:
        parts.append("## 天气预报")
        for w in weather:
            parts.append(
                f"- {w.get('date')}: {w.get('condition')}，"
                f"{w.get('temp_min')}~{w.get('temp_max')}℃，降水 {w.get('precipitation_prob')}%"
            )

    if budget:
        parts.append("## 预算估算\n" + json.dumps(budget, ensure_ascii=False))

    if tips:
        parts.append("## 本地攻略摘录")
        for t in tips[:5]:
            parts.append(f"- [{t.get('citation')}] {str(t.get('text'))[:150]}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------- 规则路径


def build_deterministic_plan(
    prefs: dict[str, Any],
    pois: list[dict[str, Any]],
    routes: list[dict[str, Any]] | None = None,
    feedback: dict[str, Any] | None = None,
) -> Plan:
    """无 LLM 时的规则拼装：最近邻排序 + 按天切分 + 固定时段。

    同时作为实验中的「规则基线」：遵守时间与通勤约束，但不做内容层面的取舍。
    """
    days_needed = max(1, int(prefs.get("days") or 2))
    start_date = prefs.get("start_date")
    budget_limit = float(prefs.get("budget") or 0)

    candidates = _dedup_pois(pois)

    ordered = _nearest_neighbor_chain(candidates, routes or [])
    day_groups = _split_days(ordered, days_needed)
    route_map = _route_map(routes or [])

    days: list[DayPlan] = []
    for idx, group in enumerate(day_groups, start=1):
        day = DayPlan(day=idx, date=date_after(start_date, idx - 1))
        cursor = DAY_START
        prev_poi: dict[str, Any] | None = None
        for poi in group:
            category = str(poi.get("category") or "")
            stay = STAY_MINUTES.get(category, DEFAULT_STAY)
            if prev_poi is not None:
                leg_min = _lookup_minutes(prev_poi, poi, route_map)
                cursor += max(leg_min, 0)
            start, end = cursor, cursor + stay
            if end > DAY_END_LIMIT:
                break
            item = PlanItem(
                day=idx,
                start=fmt_hhmm(start),
                end=fmt_hhmm(end),
                poi_name=str(poi.get("name") or ""),
                category=category,
                cost=_estimate_cost(category),
                opening_hours=poi.get("opening_hours"),
            )
            day.items.append(item)
            if prev_poi is not None and len(day.items) >= 2:
                day.items[-1].transport = TransportLeg(
                    mode="transit",
                    duration_min=float(_lookup_minutes(prev_poi, poi, route_map)),
                    origin=str(prev_poi.get("name") or ""),
                    destination=str(poi.get("name") or ""),
                )
            cursor = end + 15  # 15 分钟缓冲
            prev_poi = poi
        if day.items:
            days.append(day)

    if not days:  # 没有任何可用景点时给一个空计划，交给上层降级
        days = [DayPlan(day=1, date=date_after(start_date, 0))]

    return Plan(
        destination=str(prefs.get("destination") or ""),
        days=days,
        budget_limit=budget_limit,
        preferences=dict(prefs),
        notes=[],
    )


def _dedup_pois(pois: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for poi in pois:
        name = str(poi.get("name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        result.append(poi)
    # 评分高的优先
    return sorted(result, key=lambda p: -(float(p.get("rating") or 0)))


def _nearest_neighbor_chain(
    pois: list[dict[str, Any]],
    routes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """从评分最高的点出发，按「最近邻」串成一条线路，减少折返。"""
    if len(pois) <= 1:
        return list(pois)
    route_map = _route_map(routes)
    remaining = list(pois)
    chain = [remaining.pop(0)]
    while remaining:
        last = chain[-1]
        remaining.sort(key=lambda p: _lookup_minutes(last, p, route_map))
        chain.append(remaining.pop(0))
    return chain


def _split_days(chain: list[dict[str, Any]], days_needed: int) -> list[list[dict[str, Any]]]:
    """按每天上限切分，尽量平均分配。"""
    if not chain:
        return [[] for _ in range(days_needed)]
    per_day = max(1, min(MAX_ITEMS_PER_DAY, -(-len(chain) // days_needed)))
    groups: list[list[dict[str, Any]]] = []
    for i in range(0, len(chain), per_day):
        groups.append(chain[i:i + per_day])
    while len(groups) < days_needed:
        groups.append([])
    return groups[:days_needed]


def _route_map(routes: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    mapping: dict[tuple[str, str], float] = {}
    for r in routes:
        o = str(r.get("origin") or "")
        d = str(r.get("destination") or "")
        try:
            minutes = float(r.get("duration_min") or 0)
        except (TypeError, ValueError):
            continue
        if not o or not d or minutes <= 0:
            continue
        for key in ((o, d), (d, o)):
            if key not in mapping or minutes < mapping[key]:
                mapping[key] = minutes
    return mapping


def _lookup_minutes(
    origin: dict[str, Any],
    destination: dict[str, Any],
    route_map: dict[tuple[str, str], float],
) -> float:
    """优先用真实路线，缺失时按坐标直线距离估算（同城 2 分钟/公里 + 5 分钟）。"""
    key = (str(origin.get("name") or ""), str(destination.get("name") or ""))
    if key in route_map:
        return route_map[key]
    distance = _haversine_km(origin, destination)
    if distance is None:
        return 20.0
    return round(distance * 2.0 + 5.0, 1)


def _haversine_km(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    try:
        lat1, lon1 = float(a.get("lat")), float(a.get("lon"))
        lat2, lon2 = float(b.get("lat")), float(b.get("lon"))
    except (TypeError, ValueError):
        return None
    if not (-90 <= lat1 <= 90 and -90 <= lat2 <= 90):
        return None
    from math import asin, cos, radians, sin, sqrt

    r = 6371.0
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    h = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * r * asin(sqrt(h))


# ---------------------------------------------------------------- 元数据补全


def _attach_metadata(
    plan: Plan,
    pois: list[dict[str, Any]],
    routes: list[dict[str, Any]],
) -> None:
    """用 POI 元数据补全开放时段，用路线数据补全/校正交通段。"""
    poi_map = {str(p.get("name") or ""): p for p in pois}
    route_map = _route_map(routes)

    for day in plan.days:
        prev: PlanItem | None = None
        for item in day.sorted_items():
            poi = poi_map.get(item.poi_name)
            if poi and not item.opening_hours:
                item.opening_hours = poi.get("opening_hours")
            if prev is not None:
                minutes = _lookup_minutes(
                    poi_map.get(prev.poi_name, {"name": prev.poi_name}),
                    poi or {"name": item.poi_name},
                    route_map,
                )
                if item.transport is None or item.transport.duration_min <= 0:
                    item.transport = TransportLeg(
                        mode="transit",
                        duration_min=float(minutes),
                        origin=prev.poi_name,
                        destination=item.poi_name,
                    )
            prev = item
        day.items = day.sorted_items()


def _estimate_cost(category: str) -> float:
    return DEFAULT_PRICE.get(category, DEFAULT_PRICE_OTHER)


def _safe_time(value: Any, default: str) -> str:
    parsed = parse_hhmm(value) if value else None
    return fmt_hhmm(parsed) if parsed is not None else default


def _append_tips_footer(itinerary: str, tips: list[dict[str, Any]]) -> str:
    """行程尾部标注攻略引用来源（与旧版行为一致）。"""
    if not tips:
        return itinerary
    citations = "、".join(dict.fromkeys(t.get("citation", "") for t in tips[:5] if t.get("citation")))
    return itinerary + (f"\n\n---\n\n> 📚 攻略参考来源：{citations}\n" if citations else "")


def _empty_plan_text(state: dict[str, Any]) -> str:
    prefs = state.get("preferences", {}) or {}
    dest = prefs.get("destination") or "目的地"
    return (
        f"## ⚠️ 未能生成行程\n\n"
        f"目的地「{dest}」暂时没有检索到可用景点，请稍后重试或更换目的地。\n"
    )
