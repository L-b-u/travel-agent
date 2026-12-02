"""行程约束校验器（确定性，不调用 LLM）。

职责：接收结构化行程 ``Plan`` 与外部事实（候选景点、路线耗时、预算上限），
逐条检查硬约束与软约束，输出结构化违规清单 ``Violation``。

为什么必须确定性：
- 论文需要可复现、可统计的指标（违约率、幻觉率、预算偏差），LLM 打分给不出；
- 校验结果要回传给规划环节作为修订依据，语义必须稳定；
- 可离线测试，不依赖任何 API Key。

检查项（code）：
    TIME_OVERLAP        同行程项时间重叠（error）
    OPENING_HOURS       超出开放时段或在闭馆日到访（error）
    TRAVEL_INFEASIBLE   两景点之间的通勤时间不足（error）
    POI_UNKNOWN         行程中的景点不在候选集内（error，即"幻觉景点"）
    POI_DUPLICATE       同一景点重复安排（跨天 warning，同一天 error）
    DAY_OVERLOAD        单日行程时长超出上限（warning）
    BUDGET_EXCEEDED     行程合计费用超出预算上限（error）
    BUDGET_INCONSISTENT 预算分项之和与总计不符（warning）
    TRANSPORT_MISSING   相邻行程项之间缺少交通信息（warning）
    EMPTY_DAY           某天没有任何行程项（warning）
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from app.core.travel.plan import (
    DayPlan,
    Plan,
    PlanItem,
    parse_opening_hours,
    weekday_of,
)

# 严重级别
ERROR = "error"
WARNING = "warning"

# 单日行程时长上限（分钟）：默认 10 小时，可通过参数覆盖
DEFAULT_MAX_DAY_MINUTES = 600

# 转换文案用的规则名
RULE_NAMES = {
    "TIME_OVERLAP": "时间重叠",
    "OPENING_HOURS": "开放时段",
    "TRAVEL_INFEASIBLE": "通勤时间不足",
    "POI_UNKNOWN": "景点不在候选中",
    "POI_DUPLICATE": "景点重复",
    "DAY_OVERLOAD": "单日过载",
    "BUDGET_EXCEEDED": "预算超支",
    "BUDGET_INCONSISTENT": "预算不一致",
    "TRANSPORT_MISSING": "缺少交通信息",
    "EMPTY_DAY": "空日程",
}


@dataclass
class Violation:
    """一条违规记录。"""

    code: str
    severity: str
    day: int
    item: str = ""
    message: str = ""
    suggestion: str = ""

    @property
    def rule_name(self) -> str:
        return RULE_NAMES.get(self.code, self.code)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "day": self.day,
            "item": self.item,
            "message": self.message,
            "suggestion": self.suggestion,
        }

    def __str__(self) -> str:  # 便于日志与调试
        tag = "错误" if self.severity == ERROR else "提醒"
        where = f"第{self.day}天" + (f"「{self.item}」" if self.item else "")
        return f"[{tag}·{self.rule_name}] {where}：{self.message}"


@dataclass
class VerifyResult:
    """校验结果汇总。"""

    violations: list[Violation] = field(default_factory=list)
    checked_items: int = 0
    checked_days: int = 0

    # ---- 统计 ----
    @property
    def errors(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == ERROR]

    @property
    def warnings(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == WARNING]

    @property
    def passed(self) -> bool:
        """无 error 即视为通过（warning 不阻断交付）。"""
        return not self.errors

    def count_by_code(self) -> dict[str, int]:
        counter: dict[str, int] = {}
        for v in self.violations:
            counter[v.code] = counter.get(v.code, 0) + 1
        return counter

    def has(self, code: str) -> bool:
        return any(v.code == code for v in self.violations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checked_items": self.checked_items,
            "checked_days": self.checked_days,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "count_by_code": self.count_by_code(),
            "violations": [v.to_dict() for v in self.violations],
        }

    def as_prompt_lines(self, limit: int = 12) -> list[str]:
        """转为给规划 Agent 的修订依据（按严重级别排序、截断）。"""
        ordered = self.errors + self.warnings
        lines = [str(v) for v in ordered[:limit]]
        if not lines:
            lines = ["未发现约束冲突。"]
        elif len(ordered) > limit:
            lines.append(f"（另有 {len(ordered) - limit} 条未列出）")
        return lines


# ---------------------------------------------------------------- 对外入口


def verify_plan(
    plan: Plan,
    *,
    candidates: Iterable[dict[str, Any]] | None = None,
    routes: Iterable[dict[str, Any]] | None = None,
    budget_limit: float | None = None,
    max_day_minutes: float = DEFAULT_MAX_DAY_MINUTES,
) -> VerifyResult:
    """校验一份行程，返回违规清单。

    Args:
        plan: 结构化行程。
        candidates: 候选景点（含 ``name`` 字段），用于检测"幻觉景点"；
            传 None 表示跳过该项检查。
        routes: 已知路线耗时（含 ``origin``/``destination``/``duration_min``），
            在行程项缺少交通段时作为兜底事实。
        budget_limit: 预算上限；缺省时取 ``plan.budget_limit``。
        max_day_minutes: 单日行程时长上限。

    Returns:
        ``VerifyResult``：违规列表 + 统计。
    """
    result = VerifyResult(checked_days=len(plan.days), checked_items=plan.item_count())

    known_names = _normalize_names(candidates) if candidates is not None else None
    route_map = _build_route_map(routes)

    for day in plan.days:
        _check_day(day, known_names, route_map, max_day_minutes, result)

    _check_duplicates(plan, result)
    _check_budget(plan, budget_limit, result)

    return result


# ---------------------------------------------------------------- 单日检查


def _check_day(
    day: DayPlan,
    known_names: set[str] | None,
    route_map: dict[tuple[str, str], float],
    max_day_minutes: float,
    result: VerifyResult,
) -> None:
    items = day.sorted_items()

    if not items:
        result.violations.append(
            Violation(
                code="EMPTY_DAY",
                severity=WARNING,
                day=day.day,
                message="该天没有任何行程项",
                suggestion="补充景点或将该天标记为自由活动",
            )
        )
        return

    # 单日时长
    span = day.span_minutes()
    if span > max_day_minutes:
        result.violations.append(
            Violation(
                code="DAY_OVERLOAD",
                severity=WARNING,
                day=day.day,
                message=f"当日行程跨度 {span:.0f} 分钟，超过上限 {max_day_minutes:.0f} 分钟",
                suggestion="删减 1~2 个景点或调整为一个轻松的半日行程",
            )
        )

    weekday = weekday_of(day.date)

    prev: PlanItem | None = None
    for item in items:
        # ---- 开放时段 ----
        _check_opening_hours(day, item, weekday, result)

        if prev is not None:
            # ---- 时间重叠 ----
            if (
                prev.end_min is not None
                and item.start_min is not None
                and item.start_min < prev.end_min
            ):
                result.violations.append(
                    Violation(
                        code="TIME_OVERLAP",
                        severity=ERROR,
                        day=day.day,
                        item=item.poi_name,
                        message=(
                            f"与「{prev.poi_name}」时间重叠："
                            f"{prev.start}-{prev.end} 与 {item.start}-{item.end}"
                        ),
                        suggestion="顺延后一项的开始时间，或压缩前一项的停留时长",
                    )
                )

            # ---- 通勤时间是否足够 ----
            gap = _gap_minutes(prev, item)
            leg_min = _leg_minutes(prev, item, route_map)
            if gap is not None and leg_min is not None and leg_min > gap:
                result.violations.append(
                    Violation(
                        code="TRAVEL_INFEASIBLE",
                        severity=ERROR,
                        day=day.day,
                        item=item.poi_name,
                        message=(
                            f"「{prev.poi_name}」到「{item.poi_name}」需 {leg_min:.0f} 分钟，"
                            f"但只预留 {gap:.0f} 分钟"
                        ),
                        suggestion="推迟后一项开始时间，或更换距离更近的景点",
                    )
                )
            elif gap is not None and leg_min is None:
                result.violations.append(
                    Violation(
                        code="TRANSPORT_MISSING",
                        severity=WARNING,
                        day=day.day,
                        item=item.poi_name,
                        message=f"「{prev.poi_name}」到「{item.poi_name}」缺少交通耗时信息",
                        suggestion="补充交通方式与耗时，或调用路线接口获取",
                    )
                )

        # ---- 幻觉景点 ----
        if known_names is not None and _norm(item.poi_name) not in known_names:
            result.violations.append(
                Violation(
                    code="POI_UNKNOWN",
                    severity=ERROR,
                    day=day.day,
                    item=item.poi_name,
                    message=f"「{item.poi_name}」不在候选景点列表中，可能为模型编造",
                    suggestion="只能使用检索结果中的景点，或明确标注为用户指定地点",
                )
            )

        prev = item


def _check_opening_hours(
    day: DayPlan,
    item: PlanItem,
    weekday: int | None,
    result: VerifyResult,
) -> None:
    hours = parse_opening_hours(item.opening_hours)
    start, end = item.start_min, item.end_min

    if hours is not None and hours.get("closed_weekday") is not None:
        if weekday is not None and weekday == hours["closed_weekday"]:
            result.violations.append(
                Violation(
                    code="OPENING_HOURS",
                    severity=ERROR,
                    day=day.day,
                    item=item.poi_name,
                    message=f"该景点在周{_weekday_cn(hours['closed_weekday'])}闭馆，当天正好是闭馆日",
                    suggestion="调整到其他日期，或更换同类景点",
                )
            )
            return

    if hours is None or start is None or end is None:
        return  # 无开放时段信息时放行，交给 TRANSPORT_MISSING/数据缺失记录

    open_min, close_min = hours["open"], hours["close"]
    if start < open_min:
        result.violations.append(
            Violation(
                code="OPENING_HOURS",
                severity=ERROR,
                day=day.day,
                item=item.poi_name,
                message=f"{item.start} 到达时景点尚未开放（{_fmt(open_min)} 开门）",
                suggestion=f"调整为 {_fmt(open_min)} 之后到达",
            )
        )
    elif end > close_min:
        result.violations.append(
            Violation(
                code="OPENING_HOURS",
                severity=ERROR,
                day=day.day,
                item=item.poi_name,
                message=f"行程结束时间 {item.end} 超过景点关闭时间 {_fmt(close_min)}",
                suggestion=f"提前到 {_fmt(max(close_min - 60, open_min))} 前离开，或缩短停留",
            )
        )


# ---------------------------------------------------------------- 全局检查


def _check_duplicates(plan: Plan, result: VerifyResult) -> None:
    """景点重复：同一天重复为 error，跨天重复为 warning。"""
    seen: dict[str, int] = {}
    for day in plan.days:
        day_names: set[str] = set()
        for item in day.sorted_items():
            key = _norm(item.poi_name)
            if not key:
                continue
            if key in day_names:
                result.violations.append(
                    Violation(
                        code="POI_DUPLICATE",
                        severity=ERROR,
                        day=day.day,
                        item=item.poi_name,
                        message=f"同一天重复安排「{item.poi_name}」",
                        suggestion="删除其中一项，替换为同类其他景点",
                    )
                )
            elif key in seen:
                result.violations.append(
                    Violation(
                        code="POI_DUPLICATE",
                        severity=WARNING,
                        day=day.day,
                        item=item.poi_name,
                        message=f"「{item.poi_name}」已出现在第 {seen[key]} 天",
                        suggestion="若为二次到访请在备注中说明，否则替换为其他景点",
                    )
                )
            day_names.add(key)
            seen.setdefault(key, day.day)


def _check_budget(plan: Plan, budget_limit: float | None, result: VerifyResult) -> None:
    limit = budget_limit if budget_limit is not None else plan.budget_limit
    breakdown = plan.budget_breakdown()
    total = float(breakdown.get("total") or plan.total_cost())

    if limit and limit > 0 and total > limit:
        over = total - limit
        ratio = over / limit
        result.violations.append(
            Violation(
                code="BUDGET_EXCEEDED",
                severity=ERROR,
                day=0,
                message=f"合计约 {total:.0f} 元，超出预算 {limit:.0f} 元（超 {ratio:.0%}）",
                suggestion=(
                    "降低住宿等级或减少付费景点" if ratio > 0.2
                    else "减少 1 个付费景点或调整餐饮档次"
                ),
            )
        )

    parts = sum(v for k, v in breakdown.items() if k != "total")
    if breakdown.get("total") and abs(parts - breakdown["total"]) > max(1.0, 0.05 * parts):
        result.violations.append(
            Violation(
                code="BUDGET_INCONSISTENT",
                severity=WARNING,
                day=0,
                message=f"预算分项合计 {parts:.0f} 元与总计 {breakdown['total']:.0f} 元不一致",
                suggestion="重新核算分项，保证分项之和等于总计",
            )
        )


# ---------------------------------------------------------------- 工具函数


def _normalize_names(candidates: Iterable[dict[str, Any]] | None) -> set[str]:
    names: set[str] = set()
    for raw in candidates or []:
        if isinstance(raw, dict):
            name = raw.get("name") or raw.get("poi_name") or ""
        else:
            name = str(raw)
        key = _norm(name)
        if key:
            names.add(key)
    return names


def _build_route_map(routes: Iterable[dict[str, Any]] | None) -> dict[tuple[str, str], float]:
    """(起点, 终点) → 耗时分钟。双向都登记，取较短值。"""
    mapping: dict[tuple[str, str], float] = {}
    for route in routes or []:
        if not isinstance(route, dict):
            continue
        o, d = _norm(route.get("origin")), _norm(route.get("destination"))
        try:
            minutes = float(route.get("duration_min") or 0)
        except (TypeError, ValueError):
            continue
        if not o or not d or minutes <= 0:
            continue
        for key in ((o, d), (d, o)):
            if key not in mapping or minutes < mapping[key]:
                mapping[key] = minutes
    return mapping


def _gap_minutes(prev: PlanItem, item: PlanItem) -> float | None:
    if prev.end_min is None or item.start_min is None:
        return None
    return float(item.start_min - prev.end_min)


def _leg_minutes(
    prev: PlanItem,
    item: PlanItem,
    route_map: dict[tuple[str, str], float],
) -> float | None:
    """优先用行程项自带的交通段，其次查外部路线数据。"""
    if item.transport is not None and item.transport.duration_min > 0:
        return float(item.transport.duration_min)
    key = (_norm(prev.poi_name), _norm(item.poi_name))
    if key in route_map:
        return route_map[key]
    return None


def _norm(text: Any) -> str:
    """名称归一化：去空白、书名号、括号备注，便于比对。"""
    s = str(text or "").strip()
    for ch in " \t\u3000「」『』《》\"'":
        s = s.replace(ch, "")
    for bracket in ("（", "("):
        if bracket in s:
            s = s.split(bracket)[0]
    return s


def _fmt(minutes: float) -> str:
    minutes = int(minutes)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _weekday_cn(idx: int) -> str:
    return "一二三四五六日"[idx % 7]
