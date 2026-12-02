"""结构化行程模型。

把行程从「LLM 直接生成的 Markdown」改为可计算、可校验的数据结构：
    Plan → DayPlan → PlanItem（含交通段、费用、开放时段）

这样同一份行程既能渲染成原有格式的 Markdown（保持对下游评估、API 的兼容），
也能被 ``verifier`` 做确定性的约束校验，为「校验 → 修订」协商回路提供依据。

设计约定：
- 时间一律用 ``HH:MM`` 字符串表达，计算时转成当日分钟数（见 ``parse_hhmm``）；
- 交通段 ``transport`` 表示「从上一个行程项到当前项」，首项为 None；
- 所有字段都允许缺省：外部数据缺失时应正常降级，而不是抛异常。
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import date as _date
from datetime import datetime, timedelta
from typing import Any

WEEKDAY_CN = "一二三四五六日"

# HH:MM，容忍 9:5 / 09：30（全角冒号）等手写形式
_HHMM_RE = re.compile(r"^\s*(\d{1,2})\s*[:：]\s*(\d{1,2})\s*$")

# 开放时段：「09:00-17:00」「09:00~17:00」「全天」「08:30—18:00（周一闭馆）」
_PERIOD_RE = re.compile(
    r"(\d{1,2})\s*[:：]\s*(\d{1,2})\s*[-~—－至]\s*(\d{1,2})\s*[:：]\s*(\d{1,2})"
)

# 闭馆日：「周一闭馆」「每周二休息」「星期一 闭馆」
_CLOSED_DAY_RE = re.compile(r"周([一二三四五六日天])\s*(?:闭馆|休息|不开放)")


def parse_hhmm(text: str | None) -> int | None:
    """``"09:30"`` → 570（当日分钟数）；无法解析返回 None。"""
    if not text:
        return None
    m = _HHMM_RE.match(str(text))
    if not m:
        return None
    hh, mm = int(m.group(1)), int(m.group(2))
    if not (0 <= hh <= 24 and 0 <= mm < 60):
        return None
    return hh * 60 + mm


def fmt_hhmm(minutes: int | None) -> str:
    """当日分钟数 → ``"09:30"``。"""
    if minutes is None:
        return ""
    minutes = int(minutes) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def parse_opening_hours(text: str | None) -> dict[str, Any] | None:
    """解析开放时段。

    Returns:
        ``{"open": 540, "close": 1020, "closed_weekday": 0}``；``closed_weekday``
        为 0-6（周一为 0），无法判断时为 None。``全天``/无法解析时返回
        ``{"open": 0, "close": 1440, ...}``（视为全天可用，宁可放行不误杀）。
    """
    if not text:
        return None
    raw = str(text).strip()
    closed = None
    m_closed = _CLOSED_DAY_RE.search(raw)
    if m_closed:
        ch = m_closed.group(1)
        idx = 6 if ch == "天" else WEEKDAY_CN.find(ch)
        if idx >= 0:
            closed = idx
    m = _PERIOD_RE.search(raw)
    if not m:
        if "全天" in raw or "24" in raw:
            return {"open": 0, "close": 24 * 60, "closed_weekday": closed}
        return None
    oh, om, ch_, cm = (int(x) for x in m.groups())
    start, end = oh * 60 + om, ch_ * 60 + cm
    if end <= start:  # 跨零点（如 10:00-02:00）按到次日处理
        end += 24 * 60
    return {"open": start, "close": end, "closed_weekday": closed}


def parse_iso_date(text: str | None) -> _date | None:
    """``"2027-01-01"`` → date；无法解析返回 None。"""
    if not text:
        return None
    try:
        return datetime.strptime(str(text).strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


@dataclass
class TransportLeg:
    """两个行程项之间的一段交通。"""

    mode: str = "transit"  # walk / drive / transit
    duration_min: float = 0.0
    distance_km: float = 0.0
    origin: str = ""
    destination: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlanItem:
    """一个行程项：某天某个时段去某个地点。"""

    day: int
    start: str
    end: str
    poi_name: str
    poi_id: str = ""
    category: str = ""
    cost: float = 0.0
    opening_hours: str | None = None
    transport: TransportLeg | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.poi_id:
            self.poi_id = self.poi_name

    # ---- 计算属性 ----
    @property
    def start_min(self) -> int | None:
        return parse_hhmm(self.start)

    @property
    def end_min(self) -> int | None:
        return parse_hhmm(self.end)

    @property
    def duration_min(self) -> float:
        s, e = self.start_min, self.end_min
        if s is None or e is None:
            return 0.0
        return max(0, e - s)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["transport"] = self.transport.to_dict() if self.transport else None
        return data


@dataclass
class DayPlan:
    """一天的行程。"""

    day: int
    items: list[PlanItem] = field(default_factory=list)
    date: str | None = None  # ISO 日期，用于开放时段/闭馆日校验
    lodging: str | None = None

    def sorted_items(self) -> list[PlanItem]:
        return sorted(self.items, key=lambda i: (i.start_min is None, i.start_min or 0))

    def span_minutes(self) -> float:
        """当天从第一个行程项开始到最后一项结束的时长（分钟）。"""
        starts = [i.start_min for i in self.items if i.start_min is not None]
        ends = [i.end_min for i in self.items if i.end_min is not None]
        if not starts or not ends:
            return 0.0
        return float(max(ends) - min(starts))

    def to_dict(self) -> dict[str, Any]:
        return {
            "day": self.day,
            "date": self.date,
            "lodging": self.lodging,
            "items": [i.to_dict() for i in self.items],
        }


@dataclass
class Plan:
    """一份完整行程。"""

    destination: str = ""
    days: list[DayPlan] = field(default_factory=list)
    budget_limit: float = 0.0                      # 用户预算上限
    budget: dict[str, float] = field(default_factory=dict)  # 交通/住宿/餐饮/门票/其他/total
    preferences: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    notes: list[str] = field(default_factory=list)

    # ---- 遍历与统计 ----
    def iter_items(self) -> Iterator[PlanItem]:
        for day in self.days:
            yield from day.sorted_items()

    def all_items(self) -> list[PlanItem]:
        return list(self.iter_items())

    def total_cost(self) -> float:
        """各行程项费用之和（不含住宿估算）。"""
        return round(sum(i.cost for i in self.iter_items()), 2)

    def item_count(self) -> int:
        return len(self.all_items())

    def poi_names(self) -> list[str]:
        return [i.poi_name for i in self.iter_items() if i.poi_name]

    def budget_breakdown(self) -> dict[str, float]:
        """预算拆分：优先用显式 budget，否则按类别从行程项汇总。"""
        if self.budget:
            data = dict(self.budget)
            data.setdefault("total", round(sum(v for k, v in data.items() if k != "total"), 2))
            return data
        buckets = {"交通": 0.0, "住宿": 0.0, "餐饮": 0.0, "门票": 0.0, "其他": 0.0}
        food_cats = {"restaurant", "food", "美食", "餐厅"}
        for item in self.iter_items():
            if item.category in food_cats or "餐" in (item.category or ""):
                buckets["餐饮"] += item.cost
            elif item.category in {"hotel", "lodging", "住宿"}:
                buckets["住宿"] += item.cost
            elif item.category in {"attraction", "museum", "景区", "景点"}:
                buckets["门票"] += item.cost
            else:
                buckets["其他"] += item.cost
        for day in self.days:
            for item in day.items:
                if item.transport:
                    buckets["交通"] += 0.0  # 交通费用由 budget 提供，避免重复计
        buckets["total"] = round(sum(buckets.values()), 2)
        return {k: round(v, 2) for k, v in buckets.items()}

    # ---- 序列化 ----
    def to_dict(self) -> dict[str, Any]:
        return {
            "destination": self.destination,
            "days": [d.to_dict() for d in self.days],
            "budget_limit": self.budget_limit,
            "budget": dict(self.budget),
            "preferences": dict(self.preferences),
            "summary": self.summary,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Plan:
        """从字典构造（容忍缺字段、类型不符），供 LLM 结构化输出直接接入。"""
        data = data or {}
        plan = cls(
            destination=str(data.get("destination") or ""),
            budget_limit=_to_float(data.get("budget_limit")),
            preferences=dict(data.get("preferences") or {}),
            summary=str(data.get("summary") or ""),
            notes=[str(n) for n in (data.get("notes") or [])],
        )
        plan.budget = {
            str(k): _to_float(v) for k, v in (data.get("budget") or {}).items()
        }
        for idx, raw_day in enumerate(data.get("days") or [], start=1):
            plan.days.append(_day_from_dict(raw_day, idx))
        return plan

    # ---- 渲染 ----
    def to_markdown(self) -> str:
        """渲染为与现有模板一致的 Markdown 行程。"""
        days = len(self.days)
        dest = self.destination or "目的地"
        lines: list[str] = [f"# {days}天{max(days - 1, 0)}晚 {dest}旅行计划", ""]

        lines += ["## 📋 约束摘要", *self._summary_lines(), ""]

        lines += ["## 🗺️ 行程总览", "", "| 时间 | 地点 | 交通 | 预算 | 备注 |",
                  "|------|------|------|------|------|"]
        for day in self.days:
            for item in day.sorted_items():
                lines.append(
                    f"| {_day_label(day)} {item.start}-{item.end} | {item.poi_name} | "
                    f"{_transport_text(item)} | 约{item.cost:.0f}元 | {item.notes or item.category} |"
                )
        lines.append("")

        lines.append("## 📅 每日详细计划")
        for day in self.days:
            lines += ["", f"### {_day_label(day)}"]
            for item in day.sorted_items():
                seq = f"{item.start}-{item.end}"
                lines.append(
                    f"- **{seq}**：{item.poi_name}（{item.category or '行程'}，约{item.cost:.0f}元）"
                    + (f"，{item.notes}" if item.notes else "")
                )
            if day.lodging:
                lines.append(f"- **住宿**：{day.lodging}")
        lines.append("")

        lines += ["## 💰 预算拆分", "| 项目 | 费用 |", "|------|------|"]
        for key, label in (("transport", "交通"), ("accommodation", "住宿"), ("food", "餐饮"),
                           ("tickets", "门票"), ("other", "其他")):
            breakdown = self.budget_breakdown()
            value = breakdown.get(key)
            if value is None:
                value = breakdown.get(label, 0.0)
            if value:
                lines.append(f"| {label} | 约{value:.0f}元 |")
        total = self.budget_breakdown().get("total", self.total_cost())
        lines.append(f"| **总计** | **约{total:.0f}元** |")
        lines.append("")

        lines += ["## ⚠️ 注意事项"]
        notes = self.notes or ["以上价格为估算，实际消费以当地为准",
                              "建议提前查看景点开放时间，部分景点需预约",
                              "出行前请关注当地天气预报，做好防晒/防雨准备"]
        lines += [f"{i}. {n}" for i, n in enumerate(notes, start=1)]
        return "\n".join(lines)

    def _summary_lines(self) -> list[str]:
        prefs = self.preferences or {}
        out: list[str] = []
        if self.destination:
            out.append(f"- 目的地：{self.destination}")
        out.append(f"- 天数：{len(self.days)}天")
        if self.budget_limit:
            out.append(f"- 预算：{self.budget_limit:.0f}元")
        if prefs.get("interests"):
            out.append("- 兴趣：" + "、".join(str(x) for x in prefs["interests"]))
        if prefs.get("start_date"):
            out.append(f"- 出行日期：{prefs['start_date']}")
        return out


# ---------------------------------------------------------------- 内部工具


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _day_from_dict(raw: Any, fallback_idx: int) -> DayPlan:
    if not isinstance(raw, dict):
        return DayPlan(day=fallback_idx)
    day_no = int(raw.get("day") or fallback_idx)
    day = DayPlan(day=day_no, date=raw.get("date"), lodging=raw.get("lodging"))
    for idx, raw_item in enumerate(raw.get("items") or [], start=1):
        if not isinstance(raw_item, dict):
            continue
        leg_raw = raw_item.get("transport")
        leg = None
        if isinstance(leg_raw, dict):
            leg = TransportLeg(
                mode=str(leg_raw.get("mode") or "transit"),
                duration_min=_to_float(leg_raw.get("duration_min")),
                distance_km=_to_float(leg_raw.get("distance_km")),
                origin=str(leg_raw.get("origin") or ""),
                destination=str(leg_raw.get("destination") or ""),
            )
        day.items.append(
            PlanItem(
                day=day_no,
                start=_normalize_time(raw_item.get("start"), f"{9 + idx - 1:02d}:00"),
                end=_normalize_time(raw_item.get("end"), f"{10 + idx - 1:02d}:00"),
                poi_name=str(raw_item.get("poi_name") or ""),
                poi_id=str(raw_item.get("poi_id") or ""),
                category=str(raw_item.get("category") or ""),
                cost=_to_float(raw_item.get("cost")),
                opening_hours=raw_item.get("opening_hours"),
                transport=leg,
                notes=str(raw_item.get("notes") or ""),
            )
        )
    return day


def _normalize_time(value: Any, default: str) -> str:
    parsed = parse_hhmm(value) if value else None
    if parsed is None:
        return default
    return fmt_hhmm(parsed)


def _day_label(day: DayPlan) -> str:
    """``Day 1`` 或带日期星期的 ``Day 1（1月2日 周六）``。"""
    base = f"Day {day.day}"
    d = parse_iso_date(day.date)
    if d is None:
        return base
    return f"{base}（{d.month}月{d.day}日 周{WEEKDAY_CN[d.weekday()]}）"


def _transport_text(item: PlanItem) -> str:
    if not item.transport:
        return "-"
    leg = item.transport
    mode = {"walk": "步行", "drive": "驾车", "transit": "公交"}.get(leg.mode, leg.mode)
    if leg.duration_min:
        return f"{mode}约{leg.duration_min:.0f}分钟"
    return mode


def weekday_of(date_text: str | None) -> int | None:
    """ISO 日期 → 0-6（周一为 0）。"""
    d = parse_iso_date(date_text)
    return d.weekday() if d else None


def date_after(start_date: str | None, offset: int) -> str | None:
    """出发日期 + N 天，返回 ISO 日期。"""
    d = parse_iso_date(start_date)
    if d is None:
        return None
    return (d + timedelta(days=offset)).isoformat()
