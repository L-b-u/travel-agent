"""
Travel Agent 共享状态定义。

LangGraph 各节点通过此 TypedDict 读写流水线状态。
"""

from __future__ import annotations

from typing import Any, TypedDict


class POI(TypedDict, total=False):
    """景点/兴趣点。"""

    name: str
    lat: float
    lon: float
    category: str  # attraction / restaurant / museum / hotel / ...
    rating: float | None
    address: str | None
    opening_hours: str | None
    description: str | None


class RouteSegment(TypedDict, total=False):
    """一段路线。"""

    origin: str
    destination: str
    distance_km: float
    duration_min: float
    mode: str  # walk / drive / transit


class WeatherInfo(TypedDict, total=False):
    """单日天气信息。"""

    date: str
    condition: str  # sunny / cloudy / rainy / ...
    temp_max: float
    temp_min: float
    precipitation_prob: int
    wind_speed: float


class BudgetBreakdown(TypedDict, total=False):
    """预算拆分。"""

    transport: float
    accommodation: float
    food: float
    tickets: float
    other: float
    total: float


class TravelState(TypedDict, total=False):
    """Travel Agent 全流水线共享状态。"""

    # ---- 用户输入 ----
    user_input: str
    session_id: str

    # ---- 结构化偏好 ----
    preferences: dict[str, Any]

    # ---- POI 搜索结果 ----
    pois: list[dict[str, Any]]

    # ---- 路线规划 ----
    routes: list[dict[str, Any]]

    # ---- 研究阶段（ReAct Agent / 确定性兜底共用）----
    research_summary: str          # Agent 对目的地布局的自然语言总结
    research_trace: list[dict[str, Any]]  # 工具调用轨迹（工具/参数/耗时）
    research_meta: dict[str, Any]  # {"mode": "react"|"deterministic", ...}
    tips: list[dict[str, Any]]     # RAG 攻略知识库检索结果（含引用来源）

    # ---- 天气信息 ----
    weather: list[dict[str, Any]]

    # ---- 预算估算 ----
    budget: dict[str, Any]

    # ---- 最终行程 ----
    itinerary: str

    # ---- 结构化行程与约束校验（规划 → 校验 → 修订 闭环）----
    plan: dict[str, Any]           # 结构化行程（Plan.to_dict 的结果）
    plan_meta: dict[str, Any]      # 生成模式（llm/deterministic）、轮次、耗时
    verify_result: dict[str, Any]  # 最近一轮校验结果（VerifyResult.to_dict）
    revision_round: int            # 已完成的规划轮次（0 表示尚未规划）

    # ---- 安全审查 ----
    safety_result: dict[str, Any]

    # ---- HITL 人工确认（input_guard / safety_review → human_gate 中断/resume）----
    requires_confirmation: bool
    confirmation_items: list[str]
    confirmation_decision: dict[str, Any]  # {"approved": bool, "note": str}
    input_confirmed: bool                  # 输入侧风险已被人工放行（末端审查不再重复拦）

    # ---- 流程终态 ----
    status: str | None  # "completed" / "cancelled" / None(进行中)

    # ---- 错误信息 ----
    error: str | None