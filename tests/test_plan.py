"""Plan 模型单元测试（纯标准库，不依赖 LLM / 网络）。"""

from app.core.travel.plan import (
    DayPlan,
    Plan,
    PlanItem,
    TransportLeg,
    date_after,
    fmt_hhmm,
    parse_hhmm,
    parse_opening_hours,
    weekday_of,
)


class TestTimeParsing:
    def test_parse_hhmm_normal(self):
        assert parse_hhmm("09:30") == 570
        assert parse_hhmm("00:00") == 0
        assert parse_hhmm("23:59") == 1439

    def test_parse_hhmm_tolerant(self):
        assert parse_hhmm("9:5") == 545
        assert parse_hhmm(" 18：00 ") == 1080  # 全角冒号

    def test_parse_hhmm_invalid(self):
        assert parse_hhmm("25:00") is None
        assert parse_hhmm("abc") is None
        assert parse_hhmm(None) is None

    def test_fmt_hhmm(self):
        assert fmt_hhmm(570) == "09:30"
        assert fmt_hhmm(None) == ""


class TestOpeningHours:
    def test_range(self):
        hours = parse_opening_hours("09:00-17:00")
        assert hours == {"open": 540, "close": 1020, "closed_weekday": None}

    def test_range_with_closed_weekday(self):
        hours = parse_opening_hours("09:00—17:00（周一闭馆）")
        assert hours["closed_weekday"] == 0

    def test_all_day(self):
        hours = parse_opening_hours("全天开放")
        assert hours == {"open": 0, "close": 1440, "closed_weekday": None}

    def test_unknown(self):
        assert parse_opening_hours("需提前预约") is None
        assert parse_opening_hours(None) is None


class TestDates:
    def test_weekday_of(self):
        assert weekday_of("2027-01-04") == 0  # 周一
        assert weekday_of("2027-01-10") == 6  # 周日
        assert weekday_of("bad") is None

    def test_date_after(self):
        assert date_after("2027-01-04", 2) == "2027-01-06"
        assert date_after(None, 2) is None


class TestPlanItem:
    def test_defaults_and_duration(self):
        item = PlanItem(day=1, start="09:00", end="10:30", poi_name="武侯祠")
        assert item.poi_id == "武侯祠"
        assert item.duration_min == 90

    def test_missing_time_gives_zero_duration(self):
        item = PlanItem(day=1, start="", end="", poi_name="武侯祠")
        assert item.duration_min == 0


class TestDayPlan:
    def test_sorted_and_span(self):
        day = DayPlan(day=1, items=[
            PlanItem(day=1, start="14:00", end="15:00", poi_name="B"),
            PlanItem(day=1, start="09:00", end="10:00", poi_name="A"),
        ])
        assert [i.poi_name for i in day.sorted_items()] == ["A", "B"]
        assert day.span_minutes() == 360  # 09:00 - 15:00


class TestSerialization:
    def test_round_trip(self):
        plan = Plan(
            destination="成都",
            budget_limit=1000,
            days=[DayPlan(day=1, date="2027-01-04", items=[
                PlanItem(day=1, start="09:00", end="10:30", poi_name="武侯祠",
                         cost=60, transport=TransportLeg(mode="drive", duration_min=25)),
            ])],
        )
        restored = Plan.from_dict(plan.to_dict())
        assert restored.destination == "成都"
        assert restored.days[0].items[0].transport.duration_min == 25

    def test_from_dict_tolerates_garbage(self):
        plan = Plan.from_dict({"days": [{"items": [{"poi_name": "A", "start": "bad"}]}]})
        assert plan.item_count() == 1
        assert plan.days[0].items[0].start  # 给出了兜底时间

    def test_from_dict_empty(self):
        assert Plan.from_dict(None).item_count() == 0


class TestMarkdown:
    def test_sections_present(self):
        plan = Plan(destination="成都", days=[DayPlan(day=1, date="2027-01-04", items=[
            PlanItem(day=1, start="09:00", end="10:30", poi_name="武侯祠", category="景点", cost=60),
        ])])
        md = plan.to_markdown()
        for section in ("## 📋 约束摘要", "## 🗺️ 行程总览", "## 📅 每日详细计划", "## 💰 预算拆分"):
            assert section in md
        assert "Day 1（1月4日 周一）" in md

    def test_budget_breakdown_from_limit(self):
        plan = Plan(budget_limit=1200, days=[DayPlan(day=1, items=[
            PlanItem(day=1, start="09:00", end="10:00", poi_name="A", category="景点", cost=60),
        ])])
        breakdown = plan.budget_breakdown()
        assert breakdown["total"] == 60
