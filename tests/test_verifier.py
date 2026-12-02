"""Verifier 约束校验单元测试（纯标准库，不依赖 LLM / 网络）。"""

from app.core.travel.plan import DayPlan, Plan, PlanItem, TransportLeg
from app.core.travel.verifier import verify_plan

CANDIDATES = [{"name": "宽窄巷子"}, {"name": "武侯祠"}, {"name": "杜甫草堂"}]


def make_plan(items_by_day: list[list[PlanItem]], **kwargs) -> Plan:
    days = [DayPlan(day=i + 1, items=items) for i, items in enumerate(items_by_day)]
    return Plan(destination="成都", days=days, **kwargs)


def item(start, end, name, **kwargs) -> PlanItem:
    return PlanItem(day=kwargs.pop("day", 1), start=start, end=end, poi_name=name, **kwargs)


class TestTimeOverlap:
    def test_overlap_detected(self):
        plan = make_plan([[item("09:00", "11:00", "武侯祠"), item("10:30", "12:00", "宽窄巷子")]])
        result = verify_plan(plan)
        assert result.has("TIME_OVERLAP")
        assert not result.passed

    def test_no_overlap_when_sequential(self):
        plan = make_plan([[item("09:00", "10:00", "武侯祠"), item("10:00", "11:00", "宽窄巷子")]])
        result = verify_plan(plan)
        assert not result.has("TIME_OVERLAP")


class TestOpeningHours:
    def test_arrive_before_open(self):
        plan = make_plan([[item("08:00", "09:00", "杜甫草堂", opening_hours="09:00-17:00")]])
        result = verify_plan(plan)
        assert result.has("OPENING_HOURS")

    def test_leave_after_close(self):
        plan = make_plan([[item("16:00", "18:00", "杜甫草堂", opening_hours="09:00-17:00")]])
        result = verify_plan(plan)
        assert result.has("OPENING_HOURS")

    def test_within_hours_passes(self):
        plan = make_plan([[item("09:30", "11:00", "杜甫草堂", opening_hours="09:00-17:00")]])
        result = verify_plan(plan)
        assert not result.has("OPENING_HOURS")

    def test_closed_weekday(self):
        day = DayPlan(day=1, date="2027-01-04", items=[  # 周一
            item("10:00", "11:00", "杜甫草堂", opening_hours="09:00-17:00（周一闭馆）")
        ])
        result = verify_plan(Plan(destination="成都", days=[day]))
        assert result.has("OPENING_HOURS")

    def test_unknown_hours_not_blocking(self):
        plan = make_plan([[item("06:00", "07:00", "武侯祠", opening_hours="需预约")]])
        assert not verify_plan(plan).has("OPENING_HOURS")


class TestTravelFeasibility:
    def test_leg_longer_than_gap(self):
        plan = make_plan([[
            item("09:00", "10:00", "武侯祠"),
            item("10:05", "11:00", "宽窄巷子",
                 transport=TransportLeg(mode="drive", duration_min=30)),
        ]])
        result = verify_plan(plan)
        assert result.has("TRAVEL_INFEASIBLE")

    def test_leg_fits_gap(self):
        plan = make_plan([[
            item("09:00", "10:00", "武侯祠"),
            item("10:40", "11:30", "宽窄巷子",
                 transport=TransportLeg(mode="drive", duration_min=30)),
        ]])
        assert not verify_plan(plan).has("TRAVEL_INFEASIBLE")

    def test_missing_leg_is_warning(self):
        plan = make_plan([[item("09:00", "10:00", "武侯祠"), item("10:30", "11:30", "宽窄巷子")]])
        result = verify_plan(plan)
        assert result.has("TRANSPORT_MISSING")
        assert result.passed  # 只是提醒，不阻断

    def test_route_map_fallback(self):
        plan = make_plan([[item("09:00", "10:00", "武侯祠"), item("10:10", "11:00", "宽窄巷子")]])
        result = verify_plan(plan, routes=[
            {"origin": "武侯祠", "destination": "宽窄巷子", "duration_min": 40},
        ])
        assert result.has("TRAVEL_INFEASIBLE")


class TestPoiHallucination:
    def test_unknown_poi(self):
        plan = make_plan([[item("09:00", "10:00", "锦里夜市")]])
        result = verify_plan(plan, candidates=CANDIDATES)
        assert result.has("POI_UNKNOWN")

    def test_known_poi_passes(self):
        plan = make_plan([[item("09:00", "10:00", "武侯祠")]])
        assert not verify_plan(plan, candidates=CANDIDATES).has("POI_UNKNOWN")

    def test_candidates_none_skips_check(self):
        plan = make_plan([[item("09:00", "10:00", "任何地方")]])
        assert not verify_plan(plan, candidates=None).has("POI_UNKNOWN")


class TestDuplicate:
    def test_same_day_is_error(self):
        plan = make_plan([[item("09:00", "10:00", "武侯祠"), item("14:00", "15:00", "武侯祠")]])
        result = verify_plan(plan)
        assert result.has("POI_DUPLICATE")
        assert not result.passed

    def test_cross_day_is_warning(self):
        plan = make_plan([
            [item("09:00", "10:00", "武侯祠")],
            [item("09:00", "10:00", "武侯祠", day=2)],
        ])
        result = verify_plan(plan)
        assert result.has("POI_DUPLICATE")
        assert result.passed


class TestBudget:
    def test_exceeded(self):
        plan = make_plan([[item("09:00", "10:00", "武侯祠", cost=800)]], budget_limit=500)
        result = verify_plan(plan)
        assert result.has("BUDGET_EXCEEDED")

    def test_within_budget(self):
        plan = make_plan([[item("09:00", "10:00", "武侯祠", cost=100)]], budget_limit=500)
        assert not verify_plan(plan).has("BUDGET_EXCEEDED")

    def test_inconsistent_breakdown(self):
        plan = make_plan([], budget={"transport": 100, "accommodation": 200, "total": 400})
        assert verify_plan(plan).has("BUDGET_INCONSISTENT")


class TestDayLoad:
    def test_overload(self):
        plan = make_plan([[item("08:00", "09:00", "武侯祠"), item("20:00", "21:00", "宽窄巷子")]])
        assert verify_plan(plan).has("DAY_OVERLOAD")

    def test_normal_day(self):
        plan = make_plan([[item("09:00", "11:00", "武侯祠"), item("14:00", "16:00", "宽窄巷子")]])
        assert not verify_plan(plan).has("DAY_OVERLOAD")

    def test_empty_day(self):
        plan = make_plan([[]])
        assert verify_plan(plan).has("EMPTY_DAY")


class TestResultApi:
    def test_counts_and_prompt_lines(self):
        plan = make_plan([[item("09:00", "11:00", "武侯祠"), item("10:30", "12:00", "宽窄巷子")]])
        result = verify_plan(plan)
        assert result.count_by_code()["TIME_OVERLAP"] >= 1
        assert result.checked_items == 2
        assert result.checked_days == 1
        lines = result.as_prompt_lines()
        assert lines and "时间重叠" in lines[0]

    def test_to_dict(self):
        plan = make_plan([[item("09:00", "10:00", "锦里夜市")]])
        data = verify_plan(plan, candidates=CANDIDATES).to_dict()
        assert data["passed"] is False
        assert data["error_count"] >= 1
        assert isinstance(data["violations"], list)
