from traffic.safety_rules import (
    build_safe_signal_map,
    enforce_timing_bounds,
    validate_signal_states,
)
from traffic.signal_optimizer import AdaptiveSignalOptimizer


def _sample_roads(n=25, s=20, e=8, w=6):
    return [
        {"road_id": 1, "name": "North", "code": "N", "direction_group": "NS", "total_count": n, "queue_estimate": n * 0.5, "avg_wait_seconds": 30, "priority_weight": 1.1},
        {"road_id": 2, "name": "South", "code": "S", "direction_group": "NS", "total_count": s, "queue_estimate": s * 0.5, "avg_wait_seconds": 25, "priority_weight": 1.0},
        {"road_id": 3, "name": "East", "code": "E", "direction_group": "EW", "total_count": e, "queue_estimate": e * 0.5, "avg_wait_seconds": 12, "priority_weight": 1.0},
        {"road_id": 4, "name": "West", "code": "W", "direction_group": "EW", "total_count": w, "queue_estimate": w * 0.5, "avg_wait_seconds": 10, "priority_weight": 0.9},
    ]


def test_enforce_timing_bounds():
    assert enforce_timing_bounds(2, min_green=10, max_green=60) == 10
    assert enforce_timing_bounds(120, min_green=10, max_green=60) == 60
    assert enforce_timing_bounds(34, min_green=10, max_green=60) == 34


def test_conflicting_signal_prevention():
    unsafe = {"N": "GREEN", "S": "RED", "E": "GREEN", "W": "RED"}
    ok, errors = validate_signal_states(unsafe)
    assert not ok
    assert any("SAFETY VIOLATION" in e for e in errors)

    safe_ns = build_safe_signal_map("NS", "GREEN")
    ok, errors = validate_signal_states(safe_ns)
    assert ok
    assert safe_ns == {"N": "GREEN", "S": "GREEN", "E": "RED", "W": "RED"}

    all_red = build_safe_signal_map("NS", "ALL_RED")
    assert all_red == {"N": "RED", "S": "RED", "E": "RED", "W": "RED"}


def test_adaptive_priority_selection_and_bounds():
    opt = AdaptiveSignalOptimizer(min_green=12, max_green=55, yellow_seconds=3, all_red_seconds=2)
    plan = opt.recommend(_sample_roads(n=32, s=22, e=7, w=5))

    assert plan["mode"] == "SIMULATION_ONLY"
    assert plan["active_direction_group"] == "NS"
    assert plan["safety_check_passed"] is True
    assert 12 <= plan["green_duration"] <= 55
    assert plan["yellow_duration"] == 3
    assert plan["all_red_duration"] == 2
    assert plan["comparison"]["adaptive_estimated_wait_seconds"] < plan["comparison"]["fixed_estimated_wait_seconds"]


def test_emergency_override_and_pedestrian():
    opt = AdaptiveSignalOptimizer(min_green=10, max_green=60, pedestrian_seconds=14)
    plan = opt.recommend(
        _sample_roads(n=30, s=25, e=5, w=4),
        pedestrian_requested=True,
        emergency_road_code="E",
    )
    assert plan["emergency_override"] is True
    assert plan["active_direction_group"] == "EW"
    assert plan["active_road"]["code"] == "E"
    assert plan["pedestrian_duration"] == 14
    assert plan["safety_check_passed"] is True
