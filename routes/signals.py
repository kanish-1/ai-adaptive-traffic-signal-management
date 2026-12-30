import json
from datetime import datetime, timedelta, timezone
from flask import Blueprint, jsonify, request

from database.db_init import get_settings_dict, log_event
from database.models import Road, SignalHistory, SignalRecommendation, db
from routes.helpers import get_latest_roads_snapshot
from traffic.safety_rules import build_safe_signal_map
from traffic.signal_optimizer import AdaptiveSignalOptimizer

signals_bp = Blueprint("signals", __name__)


def _build_optimizer(settings: dict) -> AdaptiveSignalOptimizer:
    return AdaptiveSignalOptimizer(
        min_green=settings.get("min_green_seconds", 10),
        max_green=settings.get("max_green_seconds", 60),
        yellow_seconds=settings.get("yellow_seconds", 3),
        all_red_seconds=settings.get("all_red_seconds", 2),
        pedestrian_seconds=settings.get("pedestrian_seconds", 12),
        fixed_green_seconds=settings.get("fixed_green_seconds", 30),
    )


@signals_bp.route("/api/signals", methods=["GET"])
def get_signals():
    settings = get_settings_dict()
    snapshot = get_latest_roads_snapshot()
    optimizer = _build_optimizer(settings)
    current_plan = optimizer.recommend(snapshot)

    latest_rec = (
        SignalRecommendation.query.order_by(
            SignalRecommendation.created_at.desc(), SignalRecommendation.id.desc()
        ).first()
    )
    history = (
        SignalHistory.query.order_by(SignalHistory.start_time.desc(), SignalHistory.id.desc())
        .limit(12)
        .all()
    )

    return jsonify(
        {
            "simulation_only": True,
            "current_plan": current_plan,
            "signal_states": current_plan["signal_states"],
            "latest_saved_recommendation": latest_rec.to_dict() if latest_rec else None,
            "recent_history": [h.to_dict() for h in history],
            "limits": {
                "min_green_seconds": optimizer.min_green,
                "max_green_seconds": optimizer.max_green,
                "yellow_seconds": optimizer.yellow_seconds,
                "all_red_seconds": optimizer.all_red_seconds,
                "pedestrian_seconds": optimizer.pedestrian_seconds,
                "fixed_green_seconds": optimizer.fixed_green_seconds,
            },
        }
    )


@signals_bp.route("/api/signals/recommend", methods=["POST"])
def recommend_signals():
    payload = request.get_json(silent=True) or {}
    settings = get_settings_dict()
    optimizer = _build_optimizer(settings)

    pedestrian_requested = bool(payload.get("pedestrian_requested", False)) and bool(
        settings.get("pedestrian_enabled", True)
    )
    emergency_road_code = payload.get("emergency_road_code")
    if emergency_road_code and not bool(settings.get("emergency_priority_enabled", True)):
        return jsonify({"error": "Emergency priority override is disabled in Settings."}), 400

    # Optional custom counts for what-if simulation testing
    custom_counts = payload.get("counts")
    snapshot = get_latest_roads_snapshot()
    if isinstance(custom_counts, dict):
        for r in snapshot:
            code = r["code"]
            if code in custom_counts:
                try:
                    val = max(0, int(custom_counts[code]))
                except (TypeError, ValueError):
                    return jsonify({"error": f"Invalid count value for road '{code}'."}), 400
                r["total_count"] = val
                r["queue_estimate"] = round(val * 0.45, 2)
                r["avg_wait_seconds"] = round(10.0 + val * 0.9, 1)

    plan = optimizer.recommend(
        snapshot,
        pedestrian_requested=pedestrian_requested,
        emergency_road_code=emergency_road_code,
    )

    active_road = Road.query.filter_by(code=plan["active_road"]["code"]).first()
    next_road = (
        Road.query.filter_by(code=plan["next_road"]["code"]).first()
        if plan.get("next_road")
        else None
    )
    emergency_road = (
        Road.query.filter_by(code=plan["emergency_road_code"]).first()
        if plan.get("emergency_road_code")
        else None
    )

    rec = SignalRecommendation(
        active_road_id=active_road.id,
        next_road_id=next_road.id if next_road else None,
        active_direction_group=plan["active_direction_group"],
        green_duration=plan["green_duration"],
        yellow_duration=plan["yellow_duration"],
        all_red_duration=plan["all_red_duration"],
        pedestrian_duration=plan["pedestrian_duration"],
        emergency_override=plan["emergency_override"],
        emergency_road_id=emergency_road.id if emergency_road else None,
        rationale=plan["rationale"],
        plan_json=json.dumps(plan["road_plans"]),
        algorithm_mode="adaptive",
        estimated_wait_reduction_pct=plan["comparison"]["estimated_wait_reduction_pct"],
    )
    db.session.add(rec)

    now = datetime.now(timezone.utc)
    db.session.add(
        SignalHistory(
            road_id=active_road.id,
            start_time=now,
            end_time=now + timedelta(seconds=plan["green_duration"]),
            phase="GREEN",
            duration_seconds=plan["green_duration"],
            vehicle_count_at_start=plan["active_road"]["total_count"],
            avg_wait_seconds=plan["comparison"]["adaptive_estimated_wait_seconds"],
            mode="adaptive",
            is_emergency=plan["emergency_override"],
            notes=plan["rationale"][:250],
        )
    )
    db.session.add(
        SignalHistory(
            road_id=active_road.id,
            start_time=now,
            end_time=now + timedelta(seconds=optimizer.fixed_green_seconds),
            phase="GREEN",
            duration_seconds=optimizer.fixed_green_seconds,
            vehicle_count_at_start=plan["active_road"]["total_count"],
            avg_wait_seconds=plan["comparison"]["fixed_estimated_wait_seconds"],
            mode="fixed",
            is_emergency=False,
            notes="Fixed-time baseline comparison",
        )
    )

    log_event(
        "WARNING" if plan["emergency_override"] else "INFO",
        "SIGNAL",
        f"Recommended {plan['active_direction_group']} green ({plan['green_duration']}s, lead: {active_road.name})"
        + (" [EMERGENCY OVERRIDE]" if plan["emergency_override"] else "")
        + " (simulation only).",
        {
            "active_road": active_road.code,
            "green_duration": plan["green_duration"],
            "pedestrian_duration": plan["pedestrian_duration"],
            "safety_check_passed": plan["safety_check_passed"],
        },
    )
    db.session.commit()

    return jsonify(
        {
            "message": "Signal recommendation generated (SIMULATION MODE ONLY).",
            "recommendation_id": rec.id,
            "plan": plan,
            "signal_states": build_safe_signal_map(plan["active_direction_group"], "GREEN"),
        }
    )
