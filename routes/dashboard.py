from datetime import datetime, timezone
from flask import Blueprint, current_app, jsonify, request
from sqlalchemy import text

from database.db_init import classify_density, get_settings_dict
from database.models import (
    Road,
    SignalRecommendation,
    SystemLog,
    TrafficPrediction,
    VehicleCount,
    db,
)
from routes.helpers import get_latest_roads_snapshot
from traffic.safety_rules import build_safe_signal_map

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/api/health", methods=["GET"])
def health():
    db_ok = True
    try:
        db.session.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    detector = current_app.config.get("VEHICLE_DETECTOR")
    return jsonify(
        {
            "status": "ok" if db_ok else "degraded",
            "database_connected": db_ok,
            "simulation_only": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "detector": detector.status() if detector else {"backend": "unavailable"},
        }
    ), (200 if db_ok else 503)


@dashboard_bp.route("/api/dashboard", methods=["GET"])
def get_dashboard():
    snapshot = get_latest_roads_snapshot()
    total_vehicles = sum(r["total_count"] for r in snapshot)
    monitored_roads = len(snapshot)
    avg_wait = (
        round(sum(r["avg_wait_seconds"] for r in snapshot) / monitored_roads, 1)
        if monitored_roads
        else 0.0
    )
    overall_density = classify_density(total_vehicles / max(1, monitored_roads))

    latest_rec = (
        SignalRecommendation.query.order_by(
            SignalRecommendation.created_at.desc(), SignalRecommendation.id.desc()
        ).first()
    )
    if latest_rec:
        active_group = latest_rec.active_direction_group
        signal_map = build_safe_signal_map(active_group, "GREEN")
        active_signal = {
            "active_road_name": latest_rec.active_road.name if latest_rec.active_road else None,
            "next_road_name": latest_rec.next_road.name if latest_rec.next_road else None,
            "active_direction_group": active_group,
            "green_duration": latest_rec.green_duration,
            "yellow_duration": latest_rec.yellow_duration,
            "all_red_duration": latest_rec.all_red_duration,
            "emergency_override": latest_rec.emergency_override,
            "signal_states": signal_map,
            "estimated_wait_reduction_pct": latest_rec.estimated_wait_reduction_pct,
        }
    else:
        active_signal = {
            "active_road_name": None,
            "next_road_name": None,
            "active_direction_group": "NS",
            "green_duration": 30,
            "yellow_duration": 3,
            "all_red_duration": 2,
            "emergency_override": False,
            "signal_states": build_safe_signal_map("NS", "GREEN"),
            "estimated_wait_reduction_pct": None,
        }

    settings = get_settings_dict()
    recent_logs = (
        SystemLog.query.order_by(SystemLog.timestamp.desc(), SystemLog.id.desc())
        .limit(8)
        .all()
    )
    latest_preds = (
        TrafficPrediction.query.order_by(TrafficPrediction.created_at.desc())
        .limit(4)
        .all()
    )
    has_demo = any(r["source_mode"] == "demo" for r in snapshot)

    return jsonify(
        {
            "project_title": "AI-Powered Adaptive Traffic Signal Management",
            "system_status": "ONLINE (SIMULATION MODE)",
            "simulation_only": True,
            "operating_mode": settings.get("operating_mode", "demo"),
            "data_notice": "Simulated demo data active" if has_demo else "Uploaded video/camera detection data",
            "kpis": {
                "total_vehicles_detected": total_vehicles,
                "monitored_roads": monitored_roads,
                "current_traffic_density": overall_density,
                "average_wait_seconds": avg_wait,
                "active_signal_road": active_signal["active_road_name"] or "N/A",
                "active_direction_group": active_signal["active_direction_group"],
            },
            "roads": snapshot,
            "active_signal": active_signal,
            "latest_predictions": [p.to_dict() for p in latest_preds],
            "recent_logs": [l.to_dict() for l in recent_logs],
        }
    )


@dashboard_bp.route("/api/traffic", methods=["GET"])
def get_traffic():
    road_code = request.args.get("road", "").strip().upper()
    limit = min(100, max(1, request.args.get("limit", 24, type=int)))

    snapshot = get_latest_roads_snapshot()
    if road_code:
        road = Road.query.filter_by(code=road_code).first()
        if not road:
            return jsonify({"error": f"Unknown road code '{road_code}'. Use N, S, E, or W."}), 404
        snapshot = [r for r in snapshot if r["code"] == road_code]
        history_rows = (
            VehicleCount.query.filter_by(road_id=road.id, lane_number=0)
            .order_by(VehicleCount.timestamp.desc())
            .limit(limit)
            .all()
        )
    else:
        history_rows = (
            VehicleCount.query.filter_by(lane_number=0)
            .order_by(VehicleCount.timestamp.desc())
            .limit(limit)
            .all()
        )

    history_rows.reverse()
    return jsonify(
        {
            "roads": snapshot,
            "history": [h.to_dict() for h in history_rows],
            "simulation_only": True,
        }
    )


@dashboard_bp.route("/api/logs", methods=["GET"])
def get_logs():
    level = request.args.get("level", "").strip().upper()
    category = request.args.get("category", "").strip().upper()
    limit = min(200, max(1, request.args.get("limit", 50, type=int)))

    query = SystemLog.query
    if level in {"INFO", "WARNING", "ERROR"}:
        query = query.filter_by(level=level)
    if category:
        query = query.filter_by(category=category)

    rows = query.order_by(SystemLog.timestamp.desc(), SystemLog.id.desc()).limit(limit).all()
    return jsonify({"logs": [r.to_dict() for r in rows], "count": len(rows)})
