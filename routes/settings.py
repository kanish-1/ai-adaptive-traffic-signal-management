from flask import Blueprint, jsonify, request

from database.db_init import log_event
from database.models import Road, Setting, db

settings_bp = Blueprint("settings", __name__)


@settings_bp.route("/api/settings", methods=["GET"])
def get_settings():
    settings = Setting.query.order_by(Setting.key).all()
    roads = Road.query.order_by(Road.id).all()
    return jsonify(
        {
            "settings": {s.key: s.parsed_value() for s in settings},
            "settings_meta": [s.to_dict() for s in settings],
            "roads": [r.to_dict() for r in roads],
        }
    )


@settings_bp.route("/api/settings", methods=["POST"])
def update_settings():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400

    updated_keys = []
    settings_in = payload.get("settings", {})
    if isinstance(settings_in, dict):
        for key, raw_val in settings_in.items():
            row = Setting.query.filter_by(key=key).first()
            if not row:
                continue
            try:
                if row.value_type == "int":
                    val = int(raw_val)
                    if key in {"min_green_seconds", "max_green_seconds", "fixed_green_seconds"} and (val < 5 or val > 180):
                        return jsonify({"error": f"{key} must be between 5 and 180 seconds."}), 400
                    if key in {"yellow_seconds", "all_red_seconds"} and (val < 1 or val > 15):
                        return jsonify({"error": f"{key} must be between 1 and 15 seconds."}), 400
                    row.value = str(val)
                elif row.value_type == "float":
                    val = float(raw_val)
                    if key == "simulation_speed" and (val < 0.2 or val > 10.0):
                        return jsonify({"error": "simulation_speed must be between 0.2 and 10.0."}), 400
                    if key == "yolo_confidence" and (val < 0.05 or val > 0.90):
                        return jsonify({"error": "yolo_confidence must be between 0.05 and 0.90."}), 400
                    row.value = str(val)
                elif row.value_type == "bool":
                    row.value = "true" if str(raw_val).lower() in {"1", "true", "yes", "on"} else "false"
                else:
                    if key == "operating_mode" and str(raw_val).lower() not in {"demo", "video"}:
                        return jsonify({"error": "operating_mode must be 'demo' or 'video'."}), 400
                    row.value = str(raw_val).strip()
                updated_keys.append(key)
            except (TypeError, ValueError):
                return jsonify({"error": f"Invalid value for setting '{key}'."}), 400

    # Ensure min_green <= max_green invariant
    min_row = Setting.query.filter_by(key="min_green_seconds").first()
    max_row = Setting.query.filter_by(key="max_green_seconds").first()
    if min_row and max_row and int(min_row.value) > int(max_row.value):
        db.session.rollback()
        return jsonify({"error": "min_green_seconds cannot exceed max_green_seconds."}), 400

    # Optional road priority updates
    roads_in = payload.get("roads", [])
    updated_roads = []
    if isinstance(roads_in, list):
        for r_in in roads_in:
            if not isinstance(r_in, dict) or "code" not in r_in:
                continue
            road = Road.query.filter_by(code=str(r_in["code"]).upper()).first()
            if not road:
                continue
            if "priority_weight" in r_in:
                try:
                    pw = float(r_in["priority_weight"])
                    if pw < 0.5 or pw > 3.0:
                        return jsonify({"error": f"priority_weight for {road.name} must be between 0.5 and 3.0."}), 400
                    road.priority_weight = round(pw, 2)
                except (TypeError, ValueError):
                    return jsonify({"error": f"Invalid priority_weight for {road.name}."}), 400
            if "lane_count" in r_in:
                try:
                    lc = int(r_in["lane_count"])
                    if lc < 1 or lc > 6:
                        return jsonify({"error": f"lane_count for {road.name} must be between 1 and 6."}), 400
                    road.lane_count = lc
                except (TypeError, ValueError):
                    return jsonify({"error": f"Invalid lane_count for {road.name}."}), 400
            updated_roads.append(road.code)

    if updated_keys or updated_roads:
        log_event(
            "INFO",
            "SYSTEM",
            "Updated configuration settings.",
            {"settings": updated_keys, "roads": updated_roads},
        )
        db.session.commit()

    all_settings = Setting.query.order_by(Setting.key).all()
    all_roads = Road.query.order_by(Road.id).all()
    return jsonify(
        {
            "message": "Settings updated successfully.",
            "updated_settings": updated_keys,
            "updated_roads": updated_roads,
            "settings": {s.key: s.parsed_value() for s in all_settings},
            "roads": [r.to_dict() for r in all_roads],
        }
    )
