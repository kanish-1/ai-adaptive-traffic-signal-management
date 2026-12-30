import os
import random
from datetime import datetime, timezone
from flask import Blueprint, current_app, jsonify, request
from werkzeug.utils import secure_filename

from ai.vehicle_detection import generate_sample_traffic_video
from database.db_init import classify_density, log_event
from database.models import Road, VehicleCount, db

detection_bp = Blueprint("detection", __name__)


def _allowed_extension(filename: str, allowed: set[str]) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


def _persist_detection(road: Road, result) -> VehicleCount:
    totals = result.totals
    total = int(totals.get("total", 0))
    queue_est = round(total * 0.48, 2)
    avg_wait = round(10.5 + total * 0.88, 1)
    density = classify_density(total)

    # Save road-level aggregate count (lane_number=0)
    road_record = VehicleCount(
        road_id=road.id,
        timestamp=datetime.now(timezone.utc),
        lane_number=0,
        car_count=int(totals.get("car", 0)),
        motorcycle_count=int(totals.get("motorcycle", 0)),
        bus_count=int(totals.get("bus", 0)),
        truck_count=int(totals.get("truck", 0)),
        total_count=total,
        queue_estimate=queue_est,
        avg_wait_seconds=avg_wait,
        density_level=density,
        source_mode=result.source_mode,
        source_name=result.source_name,
        detection_backend=result.backend,
    )
    db.session.add(road_record)

    # Save per-lane counts
    for lane_num, counts in result.lane_counts.items():
        lane_total = int(counts.get("total", 0))
        db.session.add(
            VehicleCount(
                road_id=road.id,
                timestamp=road_record.timestamp,
                lane_number=int(lane_num),
                car_count=int(counts.get("car", 0)),
                motorcycle_count=int(counts.get("motorcycle", 0)),
                bus_count=int(counts.get("bus", 0)),
                truck_count=int(counts.get("truck", 0)),
                total_count=lane_total,
                queue_estimate=round(lane_total * 0.5, 2),
                avg_wait_seconds=avg_wait,
                density_level=classify_density(lane_total * road.lane_count),
                source_mode=result.source_mode,
                source_name=result.source_name,
                detection_backend=result.backend,
            )
        )

    log_event(
        "INFO",
        "DETECTION",
        f"Detected {total} vehicles on {road.name} ({result.backend}, mode={result.source_mode}).",
        {"road": road.code, "totals": totals, "source": result.source_name},
    )
    db.session.commit()
    return road_record


@detection_bp.route("/api/detector/status", methods=["GET"])
def detector_status():
    detector = current_app.config["VEHICLE_DETECTOR"]
    return jsonify(
        {
            **detector.status(),
            "camera_available": detector.check_camera(0),
            "sample_video_available": os.path.exists(
                os.path.join(current_app.config["SAMPLE_DATA_FOLDER"], "sample_traffic.mp4")
            ),
        }
    )


@detection_bp.route("/api/detect", methods=["POST"])
def run_detection():
    payload = request.get_json(silent=True) or {}
    road_code = str(payload.get("road_code", "N")).strip().upper()
    mode = str(payload.get("mode", "demo")).strip().lower()
    video_filename = payload.get("video_filename")

    road = Road.query.filter_by(code=road_code).first()
    if not road:
        return jsonify({"error": f"Invalid road_code '{road_code}'. Expected N, S, E, or W."}), 400

    detector = current_app.config["VEHICLE_DETECTOR"]
    raw_conf = payload.get("confidence")
    conf_override = None
    if raw_conf is not None and str(raw_conf).strip() != "":
        try:
            conf_override = max(0.05, min(0.95, float(raw_conf)))
        except (TypeError, ValueError):
            return jsonify({"error": "confidence must be a number between 0.05 and 0.95."}), 400

    motion_assist = payload.get("motion_assist")
    if motion_assist is not None:
        motion_assist = bool(motion_assist) if isinstance(motion_assist, bool) else str(motion_assist).lower() in {"1", "true", "yes", "on"}

    try:
        if mode == "sample_video":
            sample_path = os.path.join(current_app.config["SAMPLE_DATA_FOLDER"], "sample_traffic.mp4")
            if not os.path.exists(sample_path):
                generate_sample_traffic_video(sample_path)
            result = detector.detect_video(
                sample_path,
                road_code=road.code,
                lane_count=road.lane_count,
                conf_override=conf_override,
                motion_assist=motion_assist,
            )
        elif mode == "video":
            if not video_filename:
                return jsonify({"error": "video_filename is required when mode='video'."}), 400
            safe_name = secure_filename(str(video_filename))
            video_path = os.path.join(current_app.config["UPLOAD_FOLDER"], safe_name)
            if not os.path.exists(video_path):
                log_event("ERROR", "DETECTION", f"Requested video file not found: {safe_name}")
                db.session.commit()
                return jsonify({"error": f"Video file '{safe_name}' not found in uploads."}), 404
            result = detector.detect_video(
                video_path,
                road_code=road.code,
                lane_count=road.lane_count,
                conf_override=conf_override,
                motion_assist=motion_assist,
            )
        elif mode == "camera":
            if not detector.check_camera(0):
                log_event("WARNING", "DETECTION", f"Camera unavailable for {road.name}; falling back to demo detection.")
                db.session.commit()
                result = detector.generate_demo_detection(
                    road_code=road.code, lane_count=road.lane_count, seed=random.randint(1, 99999)
                )
                result.warnings.append("Live camera feed unavailable; returned simulated demo detection instead.")
            else:
                result = detector.generate_demo_detection(road_code=road.code, lane_count=road.lane_count)
                result.camera_available = True
        else:
            # Explicit demo mode
            seed = payload.get("seed")
            if seed is None:
                seed = random.randint(1, 100000)
            result = detector.generate_demo_detection(
                road_code=road.code, lane_count=road.lane_count, seed=int(seed)
            )
    except FileNotFoundError as exc:
        log_event("ERROR", "DETECTION", str(exc))
        db.session.commit()
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        log_event("ERROR", "DETECTION", str(exc))
        db.session.commit()
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        log_event("ERROR", "DETECTION", f"Unexpected detection error: {exc}")
        db.session.commit()
        return jsonify({"error": "Vehicle detection failed.", "details": str(exc)}), 500

    record = _persist_detection(road, result)
    return jsonify(
        {
            "message": "Detection completed successfully.",
            "record": record.to_dict(),
            "detection": result.to_dict(),
        }
    )


@detection_bp.route("/api/upload-video", methods=["POST"])
def upload_video():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request. Upload using form field 'file'."}), 400

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "No file selected for upload."}), 400

    road_code = str(request.form.get("road_code", "N")).strip().upper()
    road = Road.query.filter_by(code=road_code).first()
    if not road:
        return jsonify({"error": f"Invalid road_code '{road_code}'. Expected N, S, E, or W."}), 400

    filename = secure_filename(file.filename)
    allowed_vid = current_app.config["ALLOWED_VIDEO_EXTENSIONS"]
    allowed_img = current_app.config["ALLOWED_IMAGE_EXTENSIONS"]

    is_video = _allowed_extension(filename, allowed_vid)
    is_image = _allowed_extension(filename, allowed_img)
    if not (is_video or is_image):
        return (
            jsonify(
                {
                    "error": "Unsupported file type.",
                    "allowed_video": sorted(allowed_vid),
                    "allowed_image": sorted(allowed_img),
                }
            ),
            400,
        )

    raw_conf = request.form.get("confidence")
    conf_override = None
    if raw_conf is not None and str(raw_conf).strip() != "":
        try:
            conf_override = max(0.05, min(0.95, float(raw_conf)))
        except (TypeError, ValueError):
            return jsonify({"error": "confidence must be a number between 0.05 and 0.95."}), 400

    raw_motion = request.form.get("motion_assist")
    motion_assist = None
    if raw_motion is not None:
        motion_assist = str(raw_motion).lower() in {"1", "true", "yes", "on"}

    os.makedirs(current_app.config["UPLOAD_FOLDER"], exist_ok=True)
    save_path = os.path.join(current_app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    detector = current_app.config["VEHICLE_DETECTOR"]
    try:
        if is_video:
            result = detector.detect_video(
                save_path,
                road_code=road.code,
                lane_count=road.lane_count,
                conf_override=conf_override,
                motion_assist=motion_assist,
            )
        else:
            result = detector.detect_image(
                save_path,
                road_code=road.code,
                lane_count=road.lane_count,
                conf_override=conf_override,
            )
    except Exception as exc:
        log_event("ERROR", "DETECTION", f"Failed to process uploaded media '{filename}': {exc}")
        db.session.commit()
        return jsonify({"error": f"Could not process uploaded file: {exc}"}), 400

    record = _persist_detection(road, result)
    return jsonify(
        {
            "message": f"Uploaded and analyzed '{filename}' successfully.",
            "filename": filename,
            "file_type": "video" if is_video else "image",
            "record": record.to_dict(),
            "detection": result.to_dict(),
        }
    ), 201
