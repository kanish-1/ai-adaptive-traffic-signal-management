import os
from flask import Flask, jsonify, render_template

from ai.vehicle_detection import VehicleDetector, generate_sample_traffic_video
from config import Config
from database.db_init import init_db
from database.models import db
from routes.analytics import analytics_bp
from routes.dashboard import dashboard_bp
from routes.detection import detection_bp
from routes.settings import settings_bp
from routes.signals import signals_bp


def create_app(config_class=Config, seed_demo: bool = True) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["SAMPLE_DATA_FOLDER"], exist_ok=True)

    # Generate lightweight sample traffic video once if missing
    sample_video = os.path.join(app.config["SAMPLE_DATA_FOLDER"], "sample_traffic.mp4")
    if not app.config.get("TESTING") and not os.path.exists(sample_video):
        try:
            generate_sample_traffic_video(sample_video)
        except Exception:
            pass

    db.init_app(app)
    init_db(app, seed_demo=seed_demo)

    # Initialize hybrid YOLO / OpenCV MOG2 detector
    app.config["VEHICLE_DETECTOR"] = VehicleDetector(
        model_path=app.config["YOLO_MODEL_PATH"],
        confidence=app.config["YOLO_CONFIDENCE"],
        iou=app.config["YOLO_IOU"],
        imgsz=app.config["YOLO_IMGSZ"],
        motion_assist=app.config["MOTION_ASSIST_ENABLED"],
    )

    # Register REST API blueprints
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(detection_bp)
    app.register_blueprint(signals_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(settings_bp)

    # Frontend template routes
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/dashboard")
    def dashboard():
        return render_template("dashboard.html")

    @app.route("/analytics")
    def analytics():
        return render_template("analytics.html")

    @app.route("/settings")
    def settings():
        return render_template("settings.html")

    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"error": "Resource not found."}), 404

    @app.errorhandler(413)
    def file_too_large(_err):
        return jsonify({"error": "Uploaded file exceeds maximum allowed size (100 MB)."}), 413

    @app.errorhandler(500)
    def internal_error(_err):
        return jsonify({"error": "Internal server error."}), 500

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
