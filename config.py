import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "smart-traffic-dev-secret-key")
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", f"sqlite:///{os.path.join(BASE_DIR, 'traffic.db')}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    SAMPLE_DATA_FOLDER = os.path.join(BASE_DIR, "sample_data")
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB upload limit
    ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
    ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp"}

    # YOLO model settings (optional; falls back cleanly to OpenCV/demo mode)
    YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "yolov8n.pt")
    YOLO_CONFIDENCE = float(os.environ.get("YOLO_CONFIDENCE", "0.35"))

    # Safety & simulation defaults (RECOMMENDATION / SIMULATION MODE ONLY)
    SIMULATION_ONLY = True
    DEFAULT_MIN_GREEN = 10
    DEFAULT_MAX_GREEN = 60
    DEFAULT_YELLOW = 3
    DEFAULT_ALL_RED = 2
    DEFAULT_PEDESTRIAN_TIME = 12
    DEFAULT_FIXED_GREEN = 30
    DEFAULT_MODE = "demo"


class TestingConfig(Config):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
