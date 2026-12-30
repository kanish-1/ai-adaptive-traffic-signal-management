import io
import cv2
import numpy as np
import pytest

from app import create_app
from config import TestingConfig
from database.models import Road, VehicleCount, db


@pytest.fixture()
def client(tmp_path):
    class TempTestConfig(TestingConfig):
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        SAMPLE_DATA_FOLDER = str(tmp_path / "sample_data")

    app = create_app(config_class=TempTestConfig, seed_demo=True)
    with app.test_client() as test_client:
        with app.app_context():
            yield test_client


def test_health_and_pages(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["database_connected"] is True
    assert data["simulation_only"] is True

    for page in ["/", "/dashboard", "/analytics", "/settings"]:
        p = client.get(page)
        assert p.status_code == 200


def test_dashboard_traffic_and_db_crud(client):
    assert Road.query.count() == 4
    assert VehicleCount.query.count() > 0

    dash = client.get("/api/dashboard").get_json()
    assert dash["kpis"]["monitored_roads"] == 4
    assert dash["kpis"]["total_vehicles_detected"] > 0
    assert dash["simulation_only"] is True

    traf = client.get("/api/traffic?road=N&limit=5")
    assert traf.status_code == 200
    assert len(traf.get_json()["roads"]) == 1

    bad = client.get("/api/traffic?road=Z")
    assert bad.status_code == 404


def test_detection_and_invalid_inputs(client):
    res = client.post("/api/detect", json={"road_code": "N", "mode": "demo", "seed": 7})
    assert res.status_code == 200
    body = res.get_json()
    assert body["detection"]["totals"]["total"] >= 1

    # Invalid road code
    bad_road = client.post("/api/detect", json={"road_code": "INVALID", "mode": "demo"})
    assert bad_road.status_code == 400

    # Missing video file
    missing = client.post("/api/detect", json={"road_code": "N", "mode": "video", "video_filename": "nope.mp4"})
    assert missing.status_code == 404


def test_upload_image_detection(client):
    # Create synthetic test image with a vehicle rectangle
    img = np.full((360, 640, 3), (52, 56, 62), dtype=np.uint8)
    cv2.rectangle(img, (120, 100), (180, 190), (200, 120, 40), -1)
    cv2.rectangle(img, (400, 120), (470, 220), (40, 180, 240), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    data = {
        "road_code": "E",
        "file": (io.BytesIO(buf.tobytes()), "test_frame.jpg"),
    }
    res = client.post("/api/upload-video", data=data, content_type="multipart/form-data")
    assert res.status_code == 201
    body = res.get_json()
    assert body["file_type"] == "image"
    assert body["detection"]["totals"]["total"] >= 1


def test_signals_predictions_analytics_settings_logs(client):
    sig = client.get("/api/signals")
    assert sig.status_code == 200
    assert sig.get_json()["current_plan"]["safety_check_passed"] is True

    rec = client.post(
        "/api/signals/recommend",
        json={"pedestrian_requested": True, "emergency_road_code": "W", "counts": {"N": 10, "S": 12, "E": 8, "W": 28}},
    )
    assert rec.status_code == 200
    rec_body = rec.get_json()
    assert rec_body["plan"]["emergency_override"] is True
    assert rec_body["plan"]["active_direction_group"] == "EW"

    pred = client.get("/api/predictions?refresh=true")
    assert pred.status_code == 200
    assert len(pred.get_json()["predictions"]) == 4

    ana = client.get("/api/analytics")
    assert ana.status_code == 200
    assert "comparison" in ana.get_json()

    # Settings validation: reject min_green > max_green
    bad_set = client.post("/api/settings", json={"settings": {"min_green_seconds": 50, "max_green_seconds": 20}})
    assert bad_set.status_code == 400

    good_set = client.post(
        "/api/settings",
        json={
            "settings": {"min_green_seconds": 12, "max_green_seconds": 55},
            "roads": [{"code": "N", "priority_weight": 1.3, "lane_count": 3}],
        },
    )
    assert good_set.status_code == 200
    assert good_set.get_json()["settings"]["min_green_seconds"] == 12

    logs = client.get("/api/logs?limit=10")
    assert logs.status_code == 200
    assert logs.get_json()["count"] > 0
