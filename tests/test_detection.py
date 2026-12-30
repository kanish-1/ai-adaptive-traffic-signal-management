import os
import pytest

from ai.density_prediction import DensityPredictor
from ai.vehicle_detection import VehicleDetector, generate_sample_traffic_video


def test_sample_video_detection_and_lane_counts(tmp_path):
    video_path = str(tmp_path / "sample.mp4")
    generate_sample_traffic_video(video_path, num_frames=30, fps=15)
    assert os.path.exists(video_path)

    detector = VehicleDetector(model_path="nonexistent_model.pt")
    result = detector.detect_video(video_path, road_code="N", lane_count=2, max_sampled_frames=6)

    assert result.frames_processed >= 2
    assert result.total_video_frames >= 20
    assert result.totals["total"] >= 1
    assert result.peak_total >= result.totals["total"]
    assert result.min_total <= result.peak_total
    assert result.backend == "opencv_mog2"
    assert "1" in {str(k) for k in result.lane_counts.keys()}
    assert "2" in {str(k) for k in result.lane_counts.keys()}
    assert result.preview_base64 and result.preview_base64.startswith("data:image/jpeg;base64,")


def test_overhead_moving_vehicles_mp4_detection(tmp_path):
    import cv2
    import numpy as np

    video_path = str(tmp_path / "overhead_intersection.mp4")
    w, h = 640, 360
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
    cars = [
        (80, 140, 36, 20, 6, 0),
        (200, 145, 36, 20, 5, 0),
        (480, 195, 36, 20, -6, 0),
        (300, 40, 20, 36, 0, 6),
        (340, 280, 20, 36, 0, -5),
    ]
    for f in range(40):
        frame = np.full((h, w, 3), (62, 66, 72), dtype=np.uint8)
        for x, y, cw, ch, vx, vy in cars:
            cx = (x + f * vx) % (w - cw)
            cy = (y + f * vy) % (h - ch)
            cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), (220, 180, 80), -1)
        writer.write(frame)
    writer.release()

    detector = VehicleDetector(model_path="nonexistent_model.pt", motion_assist=True)
    res = detector.detect_video(video_path, road_code="E", lane_count=2, max_sampled_frames=6)
    assert res.peak_total >= 4
    assert res.motion_assist_used is True


def test_demo_detection_generation():
    detector = VehicleDetector(model_path="nonexistent_model.pt")
    res = detector.generate_demo_detection(road_code="E", lane_count=2, seed=123)
    assert res.source_mode == "demo"
    assert res.totals["total"] >= 1
    assert res.preview_base64 is not None


def test_missing_video_raises_file_not_found():
    detector = VehicleDetector(model_path="nonexistent_model.pt")
    with pytest.raises(FileNotFoundError):
        detector.detect_video("/tmp/does_not_exist_traffic_12345.mp4")


def test_density_predictor_confidence_rules():
    pred = DensityPredictor()

    # Empty history
    empty_res = pred.predict([])
    assert empty_res["predicted_count"] == 0.0
    assert empty_res["confidence_score"] is None

    # Short history (< 6 points) -> confidence MUST be None
    short_res = pred.predict([10, 12, 14])
    assert short_res["predicted_count"] > 0
    assert short_res["confidence_score"] is None
    assert short_res["confidence_method"] == "insufficient_history"

    # Sufficient history (>= 6 points) -> confidence computed
    long_res = pred.predict([12, 14, 15, 17, 19, 21, 22, 24], horizon_minutes=15)
    assert long_res["predicted_count"] >= 15
    assert long_res["predicted_density"] in {"Medium", "High"}
    assert long_res["confidence_score"] is not None
    assert 0.35 <= long_res["confidence_score"] <= 0.95
