import base64
import os
import random
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

# Standard COCO class IDs used by YOLOv8/YOLOv5
COCO_VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

CLASS_COLORS = {
    "car": (56, 189, 248),         # Sky blue (BGR)
    "motorcycle": (52, 211, 153),  # Emerald
    "bus": (251, 191, 36),         # Amber
    "truck": (248, 113, 113),      # Coral red
}


@dataclass
class DetectionResult:
    road_code: str
    lane_counts: dict[int, dict[str, int]] = field(default_factory=dict)
    totals: dict[str, int] = field(
        default_factory=lambda: {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "total": 0}
    )
    boxes: list[dict[str, Any]] = field(default_factory=list)
    backend: str = "opencv_fallback"
    source_mode: str = "demo"
    source_name: str = ""
    frames_processed: int = 0
    preview_base64: str | None = None
    camera_available: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "road_code": self.road_code,
            "lane_counts": {str(k): v for k, v in self.lane_counts.items()},
            "totals": self.totals,
            "boxes_count": len(self.boxes),
            "boxes": self.boxes[:100],
            "backend": self.backend,
            "source_mode": self.source_mode,
            "source_name": self.source_name,
            "frames_processed": self.frames_processed,
            "preview_base64": self.preview_base64,
            "camera_available": self.camera_available,
            "warnings": self.warnings,
        }


class VehicleDetector:
    """
    Hybrid vehicle detector supporting:
    1. Pretrained YOLO (via `ultralytics`) when installed and weights are available.
    2. OpenCV contour/motion-based fallback detector when YOLO is unavailable.
    3. Clearly labelled synthetic demo mode when no camera/video is provided.
    """

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.35):
        self.model_path = model_path
        self.confidence = confidence
        self._yolo_model = None
        self.backend = "opencv_fallback"
        self.yolo_available = False
        self.init_message = ""
        self._try_load_yolo()

    def _try_load_yolo(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore

            if os.path.exists(self.model_path):
                self._yolo_model = YOLO(self.model_path)
                self.yolo_available = True
                self.backend = "yolo"
                self.init_message = f"Loaded YOLO model from {self.model_path}."
            else:
                self.init_message = (
                    f"ultralytics installed, but weights file '{self.model_path}' not found locally. "
                    "Using OpenCV fallback detector."
                )
        except Exception:
            self.init_message = (
                "Pretrained YOLO package (ultralytics) not installed. "
                "Using OpenCV fallback detector (contour/motion detection)."
            )

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "yolo_available": self.yolo_available,
            "model_path": self.model_path,
            "confidence_threshold": self.confidence,
            "message": self.init_message,
        }

    def check_camera(self, camera_index: int | str = 0) -> bool:
        """Safely probe whether a camera device or stream is available."""
        try:
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                cap.release()
                return False
            ok, _ = cap.read()
            cap.release()
            return bool(ok)
        except Exception:
            return False

    def _classify_box_heuristic(self, w: int, h: int, frame_area: int) -> str:
        area_ratio = (w * h) / max(1.0, float(frame_area))
        aspect = w / max(1.0, float(h))
        if area_ratio >= 0.045 and aspect >= 1.2:
            return "bus"
        if area_ratio >= 0.025:
            return "truck"
        if area_ratio <= 0.006 or aspect < 0.72:
            return "motorcycle"
        return "car"

    def _assign_lane(self, cx: float, frame_width: int, lane_count: int) -> int:
        lane_width = max(1.0, frame_width / max(1, lane_count))
        lane_idx = int(cx // lane_width) + 1
        return max(1, min(lane_count, lane_idx))

    def detect_frame(
        self, frame: np.ndarray, lane_count: int = 2
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Detect vehicles in a single BGR frame and return (boxes, annotated_frame)."""
        annotated = frame.copy()
        height, width = frame.shape[:2]
        frame_area = height * width
        boxes: list[dict[str, Any]] = []

        if self._yolo_model is not None:
            results = self._yolo_model(frame, conf=self.confidence, verbose=False)
            for res in results:
                for b in res.boxes:
                    cls_id = int(b.cls[0].item())
                    if cls_id not in COCO_VEHICLE_CLASSES:
                        continue
                    label = COCO_VEHICLE_CLASSES[cls_id]
                    conf = float(b.conf[0].item())
                    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                    cx = (x1 + x2) / 2.0
                    lane = self._assign_lane(cx, width, lane_count)
                    boxes.append(
                        {
                            "label": label,
                            "confidence": round(conf, 3),
                            "bbox": [x1, y1, x2, y2],
                            "lane": lane,
                        }
                    )
        else:
            # OpenCV fallback: detect distinct vehicle silhouettes against road surface
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            # Estimate dominant road background intensity using median
            bg_median = float(np.median(blurred))
            diff = cv2.absdiff(blurred, np.full_like(blurred, int(bg_median)))
            _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < frame_area * 0.0025 or area > frame_area * 0.25:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                # Ignore thin border/lane divider lines
                if h < 12 or w < 10:
                    continue
                if (w / max(1.0, float(h))) > 4.5 or (h / max(1.0, float(w))) > 4.5:
                    continue
                # Exclude outer road shoulder margins (left/right 5%)
                cx = x + w / 2.0
                if cx < width * 0.05 or cx > width * 0.95:
                    continue

                label = self._classify_box_heuristic(w, h, frame_area)
                lane = self._assign_lane(cx, width, lane_count)
                boxes.append(
                    {
                        "label": label,
                        "confidence": None,  # Heuristic fallback does not claim calibrated ML confidence
                        "bbox": [int(x), int(y), int(x + w), int(y + h)],
                        "lane": lane,
                    }
                )

        # Draw lane divider lines
        for lane_i in range(1, max(1, lane_count)):
            lx = int((width / lane_count) * lane_i)
            cv2.line(annotated, (lx, 0), (lx, height), (255, 255, 255), 1, cv2.LINE_AA)

        # Draw bounding boxes & labels
        for box in boxes:
            x1, y1, x2, y2 = box["bbox"]
            label = box["label"]
            color = CLASS_COLORS.get(label, (200, 200, 200))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            text = f"{label} L{box['lane']}"
            if box["confidence"] is not None:
                text += f" {box['confidence']:.2f}"
            cv2.putText(
                annotated,
                text,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        # Overlay summary banner
        overlay_text = (
            f"Mode: {self.backend.upper()} | Detected: {len(boxes)} vehicles | Lanes: {lane_count}"
        )
        cv2.rectangle(annotated, (0, 0), (width, 28), (15, 23, 42), -1)
        cv2.putText(
            annotated,
            overlay_text,
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

        return boxes, annotated

    def _encode_preview(self, frame: np.ndarray) -> str:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return ""
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def _aggregate(self, boxes: list[dict[str, Any]], lane_count: int) -> tuple[dict[int, dict[str, int]], dict[str, int]]:
        lane_counts = {
            i: {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "total": 0}
            for i in range(1, max(1, lane_count) + 1)
        }
        totals = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "total": 0}
        for box in boxes:
            lbl = box["label"]
            lane = box["lane"]
            if lbl not in totals:
                continue
            lane_counts.setdefault(
                lane, {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "total": 0}
            )
            lane_counts[lane][lbl] += 1
            lane_counts[lane]["total"] += 1
            totals[lbl] += 1
            totals["total"] += 1
        return lane_counts, totals

    def detect_image(self, image_path: str, road_code: str = "N", lane_count: int = 2) -> DetectionResult:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Unable to decode image file: {image_path}")

        boxes, annotated = self.detect_frame(frame, lane_count=lane_count)
        lane_counts, totals = self._aggregate(boxes, lane_count)
        warnings = []
        if self.backend != "yolo":
            warnings.append(self.init_message)

        return DetectionResult(
            road_code=road_code,
            lane_counts=lane_counts,
            totals=totals,
            boxes=boxes,
            backend=self.backend,
            source_mode="video",
            source_name=os.path.basename(image_path),
            frames_processed=1,
            preview_base64=self._encode_preview(annotated),
            camera_available=False,
            warnings=warnings,
        )

    def detect_video(
        self,
        video_path: str,
        road_code: str = "N",
        lane_count: int = 2,
        sample_every_n_frames: int = 10,
        max_sampled_frames: int = 6,
    ) -> DetectionResult:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")

        frame_idx = 0
        sampled = 0
        all_totals: list[dict[str, int]] = []
        last_boxes: list[dict[str, Any]] = []
        last_annotated: np.ndarray | None = None
        last_lane_counts: dict[int, dict[str, int]] = {}

        try:
            while sampled < max_sampled_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % max(1, sample_every_n_frames) == 0:
                    boxes, annotated = self.detect_frame(frame, lane_count=lane_count)
                    lane_counts, totals = self._aggregate(boxes, lane_count)
                    all_totals.append(totals)
                    last_boxes = boxes
                    last_annotated = annotated
                    last_lane_counts = lane_counts
                    sampled += 1
                frame_idx += 1
        finally:
            cap.release()

        if sampled == 0:
            raise ValueError(f"No readable frames found in video: {video_path}")

        # Report representative peak/average counts across sampled frames
        avg_totals = {
            k: int(round(sum(t[k] for t in all_totals) / len(all_totals)))
            for k in ("car", "motorcycle", "bus", "truck")
        }
        avg_totals["total"] = sum(avg_totals.values())

        warnings = []
        if self.backend != "yolo":
            warnings.append(self.init_message)

        return DetectionResult(
            road_code=road_code,
            lane_counts=last_lane_counts,
            totals=avg_totals,
            boxes=last_boxes,
            backend=self.backend,
            source_mode="video",
            source_name=os.path.basename(video_path),
            frames_processed=sampled,
            preview_base64=self._encode_preview(last_annotated) if last_annotated is not None else None,
            camera_available=False,
            warnings=warnings,
        )

    def generate_demo_detection(
        self, road_code: str = "N", lane_count: int = 2, seed: int | None = None
    ) -> DetectionResult:
        """
        Generate a clearly labelled simulated traffic frame with moving vehicle
        rectangles and run the detector pipeline over it for demo previews.
        """
        rng = random.Random(seed)
        width, height = 640, 360
        frame = np.full((height, width, 3), (52, 56, 62), dtype=np.uint8)

        # Draw road shoulders
        cv2.rectangle(frame, (0, 0), (24, height), (42, 48, 42), -1)
        cv2.rectangle(frame, (width - 24, 0), (width, height), (42, 48, 42), -1)

        # Choose synthetic vehicle counts per lane
        vehicle_specs = [
            ("car", (48, 72), (185, 95, 40)),
            ("car", (46, 68), (220, 210, 200)),
            ("motorcycle", (22, 40), (70, 200, 120)),
            ("bus", (66, 120), (40, 180, 240)),
            ("truck", (60, 100), (80, 80, 210)),
        ]
        target_vehicles = rng.randint(5, 11)
        placed = []
        lane_w = (width - 48) / max(1, lane_count)

        for _ in range(target_vehicles):
            for _attempt in range(15):
                lbl, (vw, vh), color = rng.choice(vehicle_specs)
                lane_idx = rng.randint(0, max(0, lane_count - 1))
                lx_start = int(28 + lane_idx * lane_w)
                lx_end = int(24 + (lane_idx + 1) * lane_w - vw - 4)
                if lx_end <= lx_start:
                    continue
                vx = rng.randint(lx_start, lx_end)
                vy = rng.randint(42, height - vh - 14)
                # Ensure no overlap
                overlap = any(
                    not (vx + vw + 8 < px or vx > px + pw + 8 or vy + vh + 8 < py or vy > py + ph + 8)
                    for px, py, pw, ph in placed
                )
                if not overlap:
                    placed.append((vx, vy, vw, vh))
                    cv2.rectangle(frame, (vx, vy), (vx + vw, vy + vh), color, -1)
                    # Windshield accent
                    cv2.rectangle(
                        frame,
                        (vx + 6, vy + 10),
                        (vx + vw - 6, min(vy + vh - 6, vy + 24)),
                        (30, 35, 40),
                        -1,
                    )
                    break

        boxes, annotated = self.detect_frame(frame, lane_count=lane_count)
        lane_counts, totals = self._aggregate(boxes, lane_count)

        return DetectionResult(
            road_code=road_code,
            lane_counts=lane_counts,
            totals=totals,
            boxes=boxes,
            backend="demo_synthetic_opencv",
            source_mode="demo",
            source_name=f"Simulated {road_code} Camera Frame (Demo)",
            frames_processed=1,
            preview_base64=self._encode_preview(annotated),
            camera_available=False,
            warnings=[
                "Demo mode active: preview uses a synthetic traffic scene, not a live public camera."
            ],
        )


def generate_sample_traffic_video(output_path: str, num_frames: int = 45, fps: int = 15) -> str:
    """Create a lightweight synthetic MP4 video with moving vehicles for testing."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    width, height = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    vehicles = [
        {"x": 95, "y": 30, "w": 46, "h": 72, "speed": 4, "color": (210, 120, 45)},
        {"x": 185, "y": 140, "w": 46, "h": 68, "speed": 5, "color": (220, 220, 210)},
        {"x": 265, "y": 60, "w": 22, "h": 40, "speed": 6, "color": (70, 200, 120)},
        {"x": 380, "y": 20, "w": 66, "h": 115, "speed": 3, "color": (40, 185, 240)},
        {"x": 495, "y": 180, "w": 58, "h": 95, "speed": 4, "color": (85, 85, 220)},
    ]

    for f in range(num_frames):
        frame = np.full((height, width, 3), (52, 56, 62), dtype=np.uint8)
        cv2.rectangle(frame, (0, 0), (24, height), (42, 48, 42), -1)
        cv2.rectangle(frame, (width - 24, 0), (width, height), (42, 48, 42), -1)

        for v in vehicles:
            vy = int((v["y"] + f * v["speed"]) % (height + 40)) - 20
            x, w, h = v["x"], v["w"], v["h"]
            cv2.rectangle(frame, (x, vy), (x + w, vy + h), v["color"], -1)
            cv2.rectangle(frame, (x + 5, vy + 8), (x + w - 5, vy + 22), (30, 35, 40), -1)

        writer.write(frame)

    writer.release()
    return output_path
