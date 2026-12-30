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
    "car": (248, 189, 56),         # Sky blue (BGR)
    "motorcycle": (153, 211, 52),  # Emerald (BGR)
    "bus": (36, 191, 251),         # Amber (BGR)
    "truck": (113, 113, 248),      # Coral red (BGR)
}


def _box_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


@dataclass
class DetectionResult:
    road_code: str
    lane_counts: dict[int, dict[str, int]] = field(default_factory=dict)
    totals: dict[str, int] = field(
        default_factory=lambda: {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "total": 0}
    )
    boxes: list[dict[str, Any]] = field(default_factory=list)
    backend: str = "opencv_mog2"
    source_mode: str = "demo"
    source_name: str = ""
    frames_processed: int = 0
    total_video_frames: int = 0
    video_fps: float = 0.0
    peak_total: int = 0
    min_total: int = 0
    confidence_used: float | None = None
    motion_assist_used: bool = False
    preview_base64: str | None = None
    camera_available: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "road_code": self.road_code,
            "lane_counts": {str(k): v for k, v in self.lane_counts.items()},
            "totals": self.totals,
            "boxes_count": len(self.boxes),
            "boxes": self.boxes[:150],
            "backend": self.backend,
            "source_mode": self.source_mode,
            "source_name": self.source_name,
            "frames_processed": self.frames_processed,
            "total_video_frames": self.total_video_frames,
            "video_fps": round(self.video_fps, 1),
            "peak_total": self.peak_total,
            "min_total": self.min_total,
            "confidence_used": self.confidence_used,
            "motion_assist_used": self.motion_assist_used,
            "preview_base64": self.preview_base64,
            "camera_available": self.camera_available,
            "warnings": self.warnings,
        }


class VehicleDetector:
    """
    Hybrid vehicle detector built for BOTH street-level CCTV and top-down drone MP4 videos:
    1. Pretrained YOLOv8 (via `ultralytics`) with auto-download, lower confidence, and high imgsz.
    2. OpenCV MOG2 background subtraction motion detector for MP4 videos (catches moving
       overhead/drone vehicles that standard COCO-pretrained YOLO misses).
    3. Single-frame OpenCV contour fallback for still images when YOLO is unavailable.
    4. Clearly labelled synthetic demo scene generator when no camera/video is provided.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.18,
        iou: float = 0.45,
        imgsz: int = 1280,
        motion_assist: bool = True,
    ):
        self.model_path = model_path
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.motion_assist = bool(motion_assist)
        self._yolo_model = None
        self.backend = "opencv_mog2"
        self.yolo_available = False
        self.init_message = ""
        self._try_load_yolo()

    def _try_load_yolo(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore

            # Let ultralytics load local file OR auto-download official weights by name
            self._yolo_model = YOLO(self.model_path)
            self.yolo_available = True
            self.backend = "yolo"
            self.init_message = (
                f"Loaded YOLO model '{self.model_path}' (conf={self.confidence}, imgsz={self.imgsz})."
            )
        except ImportError:
            self.init_message = (
                "ultralytics is not installed. Using OpenCV MOG2 motion detector for MP4 videos "
                "and contour fallback for still images. Run `pip install ultralytics` to enable YOLOv8."
            )
        except Exception as exc:
            self.init_message = (
                f"Could not load YOLO model '{self.model_path}' ({exc}). "
                "Using OpenCV MOG2 motion fallback detector."
            )

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "yolo_available": self.yolo_available,
            "model_path": self.model_path,
            "confidence_threshold": self.confidence,
            "iou_threshold": self.iou,
            "imgsz": self.imgsz,
            "motion_assist_enabled": self.motion_assist,
            "message": self.init_message,
        }

    def check_camera(self, camera_index: int | str = 0) -> bool:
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
        aspect = max(w, h) / max(1.0, float(min(w, h)))
        if area_ratio >= 0.032 and aspect >= 1.55:
            return "bus"
        if area_ratio >= 0.018:
            return "truck"
        if area_ratio <= 0.0022:
            return "motorcycle"
        return "car"

    def _assign_lane(self, cx: float, frame_width: int, lane_count: int) -> int:
        lane_width = max(1.0, frame_width / max(1, lane_count))
        lane_idx = int(cx // lane_width) + 1
        return max(1, min(lane_count, lane_idx))

    def _detect_yolo(
        self, frame: np.ndarray, lane_count: int, conf_override: float | None = None
    ) -> list[dict[str, Any]]:
        if self._yolo_model is None:
            return []
        height, width = frame.shape[:2]
        conf = self.confidence if conf_override is None else max(0.05, min(0.95, float(conf_override)))
        results = self._yolo_model.predict(
            source=frame,
            conf=conf,
            iou=self.iou,
            imgsz=self.imgsz,
            classes=list(COCO_VEHICLE_CLASSES.keys()),
            verbose=False,
        )
        boxes: list[dict[str, Any]] = []
        for res in results:
            if res.boxes is None:
                continue
            for b in res.boxes:
                cls_id = int(b.cls[0].item())
                if cls_id not in COCO_VEHICLE_CLASSES:
                    continue
                label = COCO_VEHICLE_CLASSES[cls_id]
                score = float(b.conf[0].item())
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width - 1, x2), min(height - 1, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                cx = (x1 + x2) / 2.0
                boxes.append(
                    {
                        "label": label,
                        "confidence": round(score, 3),
                        "bbox": [x1, y1, x2, y2],
                        "lane": self._assign_lane(cx, width, lane_count),
                        "source": "yolo",
                    }
                )
        return boxes

    def _extract_motion_boxes(
        self, fg_mask: np.ndarray, width: int, height: int, lane_count: int
    ) -> list[dict[str, Any]]:
        """Extract clean moving-vehicle bounding boxes from an OpenCV MOG2 foreground mask."""
        frame_area = width * height
        # Strip MOG2 shadow pixels (value 127) keeping only strong foreground (255)
        _, binary = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close, iterations=2)
        cleaned = cv2.dilate(cleaned, k_open, iterations=1)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[dict[str, Any]] = []
        min_area = max(180.0, frame_area * 0.0007)
        max_area = frame_area * 0.14

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 12 or h < 12:
                continue
            aspect = max(w, h) / max(1.0, float(min(w, h)))
            if aspect > 4.2:
                continue
            cx = x + w / 2.0
            boxes.append(
                {
                    "label": self._classify_box_heuristic(w, h, frame_area),
                    "confidence": None,
                    "bbox": [int(x), int(y), int(x + w), int(y + h)],
                    "lane": self._assign_lane(cx, width, lane_count),
                    "source": "motion",
                }
            )
        return boxes

    def _detect_static_contours(self, frame: np.ndarray, lane_count: int) -> list[dict[str, Any]]:
        """Single-frame contour fallback for still images when YOLO is unavailable."""
        height, width = frame.shape[:2]
        frame_area = height * width
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        bg_median = float(np.median(blurred))
        diff = cv2.absdiff(blurred, np.full_like(blurred, int(bg_median)))
        _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes: list[dict[str, Any]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < frame_area * 0.0020 or area > frame_area * 0.25:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if h < 12 or w < 10:
                continue
            if (w / max(1.0, float(h))) > 4.5 or (h / max(1.0, float(w))) > 4.5:
                continue
            cx = x + w / 2.0
            if cx < width * 0.04 or cx > width * 0.96:
                continue
            boxes.append(
                {
                    "label": self._classify_box_heuristic(w, h, frame_area),
                    "confidence": None,
                    "bbox": [int(x), int(y), int(x + w), int(y + h)],
                    "lane": self._assign_lane(cx, width, lane_count),
                    "source": "opencv_contour",
                }
            )
        return boxes

    def _annotate_frame(
        self,
        frame: np.ndarray,
        boxes: list[dict[str, Any]],
        lane_count: int,
        mode_label: str,
    ) -> np.ndarray:
        annotated = frame.copy()
        height, width = frame.shape[:2]

        # Subtle vertical lane divider lines
        for lane_i in range(1, max(1, lane_count)):
            lx = int((width / lane_count) * lane_i)
            cv2.line(annotated, (lx, 32), (lx, height), (226, 232, 240), 1, cv2.LINE_AA)

        # Draw bounding boxes & crisp label pills
        for box in boxes:
            x1, y1, x2, y2 = box["bbox"]
            label = box["label"]
            color = CLASS_COLORS.get(label, (200, 200, 200))
            thickness = 2 if box.get("source") == "yolo" else 2
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            tag = f"{label} L{box['lane']}"
            if box.get("confidence") is not None:
                tag += f" {box['confidence']:.2f}"
            elif box.get("source") == "motion":
                tag += " [M]"

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ty = max(th + 4, y1)
            cv2.rectangle(annotated, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), color, -1)
            cv2.putText(
                annotated,
                tag,
                (x1 + 3, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (15, 23, 42),
                1,
                cv2.LINE_AA,
            )

        # Top overlay bar
        cv2.rectangle(annotated, (0, 0), (width, 30), (10, 15, 28), -1)
        overlay_text = f"{mode_label.upper()}  |  VEHICLES: {len(boxes)}  |  LANES: {lane_count}"
        cv2.putText(
            annotated,
            overlay_text,
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )
        return annotated

    def detect_frame(
        self, frame: np.ndarray, lane_count: int = 2, conf_override: float | None = None
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Detect vehicles in a single BGR frame and return (boxes, annotated_frame)."""
        if self._yolo_model is not None:
            boxes = self._detect_yolo(frame, lane_count=lane_count, conf_override=conf_override)
            mode_label = "yolo"
        else:
            boxes = self._detect_static_contours(frame, lane_count=lane_count)
            mode_label = "opencv_contour"

        annotated = self._annotate_frame(frame, boxes, lane_count=lane_count, mode_label=mode_label)
        return boxes, annotated

    def _encode_preview(self, frame: np.ndarray, max_width: int = 960) -> str:
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            frame = cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 84])
        if not ok:
            return ""
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def _aggregate(
        self, boxes: list[dict[str, Any]], lane_count: int
    ) -> tuple[dict[int, dict[str, int]], dict[str, int]]:
        lane_counts = {
            i: {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "total": 0}
            for i in range(1, max(1, lane_count) + 1)
        }
        totals = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "total": 0}
        for box in boxes:
            lbl = box["label"]
            lane = int(box["lane"])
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

    def _merge_boxes(
        self, yolo_boxes: list[dict[str, Any]], motion_boxes: list[dict[str, Any]], iou_thresh: float = 0.25
    ) -> list[dict[str, Any]]:
        """Keep all YOLO detections and add non-overlapping MOG2 motion detections."""
        merged = list(yolo_boxes)
        for m in motion_boxes:
            if not any(_box_iou(m["bbox"], y["bbox"]) >= iou_thresh for y in merged):
                merged.append(m)
        return merged

    def detect_image(
        self,
        image_path: str,
        road_code: str = "N",
        lane_count: int = 2,
        conf_override: float | None = None,
    ) -> DetectionResult:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Unable to decode image file: {image_path}")

        boxes, annotated = self.detect_frame(frame, lane_count=lane_count, conf_override=conf_override)
        lane_counts, totals = self._aggregate(boxes, lane_count)
        conf_used = self.confidence if conf_override is None else float(conf_override)
        warnings = []
        if self.backend != "yolo":
            warnings.append(self.init_message)

        return DetectionResult(
            road_code=road_code,
            lane_counts=lane_counts,
            totals=totals,
            boxes=boxes,
            backend=self.backend if self._yolo_model is not None else "opencv_contour",
            source_mode="image",
            source_name=os.path.basename(image_path),
            frames_processed=1,
            total_video_frames=1,
            peak_total=totals["total"],
            min_total=totals["total"],
            confidence_used=conf_used if self._yolo_model is not None else None,
            motion_assist_used=False,
            preview_base64=self._encode_preview(annotated),
            camera_available=False,
            warnings=warnings,
        )

    def detect_video(
        self,
        video_path: str,
        road_code: str = "N",
        lane_count: int = 2,
        sample_every_n_frames: int | None = None,
        max_sampled_frames: int = 8,
        conf_override: float | None = None,
        motion_assist: bool | None = None,
    ) -> DetectionResult:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(
                f"Unable to open video file '{os.path.basename(video_path)}'. "
                "Try converting it to standard H.264 MP4 format."
            )

        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        use_motion_assist = self.motion_assist if motion_assist is None else bool(motion_assist)
        conf_used = self.confidence if conf_override is None else max(0.05, min(0.95, float(conf_override)))

        # Decide which frames to sample evenly across the entire video
        if total_video_frames > 0 and sample_every_n_frames is None:
            # Skip first ~5% if long enough so MOG2 warms up and fades are skipped
            start_f = min(10, total_video_frames // 10)
            usable = max(1, total_video_frames - start_f)
            count = min(max_sampled_frames, usable)
            sample_indices = {
                int(start_f + i * (usable - 1) / max(1, count - 1)) for i in range(count)
            }
        else:
            step = max(1, int(sample_every_n_frames or 8))
            sample_indices = None

        # OpenCV MOG2 background subtractor for reliable moving-vehicle detection
        mog2 = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32, detectShadows=True)

        frame_idx = 0
        sampled = 0
        all_totals: list[dict[str, int]] = []
        best_frame_data: dict[str, Any] | None = None
        used_motion_any = False
        used_yolo_any = False

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                # Always feed MOG2 to keep its background model sharp
                fg_mask = mog2.apply(frame)
                h, w = frame.shape[:2]

                should_sample = False
                if sample_indices is not None:
                    should_sample = frame_idx in sample_indices
                else:
                    should_sample = (frame_idx % step == 0) and (sampled < max_sampled_frames)

                if should_sample:
                    yolo_boxes = (
                        self._detect_yolo(frame, lane_count=lane_count, conf_override=conf_used)
                        if self._yolo_model is not None
                        else []
                    )
                    if yolo_boxes:
                        used_yolo_any = True

                    # Use MOG2 motion boxes when YOLO is absent OR when motion-assist helps
                    # catch small/overhead moving vehicles missed by COCO-pretrained YOLO
                    motion_boxes: list[dict[str, Any]] = []
                    need_motion = (self._yolo_model is None) or (
                        use_motion_assist and frame_idx >= 3 and len(yolo_boxes) < 4
                    )
                    if need_motion:
                        motion_boxes = self._extract_motion_boxes(fg_mask, w, h, lane_count)
                        if motion_boxes:
                            used_motion_any = True

                    if yolo_boxes and motion_boxes:
                        boxes = self._merge_boxes(yolo_boxes, motion_boxes)
                    elif yolo_boxes:
                        boxes = yolo_boxes
                    else:
                        boxes = motion_boxes

                    lane_counts, totals = self._aggregate(boxes, lane_count)
                    all_totals.append(totals)

                    # Keep the richest frame (highest detected vehicle count) for preview
                    if best_frame_data is None or totals["total"] >= best_frame_data["total"]:
                        best_frame_data = {
                            "frame": frame.copy(),
                            "boxes": boxes,
                            "lane_counts": lane_counts,
                            "total": totals["total"],
                        }
                    sampled += 1

                frame_idx += 1
                if sample_indices is None and sampled >= max_sampled_frames:
                    break
        finally:
            cap.release()

        if sampled == 0 or best_frame_data is None:
            raise ValueError(
                f"No readable frames found in '{os.path.basename(video_path)}'. "
                "Ensure the file is a valid H.264 MP4/AVI/MOV video."
            )

        # Pick representative backend label honestly
        if used_yolo_any and used_motion_any:
            backend_label = "yolo+motion_assist"
        elif self._yolo_model is not None and not used_motion_any:
            backend_label = "yolo"
        elif used_motion_any:
            backend_label = "opencv_mog2"
        else:
            backend_label = self.backend

        # Use rounded average across sampled frames, but if a single peak frame clearly saw
        # more cars (e.g., mid-video queue), report average cleanly alongside peak & min
        frame_counts = [t["total"] for t in all_totals]
        avg_totals = {
            k: int(round(sum(t[k] for t in all_totals) / len(all_totals)))
            for k in ("car", "motorcycle", "bus", "truck")
        }
        avg_totals["total"] = sum(avg_totals.values())

        annotated = self._annotate_frame(
            best_frame_data["frame"],
            best_frame_data["boxes"],
            lane_count=lane_count,
            mode_label=backend_label,
        )

        warnings = []
        if self._yolo_model is None:
            warnings.append(self.init_message)
        elif used_motion_any:
            warnings.append(
                "Hybrid motion-assist (OpenCV MOG2) added moving vehicles missed by COCO YOLO "
                "(common on overhead/drone intersection footage). Boxes marked [M] are motion-detected."
            )
        elif avg_totals["total"] <= 1:
            warnings.append(
                "Very few vehicles detected. Try lowering the confidence slider (e.g. 0.10–0.15) "
                "or enabling Motion-Assist for overhead/drone videos."
            )

        return DetectionResult(
            road_code=road_code,
            lane_counts=best_frame_data["lane_counts"],
            totals=avg_totals,
            boxes=best_frame_data["boxes"],
            backend=backend_label,
            source_mode="video",
            source_name=os.path.basename(video_path),
            frames_processed=sampled,
            total_video_frames=total_video_frames or frame_idx,
            video_fps=video_fps,
            peak_total=max(frame_counts),
            min_total=min(frame_counts),
            confidence_used=conf_used if self._yolo_model is not None else None,
            motion_assist_used=used_motion_any,
            preview_base64=self._encode_preview(annotated),
            camera_available=False,
            warnings=warnings,
        )

    def generate_demo_detection(
        self, road_code: str = "N", lane_count: int = 2, seed: int | None = None
    ) -> DetectionResult:
        """Generate a clearly labelled simulated traffic scene for demo previews."""
        rng = random.Random(seed)
        width, height = 640, 360
        frame = np.full((height, width, 3), (52, 56, 62), dtype=np.uint8)

        cv2.rectangle(frame, (0, 0), (24, height), (42, 48, 42), -1)
        cv2.rectangle(frame, (width - 24, 0), (width, height), (42, 48, 42), -1)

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
                _lbl, (vw, vh), color = rng.choice(vehicle_specs)
                lane_idx = rng.randint(0, max(0, lane_count - 1))
                lx_start = int(28 + lane_idx * lane_w)
                lx_end = int(24 + (lane_idx + 1) * lane_w - vw - 4)
                if lx_end <= lx_start:
                    continue
                vx = rng.randint(lx_start, lx_end)
                vy = rng.randint(42, height - vh - 14)
                overlap = any(
                    not (vx + vw + 8 < px or vx > px + pw + 8 or vy + vh + 8 < py or vy > py + ph + 8)
                    for px, py, pw, ph in placed
                )
                if not overlap:
                    placed.append((vx, vy, vw, vh))
                    cv2.rectangle(frame, (vx, vy), (vx + vw, vy + vh), color, -1)
                    cv2.rectangle(
                        frame,
                        (vx + 6, vy + 10),
                        (vx + vw - 6, min(vy + vh - 6, vy + 24)),
                        (30, 35, 40),
                        -1,
                    )
                    break

        # Demo scene always uses static contour detection so synthetic rectangles are cleanly boxed
        boxes = self._detect_static_contours(frame, lane_count=lane_count)
        annotated = self._annotate_frame(frame, boxes, lane_count=lane_count, mode_label="demo_synthetic")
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
            total_video_frames=1,
            peak_total=totals["total"],
            min_total=totals["total"],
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
