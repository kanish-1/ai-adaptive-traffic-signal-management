from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def utcnow():
    return datetime.now(timezone.utc)


class Road(db.Model):
    __tablename__ = "roads"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(32), unique=True, nullable=False)  # North, South, East, West
    code = db.Column(db.String(4), unique=True, nullable=False)  # N, S, E, W
    direction_group = db.Column(db.String(4), nullable=False)  # NS or EW
    lane_count = db.Column(db.Integer, nullable=False, default=2)
    priority_weight = db.Column(db.Float, nullable=False, default=1.0)
    camera_source = db.Column(db.String(256), nullable=True)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)

    vehicle_counts = db.relationship("VehicleCount", backref="road", lazy="dynamic")
    predictions = db.relationship("TrafficPrediction", backref="road", lazy="dynamic")
    signal_history = db.relationship("SignalHistory", backref="road", lazy="dynamic")

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "code": self.code,
            "direction_group": self.direction_group,
            "lane_count": self.lane_count,
            "priority_weight": self.priority_weight,
            "camera_source": self.camera_source,
            "is_active": self.is_active,
        }


class VehicleCount(db.Model):
    __tablename__ = "vehicle_counts"

    id = db.Column(db.Integer, primary_key=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    timestamp = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    lane_number = db.Column(db.Integer, nullable=False, default=0)  # 0 = road total, 1..N = lane
    car_count = db.Column(db.Integer, nullable=False, default=0)
    motorcycle_count = db.Column(db.Integer, nullable=False, default=0)
    bus_count = db.Column(db.Integer, nullable=False, default=0)
    truck_count = db.Column(db.Integer, nullable=False, default=0)
    total_count = db.Column(db.Integer, nullable=False, default=0)
    queue_estimate = db.Column(db.Float, nullable=False, default=0.0)
    avg_wait_seconds = db.Column(db.Float, nullable=False, default=0.0)
    density_level = db.Column(db.String(16), nullable=False, default="Low")  # Low, Medium, High
    source_mode = db.Column(db.String(32), nullable=False, default="demo")  # demo, video, camera
    source_name = db.Column(db.String(128), nullable=True)
    detection_backend = db.Column(db.String(64), nullable=False, default="demo_simulator")

    def to_dict(self):
        return {
            "id": self.id,
            "road_id": self.road_id,
            "road_name": self.road.name if self.road else None,
            "road_code": self.road.code if self.road else None,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "lane_number": self.lane_number,
            "car_count": self.car_count,
            "motorcycle_count": self.motorcycle_count,
            "bus_count": self.bus_count,
            "truck_count": self.truck_count,
            "total_count": self.total_count,
            "queue_estimate": round(self.queue_estimate, 2),
            "avg_wait_seconds": round(self.avg_wait_seconds, 1),
            "density_level": self.density_level,
            "source_mode": self.source_mode,
            "source_name": self.source_name,
            "detection_backend": self.detection_backend,
        }


class TrafficPrediction(db.Model):
    __tablename__ = "traffic_predictions"

    id = db.Column(db.Integer, primary_key=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    target_timestamp = db.Column(db.DateTime(timezone=True), nullable=False)
    horizon_minutes = db.Column(db.Integer, nullable=False, default=15)
    predicted_count = db.Column(db.Float, nullable=False, default=0.0)
    predicted_density = db.Column(db.String(16), nullable=False, default="Low")
    model_name = db.Column(db.String(64), nullable=False, default="linear_ewma_baseline")
    confidence_score = db.Column(db.Float, nullable=True)  # Only set when statistically supported
    confidence_method = db.Column(db.String(64), nullable=True)
    actual_count = db.Column(db.Integer, nullable=True)
    is_demo_data = db.Column(db.Boolean, nullable=False, default=False)

    def to_dict(self):
        return {
            "id": self.id,
            "road_id": self.road_id,
            "road_name": self.road.name if self.road else None,
            "road_code": self.road.code if self.road else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "target_timestamp": self.target_timestamp.isoformat() if self.target_timestamp else None,
            "horizon_minutes": self.horizon_minutes,
            "predicted_count": round(self.predicted_count, 1),
            "predicted_density": self.predicted_density,
            "model_name": self.model_name,
            "confidence_score": round(self.confidence_score, 2)
            if self.confidence_score is not None
            else None,
            "confidence_method": self.confidence_method,
            "actual_count": self.actual_count,
            "is_demo_data": self.is_demo_data,
        }


class SignalRecommendation(db.Model):
    __tablename__ = "signal_recommendations"

    id = db.Column(db.Integer, primary_key=True)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    active_road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False)
    next_road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=True)
    active_direction_group = db.Column(db.String(4), nullable=False)  # NS or EW
    green_duration = db.Column(db.Integer, nullable=False)
    yellow_duration = db.Column(db.Integer, nullable=False)
    all_red_duration = db.Column(db.Integer, nullable=False)
    pedestrian_duration = db.Column(db.Integer, nullable=False, default=0)
    emergency_override = db.Column(db.Boolean, nullable=False, default=False)
    emergency_road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=True)
    rationale = db.Column(db.Text, nullable=True)
    plan_json = db.Column(db.Text, nullable=True)
    algorithm_mode = db.Column(db.String(32), nullable=False, default="adaptive")
    estimated_wait_reduction_pct = db.Column(db.Float, nullable=True)

    active_road = db.relationship("Road", foreign_keys=[active_road_id])
    next_road = db.relationship("Road", foreign_keys=[next_road_id])
    emergency_road = db.relationship("Road", foreign_keys=[emergency_road_id])

    def to_dict(self):
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "active_road_id": self.active_road_id,
            "active_road_name": self.active_road.name if self.active_road else None,
            "next_road_id": self.next_road_id,
            "next_road_name": self.next_road.name if self.next_road else None,
            "active_direction_group": self.active_direction_group,
            "green_duration": self.green_duration,
            "yellow_duration": self.yellow_duration,
            "all_red_duration": self.all_red_duration,
            "pedestrian_duration": self.pedestrian_duration,
            "emergency_override": self.emergency_override,
            "emergency_road_name": self.emergency_road.name if self.emergency_road else None,
            "rationale": self.rationale,
            "plan_json": self.plan_json,
            "algorithm_mode": self.algorithm_mode,
            "estimated_wait_reduction_pct": round(self.estimated_wait_reduction_pct, 1)
            if self.estimated_wait_reduction_pct is not None
            else None,
        }


class SignalHistory(db.Model):
    __tablename__ = "signal_history"

    id = db.Column(db.Integer, primary_key=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    start_time = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    end_time = db.Column(db.DateTime(timezone=True), nullable=True)
    phase = db.Column(db.String(16), nullable=False, default="GREEN")  # GREEN, YELLOW, RED, ALL_RED
    duration_seconds = db.Column(db.Integer, nullable=False, default=30)
    vehicle_count_at_start = db.Column(db.Integer, nullable=False, default=0)
    avg_wait_seconds = db.Column(db.Float, nullable=False, default=0.0)
    mode = db.Column(db.String(16), nullable=False, default="adaptive")  # adaptive or fixed
    is_emergency = db.Column(db.Boolean, nullable=False, default=False)
    notes = db.Column(db.String(256), nullable=True)

    def to_dict(self):
        return {
            "id": self.id,
            "road_id": self.road_id,
            "road_name": self.road.name if self.road else None,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "phase": self.phase,
            "duration_seconds": self.duration_seconds,
            "vehicle_count_at_start": self.vehicle_count_at_start,
            "avg_wait_seconds": round(self.avg_wait_seconds, 1),
            "mode": self.mode,
            "is_emergency": self.is_emergency,
            "notes": self.notes,
        }


class SystemLog(db.Model):
    __tablename__ = "system_logs"

    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    level = db.Column(db.String(16), nullable=False, default="INFO")  # INFO, WARNING, ERROR
    category = db.Column(db.String(32), nullable=False, default="SYSTEM")
    message = db.Column(db.Text, nullable=False)
    details_json = db.Column(db.Text, nullable=True)

    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "level": self.level,
            "category": self.category,
            "message": self.message,
            "details_json": self.details_json,
        }


class Setting(db.Model):
    __tablename__ = "settings"

    id = db.Column(db.Integer, primary_key=True)
    key = db.Column(db.String(64), unique=True, nullable=False, index=True)
    value = db.Column(db.String(256), nullable=False)
    value_type = db.Column(db.String(16), nullable=False, default="str")
    description = db.Column(db.String(256), nullable=True)
    updated_at = db.Column(db.DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    def parsed_value(self):
        if self.value_type == "int":
            return int(self.value)
        if self.value_type == "float":
            return float(self.value)
        if self.value_type == "bool":
            return self.value.strip().lower() in {"1", "true", "yes", "on"}
        return self.value

    def to_dict(self):
        return {
            "key": self.key,
            "value": self.parsed_value(),
            "raw_value": self.value,
            "value_type": self.value_type,
            "description": self.description,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
