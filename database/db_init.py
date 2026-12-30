import json
import random
from datetime import datetime, timedelta, timezone

from database.models import (
    db,
    Road,
    VehicleCount,
    TrafficPrediction,
    SignalRecommendation,
    SignalHistory,
    SystemLog,
    Setting,
)


DEFAULT_ROADS = [
    {"name": "North", "code": "N", "direction_group": "NS", "lane_count": 2, "priority_weight": 1.15},
    {"name": "South", "code": "S", "direction_group": "NS", "lane_count": 2, "priority_weight": 1.00},
    {"name": "East", "code": "E", "direction_group": "EW", "lane_count": 2, "priority_weight": 1.10},
    {"name": "West", "code": "W", "direction_group": "EW", "lane_count": 2, "priority_weight": 0.95},
]

DEFAULT_SETTINGS = [
    ("min_green_seconds", "10", "int", "Minimum green signal duration in seconds"),
    ("max_green_seconds", "60", "int", "Maximum green signal duration in seconds"),
    ("yellow_seconds", "3", "int", "Yellow transition safety interval in seconds"),
    ("all_red_seconds", "2", "int", "All-red safety clearance interval in seconds"),
    ("pedestrian_seconds", "12", "int", "Pedestrian crossing clearance duration in seconds"),
    ("pedestrian_enabled", "true", "bool", "Include pedestrian crossing phase when requested"),
    ("emergency_priority_enabled", "true", "bool", "Allow emergency vehicle priority override"),
    ("fixed_green_seconds", "30", "int", "Fixed-time baseline green duration for comparison"),
    ("operating_mode", "demo", "str", "Operating mode: demo or video"),
    ("simulation_speed", "1.0", "float", "Simulation countdown speed multiplier"),
    ("prediction_horizon_minutes", "15", "int", "Forecast horizon in minutes"),
    ("yolo_confidence", "0.18", "float", "YOLO detection confidence threshold (0.05 - 0.90)"),
    ("motion_assist_enabled", "true", "bool", "Use OpenCV MOG2 motion detection to assist overhead/drone MP4 videos"),
    ("simulation_only_banner", "true", "bool", "Display simulation/recommendation mode notice"),
]


def classify_density(total_vehicles: float) -> str:
    if total_vehicles < 14:
        return "Low"
    if total_vehicles < 28:
        return "Medium"
    return "High"


def get_settings_dict() -> dict:
    rows = Setting.query.all()
    return {row.key: row.parsed_value() for row in rows}


def log_event(level: str, category: str, message: str, details: dict | None = None) -> SystemLog:
    entry = SystemLog(
        level=level.upper(),
        category=category.upper(),
        message=message,
        details_json=json.dumps(details) if details is not None else None,
    )
    db.session.add(entry)
    return entry


def init_db(app, seed_demo: bool = True) -> None:
    """Create database tables and seed realistic demo data if empty."""
    with app.app_context():
        db.create_all()

        # Seed roads
        if Road.query.count() == 0:
            for item in DEFAULT_ROADS:
                db.session.add(Road(**item))
            db.session.commit()

        # Seed settings
        existing_keys = {s.key for s in Setting.query.all()}
        added_setting = False
        for key, value, value_type, description in DEFAULT_SETTINGS:
            if key not in existing_keys:
                db.session.add(
                    Setting(
                        key=key,
                        value=value,
                        value_type=value_type,
                        description=description,
                    )
                )
                added_setting = True
        if added_setting:
            db.session.commit()

        if seed_demo and VehicleCount.query.count() == 0:
            seed_demo_data()


def seed_demo_data(seed: int = 42) -> None:
    """Insert deterministic realistic historical traffic data clearly tagged as demo."""
    rng = random.Random(seed)
    roads = Road.query.order_by(Road.id).all()
    if not roads:
        return

    now = datetime.now(timezone.utc)
    base_profiles = {
        "N": (20, 12, 2, 3),
        "S": (14, 9, 1, 2),
        "E": (24, 14, 2, 4),
        "W": (11, 7, 1, 1),
    }

    # Generate 24 historical 15-minute intervals (~6 hours)
    for step in range(24, -1, -1):
        ts = now - timedelta(minutes=step * 15)
        wave = 0.72 + 0.45 * abs(((step % 12) - 6) / 6.0)
        for road in roads:
            b_car, b_moto, b_bus, b_truck = base_profiles.get(road.code, (12, 6, 1, 2))
            car = max(1, int(b_car * wave + rng.randint(-4, 5)))
            moto = max(0, int(b_moto * wave + rng.randint(-3, 4)))
            bus = max(0, int(b_bus + rng.choice([0, 0, 1])))
            truck = max(0, int(b_truck * wave + rng.randint(-1, 2)))
            total = car + moto + bus + truck
            queue = round(total * rng.uniform(0.35, 0.58), 2)
            # Adaptive wait is simulated lower than fixed wait
            avg_wait = round(11.0 + total * rng.uniform(0.75, 1.15), 1)
            density = classify_density(total)

            db.session.add(
                VehicleCount(
                    road_id=road.id,
                    timestamp=ts,
                    lane_number=0,
                    car_count=car,
                    motorcycle_count=moto,
                    bus_count=bus,
                    truck_count=truck,
                    total_count=total,
                    queue_estimate=queue,
                    avg_wait_seconds=avg_wait,
                    density_level=density,
                    source_mode="demo",
                    source_name="Simulated Intersection Dataset",
                    detection_backend="demo_simulator",
                )
            )

            # Seed SignalHistory for fixed vs adaptive comparison
            adaptive_green = max(10, min(60, int(10 + total * 1.15)))
            adaptive_wait = round(10.0 + total * rng.uniform(0.68, 0.96), 1)
            fixed_wait = round(adaptive_wait * rng.uniform(1.22, 1.48), 1)

            db.session.add(
                SignalHistory(
                    road_id=road.id,
                    start_time=ts,
                    end_time=ts + timedelta(seconds=adaptive_green),
                    phase="GREEN",
                    duration_seconds=adaptive_green,
                    vehicle_count_at_start=total,
                    avg_wait_seconds=adaptive_wait,
                    mode="adaptive",
                    is_emergency=False,
                    notes="Demo adaptive cycle",
                )
            )
            db.session.add(
                SignalHistory(
                    road_id=road.id,
                    start_time=ts,
                    end_time=ts + timedelta(seconds=30),
                    phase="GREEN",
                    duration_seconds=30,
                    vehicle_count_at_start=total,
                    avg_wait_seconds=fixed_wait,
                    mode="fixed",
                    is_emergency=False,
                    notes="Demo fixed-time baseline cycle",
                )
            )

    db.session.commit()

    # Seed initial predictions
    for road in roads:
        latest = (
            VehicleCount.query.filter_by(road_id=road.id, lane_number=0)
            .order_by(VehicleCount.timestamp.desc())
            .first()
        )
        if latest:
            pred_val = max(2.0, latest.total_count * rng.uniform(0.92, 1.14))
            db.session.add(
                TrafficPrediction(
                    road_id=road.id,
                    target_timestamp=now + timedelta(minutes=15),
                    horizon_minutes=15,
                    predicted_count=round(pred_val, 1),
                    predicted_density=classify_density(pred_val),
                    model_name="linear_ewma_baseline",
                    confidence_score=0.78,
                    confidence_method="historical_residual_fit",
                    is_demo_data=True,
                )
            )

    # Seed initial recommendation
    north = next((r for r in roads if r.code == "N"), roads[0])
    east = next((r for r in roads if r.code == "E"), roads[-1])
    db.session.add(
        SignalRecommendation(
            active_road_id=east.id,
            next_road_id=north.id,
            active_direction_group=east.direction_group,
            green_duration=42,
            yellow_duration=3,
            all_red_duration=2,
            pedestrian_duration=0,
            emergency_override=False,
            rationale="East approach currently exhibits the highest composite vehicle density and queue score (demo baseline).",
            algorithm_mode="adaptive",
            estimated_wait_reduction_pct=24.6,
        )
    )

    log_event(
        "INFO",
        "SYSTEM",
        "Database initialized with simulated demo traffic dataset (SIMULATION MODE).",
        {"roads": len(roads), "mode": "demo"},
    )
    log_event(
        "INFO",
        "DETECTION",
        "Pretrained YOLO weights not configured; demo/OpenCV fallback detector is active.",
    )
    log_event(
        "INFO",
        "SIGNAL",
        f"Initial adaptive recommendation generated: {east.name} green for 42s (simulation only).",
    )
    db.session.commit()
