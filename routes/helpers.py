from database.models import Road, VehicleCount
from database.db_init import classify_density


def get_latest_roads_snapshot() -> list[dict]:
    """Return latest vehicle count & density snapshot for each active road."""
    roads = Road.query.order_by(Road.id).all()
    snapshot = []
    for road in roads:
        latest = (
            VehicleCount.query.filter_by(road_id=road.id, lane_number=0)
            .order_by(VehicleCount.timestamp.desc(), VehicleCount.id.desc())
            .first()
        )
        if latest:
            snapshot.append(
                {
                    "road_id": road.id,
                    "name": road.name,
                    "code": road.code,
                    "direction_group": road.direction_group,
                    "lane_count": road.lane_count,
                    "priority_weight": road.priority_weight,
                    "camera_source": road.camera_source,
                    "car_count": latest.car_count,
                    "motorcycle_count": latest.motorcycle_count,
                    "bus_count": latest.bus_count,
                    "truck_count": latest.truck_count,
                    "total_count": latest.total_count,
                    "queue_estimate": latest.queue_estimate,
                    "avg_wait_seconds": latest.avg_wait_seconds,
                    "density_level": latest.density_level,
                    "source_mode": latest.source_mode,
                    "source_name": latest.source_name,
                    "detection_backend": latest.detection_backend,
                    "timestamp": latest.timestamp.isoformat() if latest.timestamp else None,
                }
            )
        else:
            snapshot.append(
                {
                    "road_id": road.id,
                    "name": road.name,
                    "code": road.code,
                    "direction_group": road.direction_group,
                    "lane_count": road.lane_count,
                    "priority_weight": road.priority_weight,
                    "camera_source": road.camera_source,
                    "car_count": 0,
                    "motorcycle_count": 0,
                    "bus_count": 0,
                    "truck_count": 0,
                    "total_count": 0,
                    "queue_estimate": 0.0,
                    "avg_wait_seconds": 0.0,
                    "density_level": classify_density(0),
                    "source_mode": "demo",
                    "source_name": "No observations yet",
                    "detection_backend": "none",
                    "timestamp": None,
                }
            )
    return snapshot
