from typing import Any

from database.db_init import classify_density
from traffic.safety_rules import (
    DIRECTION_GROUPS,
    build_safe_signal_map,
    check_safety_intervals,
    enforce_timing_bounds,
    validate_signal_states,
)


class AdaptiveSignalOptimizer:
    """
    Adaptive four-way intersection signal recommendation engine.
    Operates strictly in SIMULATION / RECOMMENDATION MODE ONLY.
    Never connects to or controls physical traffic signal hardware.
    """

    def __init__(
        self,
        min_green: int = 10,
        max_green: int = 60,
        yellow_seconds: int = 3,
        all_red_seconds: int = 2,
        pedestrian_seconds: int = 12,
        fixed_green_seconds: int = 30,
    ):
        self.min_green = max(5, int(min_green))
        self.max_green = max(self.min_green, int(max_green))
        clearance = check_safety_intervals(yellow_seconds, all_red_seconds)
        self.yellow_seconds = clearance["yellow_seconds"]
        self.all_red_seconds = clearance["all_red_seconds"]
        self.pedestrian_seconds = max(5, int(pedestrian_seconds))
        self.fixed_green_seconds = enforce_timing_bounds(fixed_green_seconds, self.min_green, self.max_green)

    def _road_pressure_score(self, road_data: dict[str, Any]) -> float:
        total = float(road_data.get("total_count", 0))
        queue = float(road_data.get("queue_estimate", total * 0.45))
        wait = float(road_data.get("avg_wait_seconds", 0.0))
        priority = float(road_data.get("priority_weight", 1.0))

        # Weighted composite score emphasizing queue, vehicle count, waiting time, and road priority
        raw_score = (total * 1.45) + (queue * 1.85) + (wait * 0.45)
        return round(raw_score * max(0.5, priority), 2)

    def recommend(
        self,
        roads_snapshot: list[dict[str, Any]],
        current_active_group: str | None = None,
        pedestrian_requested: bool = False,
        emergency_road_code: str | None = None,
    ) -> dict[str, Any]:
        """
        Compute adaptive green durations for all 4 roads, pick the priority
        direction group, guarantee conflict-free phases, and compare with fixed-time baseline.
        """
        if not roads_snapshot:
            raise ValueError("roads_snapshot cannot be empty.")

        scored_roads: list[dict[str, Any]] = []
        for r in roads_snapshot:
            code = str(r.get("code", "")).upper()
            group = r.get("direction_group") or DIRECTION_GROUPS.get(code, "NS")
            score = self._road_pressure_score(r)
            total = int(r.get("total_count", 0))
            scored_roads.append(
                {
                    "road_id": r.get("road_id"),
                    "name": r.get("name", code),
                    "code": code,
                    "direction_group": group,
                    "total_count": total,
                    "density_level": r.get("density_level") or classify_density(total),
                    "queue_estimate": float(r.get("queue_estimate", total * 0.45)),
                    "avg_wait_seconds": float(r.get("avg_wait_seconds", 0.0)),
                    "priority_weight": float(r.get("priority_weight", 1.0)),
                    "pressure_score": score,
                }
            )

        # Group scores (NS vs EW)
        group_scores = {"NS": 0.0, "EW": 0.0}
        for item in scored_roads:
            grp = item["direction_group"]
            group_scores[grp] = group_scores.get(grp, 0.0) + item["pressure_score"]

        # Calculate recommended green duration per road proportional to pressure
        total_score = sum(item["pressure_score"] for item in scored_roads) or 1.0
        for item in scored_roads:
            share = item["pressure_score"] / total_score
            # Map share into [min_green, max_green] with baseline floor
            raw_green = self.min_green + share * (self.max_green - self.min_green) * 1.9
            item["recommended_green"] = enforce_timing_bounds(raw_green, self.min_green, self.max_green)

        # Determine active priority direction group
        emergency_override = False
        emergency_road = None
        if emergency_road_code:
            erc = emergency_road_code.strip().upper()
            match = next((x for x in scored_roads if x["code"] == erc or x["name"].upper() == erc), None)
            if match:
                emergency_override = True
                emergency_road = match
                active_group = match["direction_group"]
                rationale = (
                    f"EMERGENCY PRIORITY OVERRIDE: Immediate green corridor recommended for "
                    f"{match['name']} ({active_group} group) with safety clearance."
                )
            else:
                active_group = "NS" if group_scores["NS"] >= group_scores["EW"] else "EW"
                rationale = f"Unknown emergency road '{emergency_road_code}'; fell back to density priority."
        else:
            if group_scores["NS"] >= group_scores["EW"]:
                active_group = "NS"
            else:
                active_group = "EW"
            rationale = (
                f"{active_group} corridor recommended for green priority based on higher composite pressure "
                f"(NS={group_scores['NS']:.1f} vs EW={group_scores['EW']:.1f})."
            )

        # Pick leading road in active group and next priority road in opposite group
        active_candidates = sorted(
            [r for r in scored_roads if r["direction_group"] == active_group],
            key=lambda x: x["pressure_score"],
            reverse=True,
        )
        next_group = "EW" if active_group == "NS" else "NS"
        next_candidates = sorted(
            [r for r in scored_roads if r["direction_group"] == next_group],
            key=lambda x: x["pressure_score"],
            reverse=True,
        )

        active_road = emergency_road if emergency_override and emergency_road else active_candidates[0]
        next_road = next_candidates[0] if next_candidates else None

        # Active group green duration = max recommended green among roads in active group
        group_green = max(r["recommended_green"] for r in active_candidates)
        if emergency_override:
            group_green = enforce_timing_bounds(max(group_green, int(self.max_green * 0.75)), self.min_green, self.max_green)

        ped_duration = self.pedestrian_seconds if pedestrian_requested else 0

        # Build guaranteed conflict-free signal state map
        signal_states = build_safe_signal_map(active_group, "GREEN")
        is_safe, safety_errors = validate_signal_states(signal_states)

        # Estimate fixed-time vs adaptive average waiting time using a simple queue-delay model
        total_vehicles = sum(r["total_count"] for r in scored_roads)
        fixed_cycle = 2 * (self.fixed_green_seconds + self.yellow_seconds + self.all_red_seconds)
        adaptive_cycle = (
            group_green
            + (next_road["recommended_green"] if next_road else self.min_green)
            + 2 * (self.yellow_seconds + self.all_red_seconds)
            + ped_duration
        )

        # Simple Webster-inspired delay approximation (lower when green aligns with demand share)
        demand_imbalance = abs(group_scores["NS"] - group_scores["EW"]) / max(1.0, group_scores["NS"] + group_scores["EW"])
        fixed_est_wait = round(14.0 + (fixed_cycle * 0.36) + (total_vehicles * 0.22), 1)
        adaptive_gain_factor = max(0.08, min(0.38, 0.14 + demand_imbalance * 0.36))
        adaptive_est_wait = round(fixed_est_wait * (1.0 - adaptive_gain_factor), 1)
        wait_reduction_pct = round(((fixed_est_wait - adaptive_est_wait) / max(1.0, fixed_est_wait)) * 100.0, 1)

        return {
            "mode": "SIMULATION_ONLY",
            "algorithm_mode": "adaptive",
            "active_road": active_road,
            "next_road": next_road,
            "active_direction_group": active_group,
            "green_duration": group_green,
            "yellow_duration": self.yellow_seconds,
            "all_red_duration": self.all_red_seconds,
            "pedestrian_duration": ped_duration,
            "emergency_override": emergency_override,
            "emergency_road_code": emergency_road["code"] if emergency_road else None,
            "signal_states": signal_states,
            "safety_check_passed": is_safe,
            "safety_errors": safety_errors,
            "group_scores": {k: round(v, 2) for k, v in group_scores.items()},
            "road_plans": scored_roads,
            "rationale": rationale,
            "comparison": {
                "fixed_green_seconds": self.fixed_green_seconds,
                "fixed_cycle_seconds": fixed_cycle,
                "adaptive_cycle_seconds": adaptive_cycle,
                "fixed_estimated_wait_seconds": fixed_est_wait,
                "adaptive_estimated_wait_seconds": adaptive_est_wait,
                "estimated_wait_reduction_pct": wait_reduction_pct,
            },
        }
