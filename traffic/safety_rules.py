from typing import Any

# Conflicting approach pairs at a standard 4-way intersection:
# North-South (NS) traffic conflicts with East-West (EW) traffic.
DIRECTION_GROUPS = {
    "N": "NS",
    "S": "NS",
    "E": "EW",
    "W": "EW",
}


def enforce_timing_bounds(duration: int, min_green: int = 10, max_green: int = 60) -> int:
    """Clamp green duration safely within configured min and max limits."""
    safe_min = max(5, int(min_green))
    safe_max = max(safe_min, int(max_green))
    return max(safe_min, min(safe_max, int(round(duration))))


def validate_signal_states(states: dict[str, str]) -> tuple[bool, list[str]]:
    """
    Safety invariant checker:
    1. Conflicting direction groups (NS vs EW) must NEVER be GREEN/YELLOW simultaneously.
    2. Only valid signal states (RED, YELLOW, GREEN, ALL_RED) are permitted.
    """
    errors: list[str] = []
    valid_phases = {"RED", "YELLOW", "GREEN", "ALL_RED"}

    for code, phase in states.items():
        if phase not in valid_phases:
            errors.append(f"Invalid phase '{phase}' for road '{code}'.")

    ns_active = any(states.get(c) in {"GREEN", "YELLOW"} for c in ("N", "S"))
    ew_active = any(states.get(c) in {"GREEN", "YELLOW"} for c in ("E", "W"))

    if ns_active and ew_active:
        errors.append(
            "SAFETY VIOLATION: Conflicting directions (NS and EW) cannot be GREEN or YELLOW simultaneously."
        )

    return len(errors) == 0, errors


def build_safe_signal_map(active_group: str, active_phase: str = "GREEN") -> dict[str, str]:
    """Return a guaranteed conflict-free 4-way signal state map."""
    if active_phase == "ALL_RED":
        return {"N": "RED", "S": "RED", "E": "RED", "W": "RED"}

    if active_group == "NS":
        signal_map = {"N": active_phase, "S": active_phase, "E": "RED", "W": "RED"}
    elif active_group == "EW":
        signal_map = {"N": "RED", "S": "RED", "E": active_phase, "W": active_phase}
    else:
        signal_map = {"N": "RED", "S": "RED", "E": "RED", "W": "RED"}

    is_safe, errs = validate_signal_states(signal_map)
    if not is_safe:
        raise ValueError("; ".join(errs))
    return signal_map


def check_safety_intervals(yellow_seconds: int, all_red_seconds: int) -> dict[str, Any]:
    """Ensure mandatory clearance intervals are positive and safe."""
    yellow = max(2, min(10, int(yellow_seconds)))
    all_red = max(1, min(6, int(all_red_seconds)))
    return {"yellow_seconds": yellow, "all_red_seconds": all_red}
