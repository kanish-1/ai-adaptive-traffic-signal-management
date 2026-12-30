// Shared helpers and traffic signal simulation controller

function showToast(message, isError = false) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = message;
    el.className = "toast show" + (isError ? " error" : "");
    clearTimeout(window._toastTimer);
    window._toastTimer = setTimeout(() => {
        el.className = "toast";
    }, 3600);
}

function densityBadgeClass(level) {
    const l = (level || "low").toLowerCase();
    if (l === "high") return "badge-high";
    if (l === "medium") return "badge-medium";
    return "badge-low";
}

function escapeHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

class SignalSimulator {
    constructor(onTick) {
        this.onTick = onTick;
        this.timer = null;
        this.running = false;
        this.activeGroup = "NS";
        this.phase = "GREEN"; // GREEN -> YELLOW -> ALL_RED
        this.greenDuration = 30;
        this.yellowDuration = 3;
        this.allRedDuration = 2;
        this.remaining = 30;
        this.nextRoadName = "East";
        this.activeRoadName = "North";
        this.groupDurations = { NS: 30, EW: 30 };
    }

    configure(plan) {
        this.activeGroup = plan.active_direction_group || "NS";
        this.greenDuration = plan.green_duration || 30;
        this.yellowDuration = plan.yellow_duration || 3;
        this.allRedDuration = plan.all_red_duration || 2;
        this.activeRoadName = plan.active_road ? plan.active_road.name : this.activeGroup;
        this.nextRoadName = plan.next_road ? plan.next_road.name : (this.activeGroup === "NS" ? "East" : "North");

        if (Array.isArray(plan.road_plans)) {
            const ns = plan.road_plans.filter(r => r.direction_group === "NS");
            const ew = plan.road_plans.filter(r => r.direction_group === "EW");
            this.groupDurations.NS = ns.length ? Math.max(...ns.map(r => r.recommended_green)) : 30;
            this.groupDurations.EW = ew.length ? Math.max(...ew.map(r => r.recommended_green)) : 30;
        }

        this.phase = "GREEN";
        this.remaining = this.greenDuration;
        this.emit();
    }

    getSignalStates() {
        if (this.phase === "ALL_RED") {
            return { N: "RED", S: "RED", E: "RED", W: "RED" };
        }
        if (this.activeGroup === "NS") {
            return { N: this.phase, S: this.phase, E: "RED", W: "RED" };
        }
        return { N: "RED", S: "RED", E: this.phase, W: this.phase };
    }

    step() {
        this.remaining -= 1;
        if (this.remaining <= 0) {
            if (this.phase === "GREEN") {
                this.phase = "YELLOW";
                this.remaining = this.yellowDuration;
            } else if (this.phase === "YELLOW") {
                this.phase = "ALL_RED";
                this.remaining = this.allRedDuration;
            } else {
                this.activeGroup = this.activeGroup === "NS" ? "EW" : "NS";
                this.phase = "GREEN";
                this.remaining = this.groupDurations[this.activeGroup] || this.greenDuration;
            }
        }
        this.emit();
    }

    emit() {
        if (typeof this.onTick === "function") {
            this.onTick({
                activeGroup: this.activeGroup,
                phase: this.phase,
                remaining: this.remaining,
                signalStates: this.getSignalStates(),
                groupDurations: this.groupDurations,
                activeRoadName: this.activeRoadName,
                nextRoadName: this.nextRoadName,
                running: this.running,
            });
        }
    }

    toggle() {
        if (this.running) {
            this.stop();
        } else {
            this.start();
        }
        return this.running;
    }

    start() {
        if (this.running) return;
        this.running = true;
        this.timer = setInterval(() => this.step(), 1000);
        this.emit();
    }

    stop() {
        this.running = false;
        if (this.timer) {
            clearInterval(this.timer);
            this.timer = null;
        }
        this.emit();
    }
}
