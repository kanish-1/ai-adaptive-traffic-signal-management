// Dashboard interactive controller

let simulator = null;
let lastPredictionSeries = null;

function updateSignalVisuals(state) {
    const map = state.signalStates || {};
    ["N", "S", "E", "W"].forEach(code => {
        const phase = map[code] || "RED";
        const pod = document.getElementById(`signal-${code}`);
        if (!pod) return;
        const r = pod.querySelector(".lamp.red");
        const y = pod.querySelector(".lamp.yellow");
        const g = pod.querySelector(".lamp.green");
        if (r) r.classList.toggle("on", phase === "RED" || phase === "ALL_RED");
        if (y) y.classList.toggle("on", phase === "YELLOW");
        if (g) g.classList.toggle("on", phase === "GREEN");
        const timerEl = pod.querySelector(".signal-timer");
        if (timerEl) {
            timerEl.textContent =
                phase === "GREEN" || phase === "YELLOW"
                    ? `${phase} ${state.remaining}s`
                    : `${state.groupDurations[code === "N" || code === "S" ? "NS" : "EW"] || 30}s next`;
        }
    });

    const centerTimer = document.getElementById("center-countdown");
    const centerPhase = document.getElementById("center-phase");
    if (centerTimer) centerTimer.textContent = `${state.remaining}s`;
    if (centerPhase) centerPhase.textContent = `${state.activeGroup} • ${state.phase}`;

    const toggleBtn = document.getElementById("btn-sim-toggle");
    if (toggleBtn) toggleBtn.textContent = state.running ? "Pause Simulation" : "Start Simulation";
}

function renderRoads(roads) {
    const container = document.getElementById("roads-grid");
    if (!container) return;
    container.innerHTML = roads
        .map(
            r => `
        <div class="road-card">
            <div class="road-card-top">
                <div>
                    <strong>${escapeHtml(r.name)} Approach</strong>
                    <div class="card-subtitle">${escapeHtml(r.direction_group)} group • ${r.lane_count} lanes</div>
                </div>
                <span class="badge ${densityBadgeClass(r.density_level)}">${escapeHtml(r.density_level)}</span>
            </div>
            <div class="road-count">${r.total_count} <span style="font-size:12px;color:#94a3b8;font-weight:500;">vehicles</span></div>
            <div class="card-subtitle">Queue est: ${r.queue_estimate} • Avg wait: ${r.avg_wait_seconds}s</div>
            <div class="road-breakdown">
                <div><strong>${r.car_count}</strong>Cars</div>
                <div><strong>${r.motorcycle_count}</strong>Motos</div>
                <div><strong>${r.bus_count}</strong>Buses</div>
                <div><strong>${r.truck_count}</strong>Trucks</div>
            </div>
        </div>`
        )
        .join("");
}

function renderLogs(logs) {
    const tbody = document.getElementById("logs-body");
    if (!tbody) return;
    tbody.innerHTML = logs
        .map(l => {
            const cls =
                l.level === "ERROR"
                    ? "badge-error"
                    : l.level === "WARNING"
                    ? "badge-warn"
                    : "badge-info";
            return `
            <tr>
                <td style="white-space:nowrap;">${escapeHtml(l.timestamp ? l.timestamp.replace("T", " ").slice(11, 19) : "-")}</td>
                <td><span class="badge ${cls}">${escapeHtml(l.level)}</span></td>
                <td>${escapeHtml(l.category)}</td>
                <td>${escapeHtml(l.message)}</td>
            </tr>`;
        })
        .join("");
}

function renderPlanSummary(plan) {
    if (!plan) return;
    const rationaleEl = document.getElementById("signal-rationale");
    if (rationaleEl) rationaleEl.textContent = plan.rationale || "";

    const activeEl = document.getElementById("sig-active-road");
    const nextEl = document.getElementById("sig-next-road");
    const greenEl = document.getElementById("sig-green-dur");
    const clearEl = document.getElementById("sig-clearance");
    if (activeEl) activeEl.textContent = `${plan.active_road?.name || "-"} (${plan.active_direction_group})`;
    if (nextEl) nextEl.textContent = plan.next_road?.name || "-";
    if (greenEl) greenEl.textContent = `${plan.green_duration}s`;
    if (clearEl) clearEl.textContent = `Y: ${plan.yellow_duration}s / AR: ${plan.all_red_duration}s`;

    const tableBody = document.getElementById("signal-plan-body");
    if (tableBody && Array.isArray(plan.road_plans)) {
        tableBody.innerHTML = plan.road_plans
            .map(
                r => `
            <tr>
                <td><strong>${escapeHtml(r.name)}</strong></td>
                <td>${escapeHtml(r.direction_group)}</td>
                <td>${r.total_count}</td>
                <td><span class="badge ${densityBadgeClass(r.density_level)}">${escapeHtml(r.density_level)}</span></td>
                <td>${r.pressure_score}</td>
                <td><strong>${r.recommended_green}s</strong></td>
            </tr>`
            )
            .join("");
    }
}

function renderPredictionsTable(predictions) {
    const tbody = document.getElementById("predictions-body");
    if (!tbody) return;
    tbody.innerHTML = predictions
        .map(
            p => `
        <tr>
            <td><strong>${escapeHtml(p.road_name)}</strong></td>
            <td>${p.latest_actual_count}</td>
            <td><strong>${p.predicted_count}</strong></td>
            <td><span class="badge ${densityBadgeClass(p.predicted_density)}">${escapeHtml(p.predicted_density)}</span></td>
            <td>${p.confidence_score !== null ? Math.round(p.confidence_score * 100) + "%" : "N/A"}</td>
            <td><span class="badge badge-info">${escapeHtml(p.model_name)}</span></td>
        </tr>`
        )
        .join("");
}

async function refreshDashboard() {
    try {
        const [dashRes, sigRes, predRes, logsRes] = await Promise.all([
            fetch("/api/dashboard"),
            fetch("/api/signals"),
            fetch("/api/predictions"),
            fetch("/api/logs?limit=12"),
        ]);

        const dash = await dashRes.json();
        const sig = await sigRes.json();
        const pred = await predRes.json();
        const logs = await logsRes.json();

        const k = dash.kpis || {};
        document.getElementById("kpi-total-vehicles").textContent = k.total_vehicles_detected ?? 0;
        document.getElementById("kpi-roads").textContent = k.monitored_roads ?? 4;
        document.getElementById("kpi-density").textContent = k.current_traffic_density ?? "Low";
        document.getElementById("kpi-wait").textContent = `${k.average_wait_seconds ?? 0}s`;
        document.getElementById("kpi-active-signal").textContent = `${k.active_signal_road} (${k.active_direction_group})`;

        const notice = document.getElementById("data-notice");
        if (notice) notice.textContent = dash.data_notice || "Simulation Mode";

        renderRoads(dash.roads || []);
        renderLogs(logs.logs || []);
        renderPlanSummary(sig.current_plan);
        if (simulator) simulator.configure(sig.current_plan);

        renderPredictionsTable(pred.predictions || []);
        lastPredictionSeries = pred.chart_series || {};
        const selectedRoad = document.getElementById("pred-road-select")?.value || "N";
        if (lastPredictionSeries[selectedRoad]) {
            renderPredictionChart("chart-prediction", lastPredictionSeries[selectedRoad]);
        }
    } catch (err) {
        console.error(err);
        showToast("Error loading dashboard data.", true);
    }
}

async function runDetection(mode) {
    const roadCode = document.getElementById("detect-road-select")?.value || "N";
    const statusEl = document.getElementById("detection-status");
    if (statusEl) statusEl.textContent = `Running ${mode} detection for ${roadCode}...`;

    try {
        const res = await fetch("/api/detect", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ road_code: roadCode, mode }),
        });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || "Detection failed.");
        }

        const det = data.detection;
        const previewBox = document.getElementById("detection-preview");
        if (previewBox && det.preview_base64) {
            previewBox.innerHTML = `<img src="${det.preview_base64}" alt="Detection preview" />`;
        }
        if (statusEl) {
            statusEl.textContent = `Backend: ${det.backend} | Total: ${det.totals.total} (Car ${det.totals.car}, Moto ${det.totals.motorcycle}, Bus ${det.totals.bus}, Truck ${det.totals.truck})`;
        }
        showToast(`Detected ${det.totals.total} vehicles on road ${roadCode}.`);
        await refreshDashboard();
    } catch (err) {
        if (statusEl) statusEl.textContent = `Error: ${err.message}`;
        showToast(err.message, true);
    }
}

async function uploadMedia() {
    const input = document.getElementById("upload-file-input");
    const roadCode = document.getElementById("detect-road-select")?.value || "N";
    if (!input || !input.files.length) {
        showToast("Please select a video or image file first.", true);
        return;
    }

    const formData = new FormData();
    formData.append("file", input.files[0]);
    formData.append("road_code", roadCode);

    const statusEl = document.getElementById("detection-status");
    if (statusEl) statusEl.textContent = `Uploading and analyzing ${input.files[0].name}...`;

    try {
        const res = await fetch("/api/upload-video", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Upload failed.");

        const det = data.detection;
        const previewBox = document.getElementById("detection-preview");
        if (previewBox && det.preview_base64) {
            previewBox.innerHTML = `<img src="${det.preview_base64}" alt="Uploaded detection preview" />`;
        }
        if (statusEl) {
            statusEl.textContent = `Uploaded '${data.filename}' • Detected ${det.totals.total} vehicles (${det.backend})`;
        }
        showToast(`Analyzed '${data.filename}' successfully.`);
        await refreshDashboard();
    } catch (err) {
        if (statusEl) statusEl.textContent = `Error: ${err.message}`;
        showToast(err.message, true);
    }
}

async function recommendSignal(emergencyRoadCode = null) {
    const pedCheck = document.getElementById("pedestrian-check");
    try {
        const res = await fetch("/api/signals/recommend", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                pedestrian_requested: Boolean(pedCheck && pedCheck.checked),
                emergency_road_code: emergencyRoadCode,
            }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Recommendation failed.");

        renderPlanSummary(data.plan);
        if (simulator) simulator.configure(data.plan);
        showToast(
            emergencyRoadCode
                ? `Emergency priority activated for road ${emergencyRoadCode} (simulation).`
                : `Adaptive recommendation updated: ${data.plan.active_direction_group} green ${data.plan.green_duration}s.`
        );
        const logsRes = await fetch("/api/logs?limit=12");
        const logs = await logsRes.json();
        renderLogs(logs.logs || []);
    } catch (err) {
        showToast(err.message, true);
    }
}

document.addEventListener("DOMContentLoaded", () => {
    simulator = new SignalSimulator(updateSignalVisuals);
    refreshDashboard();

    document.getElementById("btn-sim-toggle")?.addEventListener("click", () => {
        simulator.toggle();
    });
    document.getElementById("btn-recommend")?.addEventListener("click", () => {
        recommendSignal(null);
    });
    document.getElementById("btn-emergency")?.addEventListener("click", () => {
        const rc = document.getElementById("emergency-road-select")?.value || "N";
        recommendSignal(rc);
    });
    document.getElementById("btn-detect-demo")?.addEventListener("click", () => runDetection("demo"));
    document.getElementById("btn-detect-sample")?.addEventListener("click", () => runDetection("sample_video"));
    document.getElementById("btn-upload")?.addEventListener("click", uploadMedia);
    document.getElementById("pred-road-select")?.addEventListener("change", (e) => {
        if (lastPredictionSeries && lastPredictionSeries[e.target.value]) {
            renderPredictionChart("chart-prediction", lastPredictionSeries[e.target.value]);
        }
    });
});
