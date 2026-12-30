// Live Monitor & Signals interactive controller

let simulator = null;
let lastPredictionSeries = null;
let selectedFile = null;

function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
}

function updateSvgSignals(state) {
    const map = state.signalStates || {};
    const lampColors = {
        redOn: "#ef4444",
        redOff: "#2b171b",
        yelOn: "#f59e0b",
        yelOff: "#2b2313",
        grnOn: "#22c55e",
        grnOff: "#13291b",
    };

    ["N", "S", "E", "W"].forEach(code => {
        const pod = document.getElementById(`svg-pod-${code}`);
        if (!pod) return;
        const phase = map[code] || "RED";
        const r = pod.querySelector(".lamp-r");
        const y = pod.querySelector(".lamp-y");
        const g = pod.querySelector(".lamp-g");
        if (r) r.setAttribute("fill", phase === "RED" || phase === "ALL_RED" ? lampColors.redOn : lampColors.redOff);
        if (y) y.setAttribute("fill", phase === "YELLOW" ? lampColors.yelOn : lampColors.yelOff);
        if (g) g.setAttribute("fill", phase === "GREEN" ? lampColors.grnOn : lampColors.grnOff);
        pod.querySelector("rect")?.setAttribute(
            "stroke",
            phase === "GREEN" ? "#22c55e" : phase === "YELLOW" ? "#f59e0b" : "#334155"
        );
    });

    setText("svg-center-group", `${state.activeGroup} • ${state.phase}`);
    setText("svg-center-time", `${state.remaining}s`);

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
            <div class="road-top">
                <div>
                    <div class="road-name">${escapeHtml(r.name)} Approach</div>
                    <div class="card-sub">${escapeHtml(r.direction_group)} • ${r.lane_count} lanes</div>
                </div>
                <span class="badge ${densityBadgeClass(r.density_level)}">${escapeHtml(r.density_level)}</span>
            </div>
            <div class="road-num">${r.total_count} <span style="font-size:11.5px;color:var(--text-muted);font-weight:500;">vehicles</span></div>
            <div class="card-sub" style="margin-top:2px;">Queue: ${r.queue_estimate} • Wait: ${r.avg_wait_seconds}s</div>
            <div class="road-stats">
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
                l.level === "ERROR" ? "badge-error" : l.level === "WARNING" ? "badge-warn" : "badge-info";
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
    setText("signal-rationale", plan.rationale || "");
    setText("sig-active-road", `${plan.active_road?.name || "-"} (${plan.active_direction_group})`);
    setText("sig-next-road", plan.next_road?.name || "-");
    setText("sig-green-dur", `${plan.green_duration}s`);
    setText("sig-clearance", `Y ${plan.yellow_duration}s / AR ${plan.all_red_duration}s`);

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
        </tr>`
        )
        .join("");
}

function renderDetectionOutput(det, sourceLabel) {
    const previewBox = document.getElementById("detection-preview");
    if (previewBox && det.preview_base64) {
        previewBox.innerHTML = `<img src="${det.preview_base64}" alt="Annotated detection preview" />`;
    }
    const t = det.totals || {};
    setText("det-backend-tag", det.backend || "done");
    setText("det-avg", `${t.total ?? 0}`);
    setText("det-range", `${det.min_total ?? t.total ?? 0} / ${det.peak_total ?? t.total ?? 0}`);
    setText(
        "det-frames",
        det.total_video_frames > 1 ? `${det.frames_processed} of ${det.total_video_frames}` : `${det.frames_processed}`
    );
    setText("det-classes", `C:${t.car ?? 0} M:${t.motorcycle ?? 0} B:${t.bus ?? 0} T:${t.truck ?? 0}`);

    const lanesEl = document.getElementById("det-lanes");
    if (lanesEl && det.lane_counts) {
        lanesEl.innerHTML = Object.keys(det.lane_counts)
            .sort()
            .map(lane => {
                const lc = det.lane_counts[lane];
                return `<span class="lane-pill"><strong>Lane ${escapeHtml(lane)}:</strong> ${lc.total} veh</span>`;
            })
            .join("");
    }

    const statusEl = document.getElementById("detection-status");
    if (statusEl) {
        const warnText = Array.isArray(det.warnings) && det.warnings.length ? " • " + det.warnings[0] : "";
        statusEl.textContent = `${sourceLabel} • Backend: ${det.backend}${warnText}`;
        statusEl.className = "det-notice" + (det.motion_assist_used ? " warn" : "");
    }
}

function setBusy(btnId, busy, labelText) {
    const btn = document.getElementById(btnId);
    if (!btn) return;
    btn.disabled = busy;
    if (busy) {
        btn.dataset.origText = btn.textContent;
        btn.innerHTML = `<span class="spinner"></span> ${escapeHtml(labelText)}`;
    } else if (btn.dataset.origText) {
        btn.textContent = btn.dataset.origText;
    }
}

async function refreshDashboard() {
    try {
        const [dashRes, sigRes, predRes, logsRes, healthRes] = await Promise.all([
            fetch("/api/dashboard"),
            fetch("/api/signals"),
            fetch("/api/predictions"),
            fetch("/api/logs?limit=12"),
            fetch("/api/health"),
        ]);

        if (!dashRes.ok) throw new Error("Failed to load dashboard API");
        const dash = await dashRes.json();
        const sig = await sigRes.json();
        const pred = await predRes.json();
        const logs = await logsRes.json();
        const health = healthRes.ok ? await healthRes.json() : {};

        const k = dash.kpis || {};
        setText("kpi-total-vehicles", k.total_vehicles_detected ?? 0);
        setText("kpi-roads", k.monitored_roads ?? 4);
        setText("kpi-density", k.current_traffic_density ?? "Low");
        setText("kpi-wait", `${k.average_wait_seconds ?? 0}s`);
        setText("kpi-active-signal", `${k.active_signal_road || "-"} (${k.active_direction_group || "NS"})`);
        setText("data-notice", `${dash.data_notice || "Simulation Mode"} • Conflict-free NS/EW safety rules active`);

        if (health.detector) {
            setText("detector-badge", `Detector: ${health.detector.backend}`);
        }

        renderRoads(dash.roads || []);
        renderLogs(logs.logs || []);
        renderPlanSummary(sig.current_plan);
        if (simulator && sig.current_plan) simulator.configure(sig.current_plan);

        renderPredictionsTable(pred.predictions || []);
        lastPredictionSeries = pred.chart_series || {};
        const selectedRoad = document.getElementById("pred-road-select")?.value || "N";
        if (lastPredictionSeries[selectedRoad]) {
            renderPredictionChart("chart-prediction", lastPredictionSeries[selectedRoad]);
        }
    } catch (err) {
        console.error(err);
        const alertBar = document.getElementById("top-alert");
        if (alertBar) alertBar.classList.add("error");
        setText("data-notice", `Error loading data: ${err.message}`);
        showToast("Error loading dashboard data.", true);
    }
}

async function runDetection(mode) {
    const roadCode = document.getElementById("detect-road-select")?.value || "N";
    const conf = parseFloat(document.getElementById("conf-slider")?.value || "0.18");
    const motionAssist = Boolean(document.getElementById("motion-assist-check")?.checked);
    const btnId = mode === "sample_video" ? "btn-detect-sample" : "btn-detect-demo";

    setBusy(btnId, true, "Analyzing...");
    const statusEl = document.getElementById("detection-status");
    if (statusEl) {
        statusEl.className = "det-notice";
        statusEl.textContent = `Running ${mode} detection for road ${roadCode}...`;
    }

    try {
        const res = await fetch("/api/detect", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                road_code: roadCode,
                mode,
                confidence: conf,
                motion_assist: motionAssist,
            }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Detection failed.");

        renderDetectionOutput(data.detection, `Analyzed ${mode} (${roadCode})`);
        showToast(`Detected ${data.detection.totals.total} vehicles (peak ${data.detection.peak_total}).`);
        await refreshDashboard();
    } catch (err) {
        if (statusEl) {
            statusEl.className = "det-notice error";
            statusEl.textContent = `Error: ${err.message}`;
        }
        showToast(err.message, true);
    } finally {
        setBusy(btnId, false);
    }
}

async function uploadMedia() {
    const input = document.getElementById("upload-file-input");
    const file = selectedFile || (input && input.files && input.files[0]);
    if (!file) {
        showToast("Please select or drop an MP4/image file first.", true);
        return;
    }

    const roadCode = document.getElementById("detect-road-select")?.value || "N";
    const conf = document.getElementById("conf-slider")?.value || "0.18";
    const motionAssist = Boolean(document.getElementById("motion-assist-check")?.checked);

    const formData = new FormData();
    formData.append("file", file);
    formData.append("road_code", roadCode);
    formData.append("confidence", conf);
    formData.append("motion_assist", motionAssist ? "true" : "false");

    setBusy("btn-upload", true, "Analyzing Video...");
    const statusEl = document.getElementById("detection-status");
    if (statusEl) {
        statusEl.className = "det-notice";
        statusEl.textContent = `Uploading & analyzing '${file.name}' (conf=${conf}, motion-assist=${motionAssist ? "ON" : "OFF"})...`;
    }

    try {
        const res = await fetch("/api/upload-video", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Upload failed.");

        renderDetectionOutput(data.detection, `Uploaded '${data.filename}'`);
        showToast(
            `Detected ${data.detection.totals.total} avg / ${data.detection.peak_total} peak vehicles.`
        );
        await refreshDashboard();
    } catch (err) {
        if (statusEl) {
            statusEl.className = "det-notice error";
            statusEl.textContent = `Upload error: ${err.message}`;
        }
        showToast(err.message, true);
    } finally {
        setBusy("btn-upload", false);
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
                ? `Emergency priority set for ${emergencyRoadCode} (simulation).`
                : `Signal updated: ${data.plan.active_direction_group} green ${data.plan.green_duration}s.`
        );
        const logsRes = await fetch("/api/logs?limit=12");
        if (logsRes.ok) {
            const logs = await logsRes.json();
            renderLogs(logs.logs || []);
        }
    } catch (err) {
        showToast(err.message, true);
    }
}

function wireDropzone() {
    const dropzone = document.getElementById("dropzone");
    const input = document.getElementById("upload-file-input");
    const label = document.getElementById("dropzone-label");
    if (!dropzone || !input || !label) return;

    const showSelected = (file) => {
        selectedFile = file;
        const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
        label.innerHTML = `Selected: <strong>${escapeHtml(file.name)}</strong> (${sizeMb} MB)`;
    };

    dropzone.addEventListener("click", () => input.click());
    input.addEventListener("change", () => {
        if (input.files && input.files[0]) showSelected(input.files[0]);
    });

    ["dragenter", "dragover"].forEach(evt =>
        dropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropzone.classList.add("dragover");
        })
    );
    ["dragleave", "drop"].forEach(evt =>
        dropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropzone.classList.remove("dragover");
        })
    );
    dropzone.addEventListener("drop", (e) => {
        const files = e.dataTransfer?.files;
        if (files && files[0]) showSelected(files[0]);
    });
}

document.addEventListener("DOMContentLoaded", () => {
    simulator = new SignalSimulator(updateSvgSignals);
    wireDropzone();

    const confSlider = document.getElementById("conf-slider");
    if (confSlider) {
        confSlider.addEventListener("input", () => setText("conf-value", parseFloat(confSlider.value).toFixed(2)));
    }

    document.getElementById("btn-refresh")?.addEventListener("click", refreshDashboard);
    document.getElementById("btn-sim-toggle")?.addEventListener("click", () => simulator.toggle());
    document.getElementById("btn-recommend")?.addEventListener("click", () => recommendSignal(null));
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

    // Wait briefly for deferred Chart.js before first render
    if (document.readyState === "complete") {
        refreshDashboard();
    } else {
        window.addEventListener("load", refreshDashboard, { once: true });
    }
});
