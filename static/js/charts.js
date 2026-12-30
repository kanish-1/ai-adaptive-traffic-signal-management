// Chart.js renderers with safe Chart availability guards

const chartInstances = {};

function destroyChart(id) {
    if (chartInstances[id]) {
        chartInstances[id].destroy();
        delete chartInstances[id];
    }
}

function chartReady() {
    return typeof window.Chart !== "undefined";
}

const commonChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
        legend: {
            labels: { color: "#cbd5e1", font: { size: 11.5 } },
        },
    },
    scales: {
        x: {
            ticks: { color: "#94a3b8", font: { size: 11 } },
            grid: { color: "rgba(148, 163, 184, 0.08)" },
        },
        y: {
            beginAtZero: true,
            ticks: { color: "#94a3b8", font: { size: 11 } },
            grid: { color: "rgba(148, 163, 184, 0.08)" },
        },
    },
};

function renderPredictionChart(canvasId, seriesObj) {
    if (!chartReady()) return;
    const canvas = document.getElementById(canvasId);
    if (!canvas || !seriesObj) return;
    destroyChart(canvasId);

    chartInstances[canvasId] = new Chart(canvas.getContext("2d"), {
        type: "line",
        data: {
            labels: seriesObj.labels || [],
            datasets: [
                {
                    label: "Observed Vehicles",
                    data: seriesObj.actual || [],
                    borderColor: "#38bdf8",
                    backgroundColor: "rgba(56, 189, 248, 0.14)",
                    tension: 0.3,
                    fill: true,
                    spanGaps: false,
                },
                {
                    label: "Predicted (Baseline Model)",
                    data: seriesObj.predicted || [],
                    borderColor: "#f59e0b",
                    borderDash: [6, 5],
                    pointRadius: 5,
                    tension: 0.25,
                    spanGaps: false,
                },
            ],
        },
        options: commonChartOptions,
    });
}

async function loadAnalyticsPage() {
    try {
        const res = await fetch("/api/analytics");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();

        const comp = data.comparison || {};
        const elAdaptive = document.getElementById("kpi-adaptive-wait");
        const elFixed = document.getElementById("kpi-fixed-wait");
        const elReduction = document.getElementById("kpi-wait-reduction");
        if (elAdaptive) elAdaptive.textContent = `${comp.adaptive_avg_wait_seconds ?? 0}s`;
        if (elFixed) elFixed.textContent = `${comp.fixed_avg_wait_seconds ?? 0}s`;
        if (elReduction) elReduction.textContent = `${comp.wait_reduction_pct ?? 0}%`;

        if (chartReady()) {
            const cRoad = document.getElementById("chart-road-density");
            if (cRoad) {
                destroyChart("chart-road-density");
                chartInstances["chart-road-density"] = new Chart(cRoad.getContext("2d"), {
                    type: "bar",
                    data: {
                        labels: (data.road_summary || []).map(r => r.road_name),
                        datasets: [
                            {
                                label: "Average Vehicles",
                                data: (data.road_summary || []).map(r => r.avg_vehicles),
                                backgroundColor: "rgba(56, 189, 248, 0.78)",
                                borderRadius: 6,
                            },
                            {
                                label: "Peak Vehicles",
                                data: (data.road_summary || []).map(r => r.peak_vehicles),
                                backgroundColor: "rgba(248, 113, 113, 0.72)",
                                borderRadius: 6,
                            },
                        ],
                    },
                    options: commonChartOptions,
                });
            }

            const cComp = document.getElementById("chart-fixed-adaptive");
            if (cComp) {
                destroyChart("chart-fixed-adaptive");
                chartInstances["chart-fixed-adaptive"] = new Chart(cComp.getContext("2d"), {
                    type: "bar",
                    data: {
                        labels: ["Fixed-Time Baseline", "Adaptive AI Algorithm"],
                        datasets: [
                            {
                                label: "Average Waiting Time (s)",
                                data: [comp.fixed_avg_wait_seconds ?? 0, comp.adaptive_avg_wait_seconds ?? 0],
                                backgroundColor: ["rgba(245, 158, 11, 0.78)", "rgba(34, 197, 94, 0.8)"],
                                borderRadius: 8,
                            },
                        ],
                    },
                    options: commonChartOptions,
                });
            }

            const cTypes = document.getElementById("chart-vehicle-types");
            if (cTypes) {
                destroyChart("chart-vehicle-types");
                const vt = data.vehicle_type_totals || {};
                chartInstances["chart-vehicle-types"] = new Chart(cTypes.getContext("2d"), {
                    type: "doughnut",
                    data: {
                        labels: ["Cars", "Motorcycles", "Buses", "Trucks"],
                        datasets: [
                            {
                                data: [vt.car || 0, vt.motorcycle || 0, vt.bus || 0, vt.truck || 0],
                                backgroundColor: ["#38bdf8", "#34d399", "#fbbf24", "#f87171"],
                                borderColor: "#121c30",
                                borderWidth: 2,
                            },
                        ],
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { position: "bottom", labels: { color: "#cbd5e1" } } },
                    },
                });
            }

            const cTimeline = document.getElementById("chart-timeline");
            if (cTimeline && data.timeline) {
                destroyChart("chart-timeline");
                const colors = { N: "#38bdf8", S: "#34d399", E: "#fbbf24", W: "#f87171" };
                const names = { N: "North", S: "South", E: "East", W: "West" };
                chartInstances["chart-timeline"] = new Chart(cTimeline.getContext("2d"), {
                    type: "line",
                    data: {
                        labels: data.timeline.labels || [],
                        datasets: Object.keys(data.timeline.roads || {}).map(code => ({
                            label: names[code] || code,
                            data: data.timeline.roads[code],
                            borderColor: colors[code] || "#cbd5e1",
                            tension: 0.3,
                            fill: false,
                        })),
                    },
                    options: commonChartOptions,
                });
            }
        }

        const tbody = document.getElementById("analytics-history-body");
        if (tbody) {
            tbody.innerHTML = (data.history_records || [])
                .map(
                    r => `
                <tr>
                    <td>${escapeHtml(r.timestamp ? r.timestamp.replace("T", " ").slice(0, 19) : "-")}</td>
                    <td><strong>${escapeHtml(r.road_name || r.road_code)}</strong></td>
                    <td>${r.total_count}</td>
                    <td>${r.car_count} / ${r.motorcycle_count} / ${r.bus_count} / ${r.truck_count}</td>
                    <td><span class="badge ${densityBadgeClass(r.density_level)}">${escapeHtml(r.density_level)}</span></td>
                    <td>${r.avg_wait_seconds}s</td>
                    <td><span class="badge badge-info">${escapeHtml(r.detection_backend || r.source_mode)}</span></td>
                </tr>`
                )
                .join("");
        }
    } catch (err) {
        console.error(err);
        showToast("Failed to load analytics data.", true);
    }
}
