# AI-Powered Adaptive Traffic Signal Management

An end-to-end academic prototype of an intelligent smart-city traffic signal management platform built with **Python (Flask)**, **SQLite/SQLAlchemy**, **OpenCV** (+ optional **YOLO** pretrained object detection), **scikit-learn**, and a responsive dark **HTML5/CSS3/JS + Chart.js** dashboard.

> **Important Safety Notice:** This system operates strictly in **SIMULATION / RECOMMENDATION MODE ONLY**. It never connects to or controls real public traffic signal hardware. Demo traffic counts and synthetic camera frames are clearly labelled and never presented as live public camera feeds.

---

## Key Features

1. **Vehicle Detection & Counting (`ai/vehicle_detection.py`)**
   - Hybrid detector supporting pretrained **YOLOv8** (`ultralytics`) when installed and weights (`yolov8n.pt`) are available.
   - Clean, functional **OpenCV contour fallback** when YOLO is unavailable.
   - Classifies vehicles into **car, motorcycle, bus, and truck**, counts them **per lane**, and renders bounding boxes + lane dividers on an annotated preview.
   - Includes a generated synthetic sample video (`sample_data/sample_traffic.mp4`) and demo mode so the full pipeline works out of the box without a webcam.
   - Handles unavailable cameras, invalid file extensions, and missing videos gracefully.

2. **Traffic Density Prediction (`ai/density_prediction.py`)**
   - Baseline forecasting model combining **EWMA (Exponentially Weighted Moving Average)** and **Linear Regression (`scikit-learn`)**.
   - Predicts upcoming vehicle count and classifies density as **Low**, **Medium**, or **High**.
   - Computes a residual-fit confidence score **only** when at least 6 historical data points are available (`confidence_score: null` otherwise).
   - Clearly distinguishes predicted values from actual observations.

3. **Adaptive Traffic Signal Optimizer (`traffic/signal_optimizer.py`, `traffic/safety_rules.py`)**
   - Scores North, South, East, and West approaches using vehicle count, queue estimate, waiting time, and configurable road priority weight.
   - Enforces minimum/maximum green bounds, mandatory **yellow transition**, and **all-red safety clearance** intervals.
   - **Conflict prevention invariant:** Guarantees NS and EW directions can never be GREEN or YELLOW simultaneously.
   - Supports **pedestrian crossing time** and **emergency vehicle priority override**.
   - Compares adaptive waiting times against a **fixed-time baseline**.

4. **Database Schema (`database/models.py`, `database/db_init.py`)**
   - SQLite + SQLAlchemy ORM with 7 tables: `roads`, `vehicle_counts`, `traffic_predictions`, `signal_recommendations`, `signal_history`, `system_logs`, and `settings`.
   - Automatic schema creation and realistic demo data seeding on first run.

5. **Responsive Dark Dashboard (`templates/`, `static/`)**
   - **Overview** (`/`): Project status, KPI summary, module health, detector backend status.
   - **Live Dashboard** (`/dashboard`): Per-road monitoring, detection preview & video upload, interactive 4-way intersection with RED/YELLOW/GREEN countdown simulation, AI prediction chart, emergency override, pedestrian toggle, and system logs.
   - **Analytics** (`/analytics`): Density comparison, fixed-time vs adaptive waiting time chart, vehicle type distribution, volume timeline, and historical records table.
   - **Settings** (`/settings`): Configure min/max green, yellow/all-red intervals, pedestrian duration, fixed-time baseline, road priority weights, lane counts, and operating mode.

---

## Project Structure

```text
traffic-management/
├── app.py                     # Flask application factory & entrypoint
├── config.py                  # Configuration & testing settings
├── requirements.txt           # Core dependencies (+ optional ultralytics)
├── README.md
├── database/
│   ├── models.py              # SQLAlchemy ORM models (7 tables)
│   └── db_init.py             # DB initialization & deterministic demo seeder
├── ai/
│   ├── vehicle_detection.py   # Hybrid YOLO / OpenCV fallback + sample video gen
│   └── density_prediction.py  # EWMA + Linear Regression baseline forecaster
├── traffic/
│   ├── safety_rules.py        # Bounds enforcement & conflict prevention
│   └── signal_optimizer.py    # Adaptive signal recommendation algorithm
├── routes/
│   ├── helpers.py             # Shared snapshot builder
│   ├── dashboard.py           # /api/health, /api/dashboard, /api/traffic, /api/logs
│   ├── detection.py           # /api/detector/status, /api/detect, /api/upload-video
│   ├── signals.py             # /api/signals, /api/signals/recommend
│   ├── analytics.py           # /api/predictions, /api/analytics
│   └── settings.py            # /api/settings (GET/POST)
├── static/
│   ├── css/style.css          # Dark smart-city responsive theme
│   └── js/
│       ├── traffic.js         # Signal countdown simulator & UI helpers
│       ├── charts.js          # Chart.js renderers
│       └── dashboard.js       # Dashboard controller wired to REST APIs
├── templates/
│   ├── index.html
│   ├── dashboard.html
│   ├── analytics.html
│   └── settings.html
├── uploads/                   # Uploaded videos & images
├── sample_data/               # Auto-generated sample_traffic.mp4
└── tests/
    ├── test_api.py
    ├── test_detection.py
    └── test_signal_optimizer.py
```

---

## Quick Start (Local Execution)

1. **Navigate to the project directory:**
   ```bash
   cd traffic-management
   ```

2. **Create and activate a virtual environment (already created if running in this workspace):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Flask server:**
   ```bash
   python3 app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

---

## Optional: Enable Pretrained YOLO Detection

By default, the project runs with the OpenCV fallback detector so it starts fast without downloading large PyTorch weights. To enable pretrained YOLOv8 detection:

```bash
pip install ultralytics
# Place yolov8n.pt in the project root (or set YOLO_MODEL_PATH=/path/to/yolov8n.pt)
```

Restart `python3 app.py`; the detector will automatically detect and load `yolov8n.pt` and report `backend: "yolo"` on `/api/health`.

---

## Running Tests

```bash
python3 -m pytest -v
```

Test coverage includes:
- All REST API endpoints and status codes
- Database initialization, seeding, and CRUD operations
- Invalid road codes, missing video files, and invalid settings bounds
- Sample MP4 generation, per-lane counting, and bounding-box preview generation
- Density prediction baseline logic and confidence availability rules
- Adaptive signal timing bounds, conflict prevention invariants, emergency override, and pedestrian phase

---

## REST API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Service, database, and detector diagnostics |
| `GET` | `/api/dashboard` | Overview KPIs, 4-road snapshot, active signal, logs |
| `GET` | `/api/traffic` | Current road counts & historical timeline (`?road=N&limit=24`) |
| `GET` | `/api/detector/status` | Active detector backend, camera & sample video status |
| `POST` | `/api/detect` | Run detection (`mode`: `demo`, `sample_video`, `video`, `camera`) |
| `POST` | `/api/upload-video` | Multipart upload (`file`, `road_code`) for video/image analysis |
| `GET` | `/api/predictions` | Baseline forecast & chart series (`?horizon=15&refresh=true`) |
| `GET` | `/api/signals` | Current recommended plan, signal states, and history |
| `POST` | `/api/signals/recommend` | Recompute adaptive plan (supports `pedestrian_requested`, `emergency_road_code`, optional `counts`) |
| `GET` | `/api/analytics` | Aggregated density, vehicle mix, fixed vs adaptive comparison |
| `GET` | `/api/settings` | Fetch all configuration settings and road priorities |
| `POST` | `/api/settings` | Update validated timing limits, mode, and road priorities |
| `GET` | `/api/logs` | Filterable system logs (`?level=INFO&category=SIGNAL&limit=50`) |
