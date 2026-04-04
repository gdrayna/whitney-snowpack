# Whitney Snowpack — Project Context

## What this is

A Sierra Nevada snowpack analysis and forecast tool built for trip planning (specifically Mt. Whitney via the Cottonwood Lakes trailhead). It pulls real-time Snow Water Equivalent (SWE) data from the NRCS snow monitoring network, compares it to historical medians, and projects the melt curve to a target trip date.

## Key design decisions

### Station selection
The user originally specified Cottonwood Meadows SNOTEL station ID 679, CA. That station does not exist — the southern Sierra near Mt. Whitney has no automated SNOTEL (SNTL) stations at all. The closest automated telemetry is **Cottonwood Lakes MSNT** (`CWD:CA:MSNT`, 10,180 ft), which is the default station. MSNT = Manual Snow Telemetry; these transmit daily readings but are distinct from the fully automated SNOTEL network.

### Forecast method
The melt extrapolation uses a **ratio-based forecast**, not linear regression. At the current day-of-water-year, we compute `ratio = current_SWE / historical_median_SWE`. We then project forward by applying that ratio to the historical median curve. This preserves the realistic seasonal melt shape (acceleration in May–June) rather than assuming a constant daily melt rate. This is the same approach NRCS uses operationally.

### Data source
NRCS Report Generator API — no API key required, public:
```
https://wcc.sc.egov.usda.gov/reportGenerator/view_csv/customSingleStationReport/daily/
  {triplet}/{start},{end}/WTEQ::value,SNWD::value
```
Responses include comment lines starting with `#` that must be stripped before CSV parsing.

The API occasionally returns HTTP 500 for specific year ranges. `fetch_snotel()` retries up to 3 times with a 2-second delay and skips the period if it still fails.

### Water year
Water year runs Oct 1 – Sep 30. WY2025 = Oct 1 2025 – Sep 30 2026. All historical comparisons align on day-of-water-year (DOWY), not calendar date.

### Port
The Flask app runs on **port 8080** (not 5000) because macOS AirPlay Receiver occupies port 5000 and returns 403 to the browser.

### Matplotlib backend
`matplotlib.use("Agg")` is set at module import time in `snotel_analysis.py` so the script works headless (no display). Jupyter overrides this automatically via `%matplotlib inline`.

## File structure

```
snotel_analysis.py      Core analysis library (fetch, compute, plot)
app.py                  Flask web app with Leaflet map UI
whitney_snowpack.ipynb  Jupyter notebook version
requirements.txt        Python dependencies
README.md               User-facing docs and chart interpretation guide
```

## Running locally

```bash
# One-time setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# CLI — generates snowpack_forecast.png
python snotel_analysis.py

# Web app — open http://localhost:8080
python app.py

# Notebook
jupyter notebook whitney_snowpack.ipynb
```

## Station catalogue (app.py)

20 stations across three regions, each with coordinates for the Leaflet map:
- **Southern Sierra** (red dots) — Whitney area MSNT stations
- **Central Sierra** (yellow dots) — Sonora Pass / Tioga corridor SNTL stations
- **Tahoe / Carson** (blue dots) — Lake Tahoe area SNTL stations

## Known limitations / future ideas

- Each forecast makes 11 sequential NRCS API calls (~30 sec). Adding a cache (SQLite + daily refresh) would make the web app feel instant and is the main prerequisite for hosting publicly.
- The ratio forecast breaks down when the historical median at the current DOWY is near zero (late season, low-snow years). The code detects this and returns a zero projection.
- Render.com is the recommended path for public hosting: connect the GitHub repo, set start command to `gunicorn app:app`, free tier available.
