"""
Local web app for NRCS snowpack forecast.
Run:  .venv/bin/python app.py
Open: http://localhost:8080
"""

import io
import base64
import json
import traceback
from flask import Flask, render_template_string, request
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from snotel_analysis import (
    fetch_snotel, get_historical_median_for, extrapolate_melt,
    make_plot, TRIP_DATE, CURRENT_WATER_YEAR_START,
    day_of_water_year,
)
from datetime import date
import pandas as pd

app = Flask(__name__)

# ── Station catalogue ──────────────────────────────────────────────────────────
# (triplet, display_name, elevation_ft, region, lat, lon)
STATIONS = [
    # Southern Sierra — Whitney area
    ("CWD:CA:MSNT", "Cottonwood Lakes",    10180, "Southern Sierra",  36.483,  -118.177),
    ("UTY:CA:MSNT", "Upper Tyndall Creek", 11430, "Southern Sierra",  36.650,  -118.397),
    ("CHP:CA:MSNT", "Chagoopa Plateau",    10360, "Southern Sierra",  36.497,  -118.442),
    ("FRW:CA:MSNT", "Farewell Gap",        10250, "Southern Sierra",  36.412,  -118.583),
    # Central Sierra — Sonora / Tioga
    ("846:CA:SNTL", "Virginia Lakes Ridge", 9400, "Central Sierra",   38.073,  -119.234),
    ("771:CA:SNTL", "Sonora Pass",          8770, "Central Sierra",   38.310,  -119.600),
    ("574:CA:SNTL", "Leavitt Lake",         9600, "Central Sierra",   38.276,  -119.613),
    ("575:CA:SNTL", "Leavitt Meadows",      7200, "Central Sierra",   38.304,  -119.551),
    ("1052:CA:SNTL","Summit Meadow",        9360, "Central Sierra",   38.397,  -119.537),
    ("587:CA:SNTL", "Lobdell Lake",         9260, "Central Sierra",   38.437,  -119.367),
    # Lake Tahoe / Carson Range
    ("1317:CA:SNTL","Willow Flat CA",       8220, "Tahoe / Carson",   38.272,  -119.451),
    ("697:CA:SNTL", "Poison Flat",          7730, "Tahoe / Carson",   38.506,  -119.625),
    ("633:CA:SNTL", "Monitor Pass",         8320, "Tahoe / Carson",   38.668,  -119.609),
    ("462:CA:SNTL", "Ebbetts Pass",         8660, "Tahoe / Carson",   38.550,  -119.805),
    ("1067:CA:SNTL","Carson Pass",          8360, "Tahoe / Carson",   38.693,  -120.002),
    ("848:CA:SNTL", "Ward Creek #3",        6750, "Tahoe / Carson",   39.135,  -120.219),
    ("809:CA:SNTL", "Tahoe City Cross",     6760, "Tahoe / Carson",   39.172,  -120.154),
    ("784:CA:SNTL", "Palisades Tahoe",      8010, "Tahoe / Carson",   39.190,  -120.266),
    ("463:CA:SNTL", "Echo Peak",            7650, "Tahoe / Carson",   38.849,  -120.080),
    ("724:CA:SNTL", "Rubicon #2",           7560, "Tahoe / Carson",   38.999,  -120.131),
]

REGION_COLORS = {
    "Southern Sierra": "#e53e3e",
    "Central Sierra":  "#d69e2e",
    "Tahoe / Carson":  "#3182ce",
}

from itertools import groupby
def grouped_stations():
    return {
        region: list(items)
        for region, items in groupby(STATIONS, key=lambda s: s[3])
    }


# ── HTML template ──────────────────────────────────────────────────────────────
HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sierra Snowpack Forecast</title>

  <!-- Leaflet -->
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f0f4f8;
      color: #1a202c;
      margin: 0;
      padding: 1.5rem 1rem;
    }
    h1 { font-size: 1.5rem; margin: 0 0 0.15rem; }
    .subtitle { color: #4a5568; font-size: 0.85rem; margin-bottom: 1.25rem; }

    .top-panel {
      display: grid;
      grid-template-columns: 340px 1fr;
      gap: 1rem;
      margin-bottom: 1.25rem;
      align-items: start;
    }

    /* ── Map ── */
    #map {
      height: 420px;
      border-radius: 10px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.12);
    }

    /* ── Controls ── */
    .controls {
      background: white;
      border-radius: 10px;
      padding: 1.25rem;
      box-shadow: 0 1px 4px rgba(0,0,0,0.08);
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }
    .controls h2 { margin: 0 0 0.1rem; font-size: 1rem; }
    label { font-size: 0.8rem; font-weight: 600; display: block; margin-bottom: 0.3rem; color: #4a5568; }
    select, input[type=date] {
      width: 100%;
      padding: 0.45rem 0.65rem;
      border: 1px solid #cbd5e0;
      border-radius: 6px;
      font-size: 0.9rem;
      background: white;
    }
    button {
      width: 100%;
      padding: 0.6rem;
      background: #3182ce;
      color: white;
      border: none;
      border-radius: 6px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
    }
    button:hover { background: #2b6cb0; }
    .loading button { opacity: 0.6; pointer-events: none; }
    .spinner { display: none; font-size: 0.8rem; color: #718096; text-align: center; }
    .loading .spinner { display: block; }

    /* ── Legend ── */
    .legend {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
      font-size: 0.8rem;
    }
    .legend-item { display: flex; align-items: center; gap: 0.5rem; }
    .legend-dot {
      width: 12px; height: 12px;
      border-radius: 50%;
      flex-shrink: 0;
      border: 2px solid rgba(0,0,0,0.25);
    }

    /* ── Results card ── */
    .card {
      background: white;
      border-radius: 10px;
      padding: 1.25rem;
      box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }
    .stats {
      display: flex;
      gap: 2.5rem;
      margin-bottom: 1rem;
      flex-wrap: wrap;
    }
    .stat-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; color: #718096; }
    .stat-value { font-size: 1.35rem; font-weight: 700; }
    .stat-value.low  { color: #e53e3e; }
    .stat-value.med  { color: #d69e2e; }
    .stat-value.high { color: #38a169; }
    .chart img { width: 100%; border-radius: 6px; }
    .error {
      background: #fff5f5; border: 1px solid #fc8181;
      border-radius: 6px; padding: 1rem; color: #c53030;
      white-space: pre-wrap; font-family: monospace; font-size: 0.82rem;
    }
  </style>
</head>
<body>
  <h1>Sierra Snowpack Forecast</h1>
  <p class="subtitle">
    NRCS station data · Current water year vs. 10-year historical median ·
    Ratio-based melt forecast
  </p>

  <form method="post" id="forecast-form">
  <div class="top-panel">

    <!-- Map -->
    <div id="map"></div>

    <!-- Controls -->
    <div class="controls">
      <div>
        <h2>Select Station</h2>
        <p style="font-size:0.8rem;color:#718096;margin:0.25rem 0 0.75rem">
          Click a dot on the map or choose from the list.
        </p>
        <label for="station">Station</label>
        <select name="station" id="station">
          {% for region, stations in groups.items() %}
          <optgroup label="{{ region }}">
            {% for s in stations %}
            <option value="{{ s[0] }}" {% if s[0] == selected %}selected{% endif %}>
              {{ s[1] }} ({{ "{:,}".format(s[2]) }} ft)
            </option>
            {% endfor %}
          </optgroup>
          {% endfor %}
        </select>
      </div>

      <div>
        <label for="trip_date">Trip date</label>
        <input type="date" name="trip_date" id="trip_date"
               value="{{ trip_date_str }}" min="2026-01-01" max="2026-09-30">
      </div>

      <div>
        <button type="submit">Run Forecast</button>
        <div class="spinner" id="spinner">Fetching data — ~30 sec…</div>
      </div>

      <div>
        <div class="legend">
          <div class="legend-item">
            <div class="legend-dot" style="background:#e53e3e"></div>
            <span>Southern Sierra (Whitney area)</span>
          </div>
          <div class="legend-item">
            <div class="legend-dot" style="background:#d69e2e"></div>
            <span>Central Sierra</span>
          </div>
          <div class="legend-item">
            <div class="legend-dot" style="background:#3182ce"></div>
            <span>Tahoe / Carson Range</span>
          </div>
        </div>
      </div>
    </div>
  </div>
  </form>

  {% if error %}
  <div class="error">{{ error }}</div>
  {% elif chart_b64 %}
  <div class="card">
    <div class="stats">
      <div class="stat">
        <div class="stat-label">Latest SWE</div>
        <div class="stat-value {{ swe_class }}">{{ latest_swe }} in</div>
      </div>
      <div class="stat">
        <div class="stat-label">% of Historical Median</div>
        <div class="stat-value {{ swe_class }}">{{ pct_median }}%</div>
      </div>
      <div class="stat">
        <div class="stat-label">Projected SWE on {{ trip_date_str }}</div>
        <div class="stat-value {{ proj_class }}">{{ proj_swe }} in</div>
      </div>
    </div>
    <div class="chart">
      <img src="data:image/png;base64,{{ chart_b64 }}" alt="Snowpack forecast chart">
    </div>
  </div>
  {% endif %}

  <script>
    // ── Station data injected from Python ──────────────────────────────────────
    const STATIONS = {{ stations_json | safe }};
    const SELECTED = "{{ selected }}";

    const REGION_COLOR = {
      "Southern Sierra": "#e53e3e",
      "Central Sierra":  "#d69e2e",
      "Tahoe / Carson":  "#3182ce",
    };

    // ── Map setup ──────────────────────────────────────────────────────────────
    const map = L.map('map').setView([37.8, -119.3], 7);

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
      maxZoom: 13,
    }).addTo(map);

    const select = document.getElementById('station');
    const markers = {};

    function makeMarker(station, selected) {
      const [triplet, name, elev, region, lat, lon] = station;
      const color = REGION_COLOR[region] || "#666";
      const isSelected = triplet === selected;

      const marker = L.circleMarker([lat, lon], {
        radius: isSelected ? 10 : 7,
        fillColor: color,
        color: isSelected ? "#1a202c" : "rgba(0,0,0,0.3)",
        weight: isSelected ? 2.5 : 1.5,
        fillOpacity: isSelected ? 1.0 : 0.75,
      }).addTo(map);

      marker.bindTooltip(
        `<strong>${name}</strong><br>${elev.toLocaleString()} ft · ${region}`,
        { direction: "top", offset: [0, -6] }
      );

      marker.on('click', () => {
        select.value = triplet;
        updateMarkers(triplet);
      });

      return marker;
    }

    function updateMarkers(selectedTriplet) {
      STATIONS.forEach(station => {
        const [triplet, , , region, lat, lon] = station;
        const color = REGION_COLOR[region] || "#666";
        const isSelected = triplet === selectedTriplet;
        const m = markers[triplet];
        if (!m) return;
        m.setStyle({
          radius: isSelected ? 10 : 7,
          fillColor: color,
          color: isSelected ? "#1a202c" : "rgba(0,0,0,0.3)",
          weight: isSelected ? 2.5 : 1.5,
          fillOpacity: isSelected ? 1.0 : 0.75,
        });
        if (isSelected) m.bringToFront();
      });
    }

    // Build markers
    STATIONS.forEach(station => {
      markers[station[0]] = makeMarker(station, SELECTED);
    });

    // Pan to selected station on load
    const sel = STATIONS.find(s => s[0] === SELECTED);
    if (sel) map.setView([sel[4], sel[5]], 9);

    // Dropdown → update map highlight + pan
    select.addEventListener('change', () => {
      const triplet = select.value;
      updateMarkers(triplet);
      const st = STATIONS.find(s => s[0] === triplet);
      if (st) map.setView([st[4], st[5]], 9);
    });

    // Loading spinner on submit
    document.getElementById('forecast-form').addEventListener('submit', function() {
      this.classList.add('loading');
      document.getElementById('spinner').style.display = 'block';
    });
  </script>
</body>
</html>
"""


# ── Route ──────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET", "POST"])
def index():
    groups = grouped_stations()
    default_triplet = "CWD:CA:MSNT"
    default_trip_date = TRIP_DATE.strftime("%Y-%m-%d")

    ctx = dict(
        groups=groups,
        stations_json=json.dumps(STATIONS),
        selected=default_triplet,
        trip_date_str=default_trip_date,
        chart_b64=None,
        error=None,
        latest_swe="—",
        pct_median="—",
        proj_swe="—",
        swe_class="",
        proj_class="",
    )

    if request.method == "POST":
        triplet = request.form.get("station", default_triplet)
        trip_date_str = request.form.get("trip_date", default_trip_date)
        ctx["selected"] = triplet
        ctx["trip_date_str"] = trip_date_str

        try:
            trip_date = date.fromisoformat(trip_date_str)
            ctx["chart_b64"], ctx["latest_swe"], ctx["pct_median"], ctx["proj_swe"] = (
                run_forecast(triplet, trip_date)
            )
            try:
                pct = float(ctx["pct_median"])
                ctx["swe_class"] = "high" if pct >= 75 else ("med" if pct >= 40 else "low")
            except (ValueError, TypeError):
                pass
            try:
                proj = float(ctx["proj_swe"])
                ctx["proj_class"] = "high" if proj >= 10 else ("med" if proj >= 4 else "low")
            except (ValueError, TypeError):
                pass
        except Exception:
            ctx["error"] = traceback.format_exc()

    return render_template_string(HTML, **ctx)


def run_forecast(triplet: str, trip_date: date):
    station_name = next((name for t, name, *_ in STATIONS if t == triplet), triplet)

    current_df = fetch_snotel(CURRENT_WATER_YEAR_START, date.today(), triplet)
    current_df["dowy"] = current_df.index.map(day_of_water_year)

    hist_median = get_historical_median_for(triplet)
    extrap_df = extrapolate_melt(current_df, hist_median, trip_date)

    swe_series = current_df["SWE_in"].dropna()
    latest = swe_series.iloc[-1] if not swe_series.empty else None
    latest_str = f"{latest:.1f}" if latest is not None else "n/a"

    last_dowy = day_of_water_year(swe_series.index[-1]) if not swe_series.empty else None
    pct_str = "n/a"
    if last_dowy is not None and last_dowy in hist_median.index:
        med_now = hist_median.loc[last_dowy, "median_swe"]
        if med_now > 0 and latest is not None:
            pct_str = f"{100 * latest / med_now:.0f}"

    proj_str = "n/a"
    if not extrap_df.empty:
        trip_row = extrap_df[extrap_df["Date"] == pd.Timestamp(trip_date)]
        if not trip_row.empty:
            proj_str = f"{trip_row['SWE_projected'].values[0]:.1f}"

    fig = make_plot(current_df, hist_median, extrap_df,
                    station_name=station_name, trip_date=trip_date)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    chart_b64 = base64.b64encode(buf.read()).decode()

    return chart_b64, latest_str, pct_str, proj_str


if __name__ == "__main__":
    print("Starting server → http://localhost:8080")
    app.run(debug=True, port=8080)
