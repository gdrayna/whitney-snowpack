"""
Local web app for NRCS snowpack forecast.
Run:  .venv/bin/python app.py
Open: http://localhost:8080
"""

import io
import base64
import json
import traceback
import numpy as np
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
    # Central Sierra — Sonora / Tioga / Mammoth corridor
    ("317:CA:SNTL", "Agnew Meadows",        8340, "Central Sierra",   37.686,  -119.087),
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

# ── Ski resort catalogue ───────────────────────────────────────────────────────
# (id, name, base_ft, summit_ft, lat, lon)
RESORTS = [
    ("resort_mammoth",    "Mammoth Mountain",     7953, 11053, 37.630, -119.032),
    ("resort_june",       "June Mountain",        7545, 10135, 37.770, -119.081),
    ("resort_palisades",  "Palisades Tahoe",      6200,  8700, 39.197, -120.235),
    ("resort_northstar",  "Northstar California", 6330,  8610, 39.274, -120.121),
    ("resort_heavenly",   "Heavenly Mountain",    6540, 10067, 38.935, -119.940),
    ("resort_kirkwood",   "Kirkwood Mountain",    7800,  9800, 38.685, -120.065),
    ("resort_sierra",     "Sierra-at-Tahoe",      6640,  8852, 38.800, -120.080),
    ("resort_sugarbowl",  "Sugar Bowl",           6883,  8383, 39.303, -120.360),
    ("resort_bearvalley", "Bear Valley",          7000,  8500, 38.465, -120.035),
]

# SNOTEL triplets blended for each resort (2-3 nearest stations)
RESORT_STATIONS = {
    "resort_mammoth":    ["317:CA:SNTL", "846:CA:SNTL"],
    "resort_june":       ["317:CA:SNTL", "846:CA:SNTL"],
    "resort_palisades":  ["784:CA:SNTL", "848:CA:SNTL", "809:CA:SNTL"],
    "resort_northstar":  ["784:CA:SNTL", "848:CA:SNTL"],
    "resort_heavenly":   ["463:CA:SNTL", "1067:CA:SNTL"],
    "resort_kirkwood":   ["1067:CA:SNTL", "462:CA:SNTL", "463:CA:SNTL"],
    "resort_sierra":     ["463:CA:SNTL", "1067:CA:SNTL"],
    "resort_sugarbowl":  ["848:CA:SNTL", "809:CA:SNTL"],
    "resort_bearvalley": ["1067:CA:SNTL", "462:CA:SNTL"],
}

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
    .legend-diamond {
      width: 10px; height: 10px;
      background: #805ad5;
      flex-shrink: 0;
      border: 2px solid rgba(0,0,0,0.25);
      transform: rotate(45deg);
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
    .elev-note {
      font-size: 0.73rem; color: #718096; margin-top: 0.25rem;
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
        <h2>Select Location</h2>
        <p style="font-size:0.8rem;color:#718096;margin:0.25rem 0 0.75rem">
          Click a marker on the map or choose from the list.
        </p>

        <label for="station">Station or Resort</label>
        <select name="station" id="station">
          <optgroup label="Ski Resorts">
            {% for r in resorts %}
            <option value="{{ r[0] }}" {% if r[0] == selected %}selected{% endif %}>
              {{ r[1] }} &mdash; {{ "{:,}".format(r[2]) }}&ndash;{{ "{:,}".format(r[3]) }} ft
            </option>
            {% endfor %}
          </optgroup>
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

      <!-- Elevation picker — shown only for resorts -->
      <div id="elev-picker" style="display:none">
        <label for="elevation_type">Elevation</label>
        <select name="elevation_type" id="elevation_type">
          <option value="base" {% if elevation_type == 'base' %}selected{% endif %} id="opt-base">Base</option>
          <option value="summit" {% if elevation_type == 'summit' %}selected{% endif %} id="opt-summit">Summit</option>
        </select>
        <p class="elev-note" id="elev-note">Forecast adjusted to selected elevation via 15%/1000 ft lapse rate.</p>
      </div>

      <div>
        <label for="trip_date">Trip date</label>
        <input type="date" name="trip_date" id="trip_date"
               value="{{ trip_date_str }}" min="2026-01-01" max="2026-09-30">
      </div>

      <div>
        <button type="submit">Run Forecast</button>
        <div class="spinner" id="spinner">Fetching data &mdash; this may take ~30&ndash;90 sec&hellip;</div>
      </div>

      <div>
        <div class="legend">
          <div class="legend-item">
            <div class="legend-diamond"></div>
            <span>Ski Resort (composite SNOTEL blend)</span>
          </div>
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
    // ── Data injected from Python ──────────────────────────────────────────────
    var SNOTEL_STATIONS = {{ stations_json | safe }};
    var RESORT_LIST = {{ resorts_json | safe }};
    var SELECTED = "{{ selected }}";

    var REGION_COLOR = {
      "Southern Sierra": "#e53e3e",
      "Central Sierra":  "#d69e2e",
      "Tahoe / Carson":  "#3182ce"
    };

    // ── Map setup ──────────────────────────────────────────────────────────────
    var map = L.map('map').setView([38.2, -119.5], 7);

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '\u00a9 <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
      maxZoom: 13
    }).addTo(map);

    var select = document.getElementById('station');
    var snotelMarkers = {};
    var resortMarkers = {};

    // ── SNOTEL station markers ─────────────────────────────────────────────────
    function makeSnotelMarker(station, selectedId) {
      var triplet = station[0], name = station[1], elev = station[2];
      var region = station[3], lat = station[4], lon = station[5];
      var color = REGION_COLOR[region] || '#666';
      var isSel = triplet === selectedId;
      var m = L.circleMarker([lat, lon], {
        radius: isSel ? 10 : 7,
        fillColor: color,
        color: isSel ? '#1a202c' : 'rgba(0,0,0,0.3)',
        weight: isSel ? 2.5 : 1.5,
        fillOpacity: isSel ? 1.0 : 0.75
      }).addTo(map);
      m.bindTooltip(
        '<strong>' + name + '</strong><br>' + elev.toLocaleString() + ' ft \u00b7 ' + region,
        {direction: 'top', offset: [0, -6]}
      );
      m.on('click', function() {
        select.value = triplet;
        onStationChange();
      });
      return m;
    }

    function updateSnotelMarkers(selectedId) {
      SNOTEL_STATIONS.forEach(function(s) {
        var m = snotelMarkers[s[0]];
        if (!m) return;
        var color = REGION_COLOR[s[3]] || '#666';
        var isSel = s[0] === selectedId;
        m.setStyle({
          radius: isSel ? 10 : 7,
          fillColor: color,
          color: isSel ? '#1a202c' : 'rgba(0,0,0,0.3)',
          weight: isSel ? 2.5 : 1.5,
          fillOpacity: isSel ? 1.0 : 0.75
        });
        if (isSel) m.bringToFront();
      });
    }

    // ── Ski resort markers (purple diamond) ───────────────────────────────────
    function resortDivIcon(isSel) {
      var sz = isSel ? 14 : 10;
      var border = isSel ? '2.5px solid #1a202c' : '1.5px solid rgba(0,0,0,0.4)';
      return L.divIcon({
        className: '',
        html: '<div style="width:' + sz + 'px;height:' + sz + 'px;background:#805ad5;border:' + border + ';transform:rotate(45deg)"></div>',
        iconSize: [sz, sz],
        iconAnchor: [sz / 2, sz / 2],
        tooltipAnchor: [0, -sz / 2]
      });
    }

    function makeResortMarker(resort, selectedId) {
      var id = resort[0], name = resort[1], base = resort[2];
      var summit = resort[3], lat = resort[4], lon = resort[5];
      var isSel = id === selectedId;
      var m = L.marker([lat, lon], {icon: resortDivIcon(isSel)}).addTo(map);
      m.bindTooltip(
        '<strong>' + name + '</strong><br>Base: ' + base.toLocaleString() + ' ft / Summit: ' + summit.toLocaleString() + ' ft',
        {direction: 'top', offset: [0, -8]}
      );
      m.on('click', function() {
        select.value = id;
        onStationChange();
      });
      return m;
    }

    function updateResortMarkers(selectedId) {
      RESORT_LIST.forEach(function(r) {
        var m = resortMarkers[r[0]];
        if (!m) return;
        var isSel = r[0] === selectedId;
        m.setIcon(resortDivIcon(isSel));
        if (isSel) m.bringToFront();
      });
    }

    // Build all markers
    SNOTEL_STATIONS.forEach(function(s) {
      snotelMarkers[s[0]] = makeSnotelMarker(s, SELECTED);
    });
    RESORT_LIST.forEach(function(r) {
      resortMarkers[r[0]] = makeResortMarker(r, SELECTED);
    });

    // ── Elevation picker logic ─────────────────────────────────────────────────
    function updateElevPicker(val) {
      var picker = document.getElementById('elev-picker');
      var isResort = val.indexOf('resort_') === 0;
      picker.style.display = isResort ? 'block' : 'none';
      if (isResort) {
        var resort = null;
        for (var i = 0; i < RESORT_LIST.length; i++) {
          if (RESORT_LIST[i][0] === val) { resort = RESORT_LIST[i]; break; }
        }
        if (resort) {
          document.getElementById('opt-base').textContent = 'Base (' + resort[2].toLocaleString() + ' ft)';
          document.getElementById('opt-summit').textContent = 'Summit (' + resort[3].toLocaleString() + ' ft)';
        }
      }
    }

    // ── Unified change handler ─────────────────────────────────────────────────
    function onStationChange() {
      var val = select.value;
      updateElevPicker(val);

      var isResort = val.indexOf('resort_') === 0;
      if (isResort) {
        updateResortMarkers(val);
        updateSnotelMarkers('');
        var r = null;
        for (var i = 0; i < RESORT_LIST.length; i++) {
          if (RESORT_LIST[i][0] === val) { r = RESORT_LIST[i]; break; }
        }
        if (r) map.setView([r[4], r[5]], 9);
      } else {
        updateSnotelMarkers(val);
        updateResortMarkers('');
        var st = null;
        for (var i = 0; i < SNOTEL_STATIONS.length; i++) {
          if (SNOTEL_STATIONS[i][0] === val) { st = SNOTEL_STATIONS[i]; break; }
        }
        if (st) map.setView([st[4], st[5]], 9);
      }
    }

    // Wire up dropdown
    select.addEventListener('change', onStationChange);

    // Initialise on page load
    document.addEventListener('DOMContentLoaded', function() {
      updateElevPicker(SELECTED);
      // Pan to selected location
      var isResort = SELECTED.indexOf('resort_') === 0;
      if (isResort) {
        for (var i = 0; i < RESORT_LIST.length; i++) {
          if (RESORT_LIST[i][0] === SELECTED) {
            map.setView([RESORT_LIST[i][4], RESORT_LIST[i][5]], 9);
            break;
          }
        }
      } else {
        for (var i = 0; i < SNOTEL_STATIONS.length; i++) {
          if (SNOTEL_STATIONS[i][0] === SELECTED) {
            map.setView([SNOTEL_STATIONS[i][4], SNOTEL_STATIONS[i][5]], 9);
            break;
          }
        }
      }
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
        resorts=RESORTS,
        stations_json=json.dumps(STATIONS),
        resorts_json=json.dumps(RESORTS),
        selected=default_triplet,
        trip_date_str=default_trip_date,
        elevation_type="base",
        chart_b64=None,
        error=None,
        latest_swe="—",
        pct_median="—",
        proj_swe="—",
        swe_class="",
        proj_class="",
    )

    if request.method == "POST":
        selection = request.form.get("station", default_triplet)
        trip_date_str = request.form.get("trip_date", default_trip_date)
        elevation_type = request.form.get("elevation_type", "base")
        ctx["selected"] = selection
        ctx["trip_date_str"] = trip_date_str
        ctx["elevation_type"] = elevation_type

        try:
            trip_date = date.fromisoformat(trip_date_str)
            if selection.startswith("resort_"):
                result = run_resort_forecast(selection, elevation_type, trip_date)
            else:
                result = run_snotel_forecast(selection, trip_date)
            ctx["chart_b64"], ctx["latest_swe"], ctx["pct_median"], ctx["proj_swe"] = result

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


# ── Single-station forecast (existing behaviour) ───────────────────────────────

def run_snotel_forecast(triplet: str, trip_date: date):
    station_name = next((name for t, name, *_ in STATIONS if t == triplet), triplet)

    current_df = fetch_snotel(CURRENT_WATER_YEAR_START, date.today(), triplet)
    current_df["dowy"] = current_df.index.map(day_of_water_year)

    hist_median = get_historical_median_for(triplet)
    extrap_df = extrapolate_melt(current_df, hist_median, trip_date)

    return _build_result(current_df, hist_median, extrap_df, station_name, trip_date)


# ── Resort composite forecast ──────────────────────────────────────────────────
# Method:
#   1. Fetch current-year SWE for each contributing SNOTEL station.
#   2. Geometric mean across stations per day:  exp(mean(log(SWE_i)))
#   3. Elevation lapse adjustment: +/-15% per 1000 ft relative to mean station elev.
#   4. Repeat steps 1-3 for historical medians, then run the same ratio forecast.

EPS = 0.01          # clamp floor before log to avoid log(0)
LAPSE_PCT = 0.15    # fractional SWE change per 1000 ft elevation

def _geo_mean_series(df: pd.DataFrame) -> pd.Series:
    """Geometric mean of columns per row, ignoring NaN."""
    log_mean = np.log(df.clip(lower=EPS)).mean(axis=1)
    result = np.exp(log_mean)
    result[df.isna().all(axis=1)] = np.nan
    return result


def run_resort_forecast(resort_id: str, elevation_type: str, trip_date: date):
    resort = next(r for r in RESORTS if r[0] == resort_id)
    resort_name, base_ft, summit_ft = resort[1], resort[2], resort[3]
    target_elev = base_ft if elevation_type == "base" else summit_ft

    triplets = RESORT_STATIONS[resort_id]

    # Mean elevation of contributing stations (for lapse reference point)
    station_elevs = [s[2] for s in STATIONS if s[0] in triplets]
    mean_station_elev = float(np.mean(station_elevs)) if station_elevs else target_elev
    lapse = LAPSE_PCT * (target_elev - mean_station_elev) / 1000.0

    # ── Current water year ─────────────────────────────────────────────────────
    cur_series = {}
    for t in triplets:
        df = fetch_snotel(CURRENT_WATER_YEAR_START, date.today(), t)
        if not df.empty and "SWE_in" in df.columns:
            cur_series[t] = df["SWE_in"].rename(t)

    if not cur_series:
        raise ValueError("No current-year data available for any contributing station.")

    aligned_cur = pd.concat(list(cur_series.values()), axis=1)
    adjusted_cur = (_geo_mean_series(aligned_cur) * (1.0 + lapse)).clip(lower=0)

    composite_df = pd.DataFrame({"SWE_in": adjusted_cur})
    composite_df["dowy"] = composite_df.index.map(day_of_water_year)

    # ── Historical medians ─────────────────────────────────────────────────────
    hist_list = []
    for t in triplets:
        try:
            hist_list.append(get_historical_median_for(t))
        except Exception as e:
            print(f"  Warning: history unavailable for {t}: {e}")

    if not hist_list:
        raise ValueError("No historical data available for any contributing station.")

    m_geo  = (_geo_mean_series(pd.concat([h["median_swe"].rename(i) for i, h in enumerate(hist_list)], axis=1)) * (1.0 + lapse)).clip(lower=0)
    p25_geo = (_geo_mean_series(pd.concat([h["p25_swe"].rename(i)    for i, h in enumerate(hist_list)], axis=1)) * (1.0 + lapse)).clip(lower=0)
    p75_geo = (_geo_mean_series(pd.concat([h["p75_swe"].rename(i)    for i, h in enumerate(hist_list)], axis=1)) * (1.0 + lapse)).clip(lower=0)

    composite_hist = pd.DataFrame({
        "median_swe": m_geo,
        "p25_swe":    p25_geo,
        "p75_swe":    p75_geo,
    })

    # ── Extrapolate and plot ───────────────────────────────────────────────────
    extrap_df = extrapolate_melt(composite_df, composite_hist, trip_date)

    elev_label = "base" if elevation_type == "base" else "summit"
    display_name = f"{resort_name} ({elev_label}, {target_elev:,} ft) — composite SNOTEL blend"

    return _build_result(composite_df, composite_hist, extrap_df, display_name, trip_date)


# ── Shared result builder ──────────────────────────────────────────────────────

def _build_result(current_df, hist_median, extrap_df, display_name, trip_date):
    swe_series = current_df["SWE_in"].dropna()
    latest_str = f"{swe_series.iloc[-1]:.1f}" if not swe_series.empty else "n/a"

    pct_str = "n/a"
    if not swe_series.empty:
        last_dowy = day_of_water_year(swe_series.index[-1])
        if last_dowy in hist_median.index:
            med_now = hist_median.loc[last_dowy, "median_swe"]
            if med_now > 0:
                pct_str = f"{100 * swe_series.iloc[-1] / med_now:.0f}"

    proj_str = "n/a"
    if not extrap_df.empty:
        trip_row = extrap_df[extrap_df["Date"] == pd.Timestamp(trip_date)]
        if not trip_row.empty:
            proj_str = f"{trip_row['SWE_projected'].values[0]:.1f}"

    fig = make_plot(current_df, hist_median, extrap_df,
                    station_name=display_name, trip_date=trip_date)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    chart_b64 = base64.b64encode(buf.read()).decode()

    return chart_b64, latest_str, pct_str, proj_str


if __name__ == "__main__":
    print("Starting server \u2192 http://localhost:8080")
    app.run(debug=True, port=8080)
