# Whitney Area Snowpack Forecast

Pulls real-time and historical Snow Water Equivalent (SWE) data from the NRCS SNOTEL network to forecast snowpack conditions near Mount Whitney for a late-June trip window.

## Station

**Cottonwood Lakes MSNT** — Triplet `CWD:CA:MSNT`  
Elevation: 10,180 ft | Located at the Cottonwood Lakes trailhead in the southern Sierra Nevada, the primary eastern approach to Mt. Whitney.

> **Note on station selection:** The southern Sierra near Mt. Whitney has no automated SNOTEL stations. The closest automated telemetry is Cottonwood Lakes (MSNT = Manual Snow Telemetry), which transmits daily SWE readings. Daily data is available from approximately WY2014 onward.

## Data Source

All data comes from the **NRCS Water and Climate Center** via their public Report Generator API:

```
https://wcc.sc.egov.usda.gov/reportGenerator/view_csv/customSingleStationReport/daily/
  CWD:CA:MSNT/{start_date},{end_date}/WTEQ::value,SNWD::value
```

- `WTEQ` — Snow Water Equivalent (inches): the depth of water that would result from melting the snowpack. The primary metric for forecasting snowmelt runoff and route passability.
- `SNWD` — Snow Depth (inches): actual depth of snowpack. Useful for trail/pass conditions.

Data is updated daily, typically by 8 AM local time.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

**Script (generates PNG):**
```bash
python snotel_analysis.py
```

**Jupyter notebook (interactive):**
```bash
jupyter notebook whitney_snowpack.ipynb
```

The first run fetches ~10 years of historical data (11 API calls) and takes about 30 seconds.

## How to Read the Chart

| Element | Meaning |
|---|---|
| Red line | Current water year (Oct 2025 – today) SWE |
| Blue dashed line | 10-year historical median SWE by calendar date |
| Blue shaded band | 25th–75th percentile range of historical SWE (middle 50% of years) |
| Orange dotted line | Linear melt extrapolation from the last 30 days of data |
| Orange dot | Projected SWE on June 20 |
| Green dashed vertical | Trip target date (June 20) |

**If the red line is above the blue band:** above-average snow year — expect deeper snow, possible route complications into late June.

**If the red line is inside the blue band:** typical year — use the orange projection for a rough estimate of remaining snowpack.

**If the red line is below the blue band:** low snow year — trails and passes will likely be clear or nearly clear by mid-June.

## Interpreting the Extrapolation

The orange line is a simple linear fit to the most recent 30 days of SWE data. This works reasonably well during the main melt season (April–June) when melt rate is roughly constant. It will **overestimate** remaining snow if:
- A late-season storm hits (pushes the line back up)
- The melt accelerates as elevation-adjusted temperature rises in June

Treat the June 20 projection as a rough lower bound on snowpack, not a guarantee.

## Key Thresholds for Trip Planning

- **SWE > 10 in on Jun 20:** Expect significant snowfields on passes and upper routes; ice axe and crampons likely needed.
- **SWE 4–10 in:** Patchy snow on north-facing slopes and above ~12,000 ft; microspikes useful.
- **SWE < 4 in:** Route likely snow-free or minimal snow; normal summer conditions.

These thresholds are rough guides for the Cottonwood/Whitney area and will vary by exact route and aspect.
