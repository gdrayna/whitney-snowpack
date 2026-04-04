"""
Whitney Area Snowpack Analysis
-------------------------------
Core analysis library. Used by both the CLI (run directly) and the
Flask web app (app.py).

Note on station: The southern Sierra near Mt. Whitney has no automated
SNOTEL stations. The closest automated telemetry station is Cottonwood
Lakes (triplet CWD:CA:MSNT) at 10,180 ft — right at the Cottonwood
Lakes trailhead, a primary eastern Whitney approach. Daily data is
available from approximately WY2014 onward.
"""

import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # file-only output; Jupyter overrides via %matplotlib inline
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from io import StringIO
from datetime import date, timedelta

# ── Defaults (used by CLI) ─────────────────────────────────────────────────────
DEFAULT_TRIPLET = "CWD:CA:MSNT"
DEFAULT_STATION_NAME = "Cottonwood Lakes"

BASE_URL = (
    "https://wcc.sc.egov.usda.gov/reportGenerator/view_csv/"
    "customSingleStationReport/daily/{triplet}/"
    "{start},{end}/WTEQ::value,SNWD::value"
)

CURRENT_WATER_YEAR_START = date(2025, 10, 1)
HISTORICAL_YEARS = 10          # how many prior water years to use
TRIP_DATE = date(2026, 6, 20)  # default target date for snowpack estimate


# ── Helpers ────────────────────────────────────────────────────────────────────

def fetch_snotel(start: date, end: date, triplet: str = DEFAULT_TRIPLET) -> pd.DataFrame:
    """Download daily NRCS CSV for the given station triplet and return a cleaned DataFrame."""
    url = BASE_URL.format(
        triplet=triplet,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
    )
    print(f"  Fetching {triplet} {start} → {end} …")

    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            break
        except requests.exceptions.HTTPError as e:
            if attempt == 2:
                print(f"    Warning: {e} — skipping this period")
                return pd.DataFrame(columns=["SWE_in", "SnowDepth_in"])
            import time; time.sleep(2)

    lines = [ln for ln in resp.text.splitlines() if not ln.startswith("#")]
    if not lines:
        return pd.DataFrame(columns=["SWE_in", "SnowDepth_in"])

    df = pd.read_csv(
        StringIO("\n".join(lines)),
        parse_dates=["Date"],
        na_values=[-99.9, -9999, ""],
    )
    df.columns = [c.strip() for c in df.columns]

    rename = {}
    for col in df.columns:
        if "WTEQ" in col or "Snow Water Equivalent" in col:
            rename[col] = "SWE_in"
        elif "SNWD" in col or "Snow Depth" in col:
            rename[col] = "SnowDepth_in"
    df = df.rename(columns=rename)
    df = df.set_index("Date").sort_index()
    return df


def water_year(d: date) -> int:
    """Return the water year that contains date d (Oct 1 starts a new WY)."""
    return d.year if d.month >= 10 else d.year - 1


def day_of_water_year(d: pd.Timestamp) -> int:
    """Day 1 = Oct 1 of that water year."""
    origin = pd.Timestamp(year=water_year(d.date()), month=10, day=1)
    return (d - origin).days + 1


def wy_start(wy: int) -> date:
    return date(wy, 10, 1)

def wy_end(wy: int) -> date:
    return date(wy + 1, 9, 30)


# ── Data fetching ──────────────────────────────────────────────────────────────

def get_current_wy(triplet: str = DEFAULT_TRIPLET) -> pd.DataFrame:
    today = date.today()
    print("Fetching current water year data …")
    df = fetch_snotel(CURRENT_WATER_YEAR_START, today, triplet)
    df["dowy"] = df.index.map(day_of_water_year)
    return df


def get_historical_median_for(triplet: str = DEFAULT_TRIPLET) -> pd.DataFrame:
    """Return median SWE by day-of-water-year over the last N complete WYs."""
    current_wy = water_year(date.today())
    frames = []
    print(f"Fetching historical data ({HISTORICAL_YEARS} prior water years) …")
    for wy in range(current_wy - HISTORICAL_YEARS, current_wy):
        df = fetch_snotel(wy_start(wy), wy_end(wy), triplet)
        if df.empty or "SWE_in" not in df.columns:
            continue
        df["dowy"] = df.index.map(day_of_water_year)
        frames.append(df[["dowy", "SWE_in"]])

    all_hist = pd.concat(frames)
    median = all_hist.groupby("dowy")["SWE_in"].agg(
        median_swe="median",
        p25_swe=lambda x: x.quantile(0.25),
        p75_swe=lambda x: x.quantile(0.75),
    )
    return median


# keep old name working for the notebook
def get_historical_median() -> pd.DataFrame:
    return get_historical_median_for(DEFAULT_TRIPLET)


# ── Extrapolation ──────────────────────────────────────────────────────────────

def extrapolate_melt(
    current_df: pd.DataFrame,
    hist_median: pd.DataFrame,
    trip_date: date = TRIP_DATE,
) -> pd.DataFrame:
    """
    Ratio-based forecast: compute current SWE as a fraction of the historical
    median at today's day-of-water-year, then apply that ratio to the
    historical median curve going forward.

    This preserves the realistic seasonal melt shape (including the spring
    acceleration) rather than assuming a constant daily melt rate.
    """
    swe = current_df["SWE_in"].dropna()
    if len(swe) < 5:
        return pd.DataFrame(columns=["Date", "SWE_projected"])

    last_date = swe.index[-1]
    last_dowy = day_of_water_year(last_date)

    available = hist_median.index
    nearest_dowy = available[np.argmin(np.abs(available - last_dowy))]
    median_now = hist_median.loc[nearest_dowy, "median_swe"]

    if median_now <= 0:
        ratio = 0.0
    else:
        ratio = float(swe.iloc[-1]) / median_now

    days_to_trip = (pd.Timestamp(trip_date) - last_date).days
    if days_to_trip <= 0:
        return pd.DataFrame(columns=["Date", "SWE_projected"])

    future_dates = [last_date + timedelta(days=d) for d in range(1, days_to_trip + 1)]
    projected = []
    for d in future_dates:
        dowy = day_of_water_year(pd.Timestamp(d))
        dowy = max(available.min(), min(available.max(), dowy))
        nearest = available[np.argmin(np.abs(available - dowy))]
        projected.append(max(ratio * hist_median.loc[nearest, "median_swe"], 0.0))

    return pd.DataFrame({"Date": future_dates, "SWE_projected": projected})


# ── Plotting ───────────────────────────────────────────────────────────────────

def dowy_to_date(dowy: int, reference_wy: int = 2025) -> pd.Timestamp:
    """Convert a day-of-water-year back to a calendar date (WY 2025/26)."""
    return pd.Timestamp(wy_start(reference_wy)) + timedelta(days=dowy - 1)


def make_plot(
    current_df: pd.DataFrame,
    hist_median: pd.DataFrame,
    extrap_df: pd.DataFrame,
    station_name: str = DEFAULT_STATION_NAME,
    trip_date: date = TRIP_DATE,
    save_path: str = None,
):
    fig, ax = plt.subplots(figsize=(13, 6))

    # ── Historical IQR band ────────────────────────────────────────────────────
    hist_dates = hist_median.index.map(lambda d: dowy_to_date(d, 2025))
    ax.fill_between(
        hist_dates,
        hist_median["p25_swe"],
        hist_median["p75_swe"],
        alpha=0.20,
        color="steelblue",
        label="Historical IQR (25th–75th pct)",
    )
    ax.plot(
        hist_dates,
        hist_median["median_swe"],
        color="steelblue",
        linewidth=1.8,
        linestyle="--",
        label=f"Historical median ({HISTORICAL_YEARS} yrs)",
    )

    # ── Current water year ─────────────────────────────────────────────────────
    ax.plot(
        current_df.index,
        current_df["SWE_in"],
        color="tomato",
        linewidth=2.2,
        label="Current WY 2025-26",
    )

    # ── Melt extrapolation ─────────────────────────────────────────────────────
    if not extrap_df.empty:
        ax.plot(
            extrap_df["Date"],
            extrap_df["SWE_projected"],
            color="darkorange",
            linewidth=1.6,
            linestyle=":",
            label="Ratio forecast (current % of median → median curve)",
        )
        trip_row = extrap_df[extrap_df["Date"] == pd.Timestamp(trip_date)]
        if not trip_row.empty:
            swe_at_trip = trip_row["SWE_projected"].values[0]
            ax.scatter([trip_date], [swe_at_trip], color="darkorange", zorder=5, s=60)
            ax.annotate(
                f"~{swe_at_trip:.1f} in\n({trip_date.strftime('%b %-d')})",
                xy=(trip_date, swe_at_trip),
                xytext=(10, 12),
                textcoords="offset points",
                fontsize=9,
                color="darkorange",
            )

    # ── Trip date marker ───────────────────────────────────────────────────────
    ax.axvline(
        pd.Timestamp(trip_date),
        color="seagreen",
        linewidth=1.4,
        linestyle="-.",
        label=f"Trip date ({trip_date.strftime('%b %-d')})",
    )
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")

    # ── Formatting ─────────────────────────────────────────────────────────────
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    fig.autofmt_xdate(rotation=30)

    ax.set_xlim(
        pd.Timestamp(CURRENT_WATER_YEAR_START),
        pd.Timestamp(trip_date) + timedelta(days=5),
    )
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Snow Water Equivalent (inches)", fontsize=11)
    ax.set_title(
        f"{station_name} — SWE vs. Historical Median\nSierra Snowpack Forecast",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.grid(axis="x", alpha=0.15)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"\nPlot saved → {save_path}")
    return fig


# ── Main (CLI) ─────────────────────────────────────────────────────────────────

def main():
    current_df = get_current_wy()
    hist_median = get_historical_median_for()
    extrap_df = extrapolate_melt(current_df, hist_median)

    latest = current_df["SWE_in"].dropna()
    print(f"\nLatest SWE reading : {latest.iloc[-1]:.1f} in" if not latest.empty else "\nNo SWE data yet")

    if not extrap_df.empty:
        trip_row = extrap_df[extrap_df["Date"] == pd.Timestamp(TRIP_DATE)]
        if not trip_row.empty:
            print(f"Projected SWE {TRIP_DATE}: {trip_row['SWE_projected'].values[0]:.1f} in")

    make_plot(current_df, hist_median, extrap_df, save_path="snowpack_forecast.png")


if __name__ == "__main__":
    main()
