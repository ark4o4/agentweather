"""Exploratory data analysis for the six forecast metrics.

    python -m analysis.eda --csv data/backfill.csv

Writes figures to report/figures/, tables to report/*.csv and an auto-generated
report/eda_findings.md. Every number in the findings is computed from the data,
nothing is typed in by hand.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LOCAL_TZ = "America/New_York"
METRICS = {
    "temperature_c": "Temperature (°C)",
    "humidity_pct": "Humidity (%)",
    "precipitation_mm": "Precipitation (mm/h)",
    "rain_probability": "Rain probability (%)",
    "aqi": "US AQI",
    "uv_index": "UV index",
    "wind_speed_kmh": "Wind speed (km/h)",
}
CORR_COLS = list(METRICS) + ["pm2_5", "ozone", "heat_index_c"]
AQI_BINS = [-1, 50, 100, 150, 200, 300, 1000]
AQI_LABELS = ["Good", "Moderate", "Unhealthy (sensitive)", "Unhealthy", "Very unhealthy", "Hazardous"]
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
CITY_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


def load_features(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values(["city", "timestamp"]).reset_index(drop=True)


def _local(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["local_time"] = out["timestamp"].dt.tz_convert(LOCAL_TZ)
    out["local_hour"] = out["local_time"].dt.hour
    out["local_month"] = out["local_time"].dt.month
    return out


def _colors(df: pd.DataFrame) -> dict:
    return {c: CITY_COLORS[i % len(CITY_COLORS)] for i, c in enumerate(sorted(df["city"].unique()))}


def _save(fig, outdir: Path, name: str) -> str:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# ---------------------------------------------------------------- tables
def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for city, g in df.groupby("city"):
        for col in METRICS:
            s = g[col].dropna()
            rows.append({"city": city, "metric": col, "count": len(s), "mean": s.mean(),
                         "std": s.std(), "min": s.min(), "p5": s.quantile(.05),
                         "median": s.median(), "p95": s.quantile(.95), "max": s.max(),
                         "pct_zero": float((s == 0).mean() * 100)})
    return pd.DataFrame(rows).round(2)


def autocorrelation_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for city, g in df.groupby("city"):
        g = g.sort_values("timestamp")
        for col in METRICS:
            s = g[col]
            rows.append({"city": city, "metric": col, "autocorr_1h": s.autocorr(1),
                         "autocorr_24h": s.autocorr(24)})
    return pd.DataFrame(rows).round(3)


def baseline_table(df: pd.DataFrame) -> pd.DataFrame:
    """Naive baseline for a 24h-ahead forecast = the value 24h before the target time,
    which is the current observation. This is the bar every model has to beat."""
    pairs = {**{m: m for m in METRICS}, "wind_dir_sin": "wind_dir_sin", "wind_dir_cos": "wind_dir_cos"}
    rows = []
    for city, g in df.groupby("city"):
        for col in pairs:
            tgt = f"target_{col}"
            if col not in g or tgt not in g:
                continue
            d = g[[col, tgt]].dropna()
            err = d[tgt] - d[col]
            sst = ((d[tgt] - d[tgt].mean()) ** 2).sum()
            rows.append({"city": city, "metric": col, "n": len(d),
                         "naive_rmse": float(np.sqrt((err ** 2).mean())),
                         "naive_mae": float(err.abs().mean()),
                         "naive_r2": float(1 - (err ** 2).sum() / sst) if sst else np.nan})
    return pd.DataFrame(rows).round(3)


def aqi_category_table(df: pd.DataFrame) -> pd.DataFrame:
    cat = pd.cut(df["aqi"], AQI_BINS, labels=AQI_LABELS)
    t = pd.crosstab(df["city"], cat, normalize="index") * 100
    return t.reindex(columns=AQI_LABELS, fill_value=0).round(1)


def monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    d = _local(df)
    return d.groupby(["city", "local_month"])[list(METRICS)].mean().round(2).reset_index()


def correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in CORR_COLS if c in df.columns]
    return df[cols].corr().round(2)


# ---------------------------------------------------------------- figures
def plot_distributions(df, outdir) -> str:
    colors = _colors(df)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")
    for ax, (col, label) in zip(axes.ravel(), METRICS.items()):
        hi = df[col].quantile(.995)
        for city, g in df.groupby("city"):
            ax.hist(g[col].clip(upper=hi), bins=40, alpha=.5, label=city, color=colors[city], density=True)
        ax.set_title(label)
        ax.set_yscale("log") if col == "precipitation_mm" else None
    axes.ravel()[0].legend()
    axes.ravel()[-1].axis("off")
    fig.suptitle("Distributions by city (top 0.5% clipped; precipitation on log scale)")
    return _save(fig, Path(outdir), "eda_distributions.png")


def plot_diurnal(df, outdir) -> str:
    d, colors = _local(df), _colors(df)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")
    for ax, (col, label) in zip(axes.ravel(), METRICS.items()):
        for city, g in d.groupby("city"):
            ax.plot(g.groupby("local_hour")[col].mean(), label=city, color=colors[city])
        ax.set_title(label)
        ax.set_xlabel("hour of day (local)")
    axes.ravel()[0].legend()
    axes.ravel()[-1].axis("off")
    fig.suptitle("Average daily cycle (local time)")
    return _save(fig, Path(outdir), "eda_diurnal.png")


def plot_monthly(df, outdir) -> str:
    d, colors = _local(df), _colors(df)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")
    for ax, (col, label) in zip(axes.ravel(), METRICS.items()):
        for city, g in d.groupby("city"):
            ax.plot(g.groupby("local_month")[col].mean(), marker="o", label=city, color=colors[city])
        ax.set_title(label)
        ax.set_xlabel("month")
        ax.set_xticks(range(1, 13))
    axes.ravel()[0].legend()
    axes.ravel()[-1].axis("off")
    fig.suptitle("Seasonal pattern: monthly means")
    return _save(fig, Path(outdir), "eda_monthly.png")


def plot_daily_series(df, outdir) -> str:
    colors = _colors(df)
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(14, 2.6 * len(METRICS)), sharex=True, layout="constrained")
    for ax, (col, label) in zip(axes, METRICS.items()):
        for city, g in df.groupby("city"):
            daily = g.set_index("timestamp")[col].resample("D").mean()
            ax.plot(daily.index, daily.values, label=city, color=colors[city], lw=1)
        ax.set_ylabel(label, fontsize=8)
    axes[0].legend(ncol=3, loc="upper right")
    fig.suptitle("Daily mean over the full period")
    return _save(fig, Path(outdir), "eda_daily_series.png")


def plot_correlation(df, outdir) -> str:
    corr = correlation_table(df)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=.8)
    ax.set_title("Correlation between metrics (all cities)")
    return _save(fig, Path(outdir), "eda_correlation.png")


def plot_wind_rose(df, outdir) -> str:
    cities = sorted(df["city"].unique())
    fig, axes = plt.subplots(1, len(cities), figsize=(5 * len(cities), 5), subplot_kw={"projection": "polar"}, layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, city in zip(axes, cities):
        g = df[df["city"] == city]
        counts, edges = np.histogram(g["wind_direction_deg"].dropna() % 360, bins=np.arange(-11.25, 360, 22.5))
        ax.bar(np.deg2rad(edges[:-1] + 11.25), counts, width=np.deg2rad(22.5), color="#1f77b4", alpha=.8)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_title(city)
    fig.suptitle("Wind direction (where the wind comes from)")
    return _save(fig, Path(outdir), "eda_wind_rose.png")


def plot_aqi_categories(df, outdir) -> str:
    t = aqi_category_table(df)
    fig, ax = plt.subplots(figsize=(8, 4))
    t.plot(kind="barh", stacked=True, ax=ax, colormap="RdYlGn_r")
    ax.set_xlabel("% of hours")
    ax.set_title("Air-quality categories by city")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, .5))
    return _save(fig, Path(outdir), "eda_aqi_categories.png")


# ---------------------------------------------------------------- findings
def _dominant_direction(s: pd.Series) -> str:
    idx = ((s.dropna() % 360 + 22.5) // 45 % 8).astype(int)
    return COMPASS[int(idx.mode().iloc[0])]


def findings_markdown(df: pd.DataFrame) -> str:
    d = _local(df)
    summ, ac, base = summary_table(df), autocorrelation_table(df), baseline_table(df)
    aqi_cat = aqi_category_table(df)
    cities = sorted(df["city"].unique())
    L = []
    add = L.append
    add("# EDA findings (auto-generated from the data)\n")
    add(f"**Coverage:** {len(df):,} hourly rows, {len(cities)} cities ({', '.join(cities)}), "
        f"{df['timestamp'].min():%Y-%m-%d} to {df['timestamp'].max():%Y-%m-%d} (UTC). "
        f"Imputed rows: {int(df['is_imputed'].sum()) if 'is_imputed' in df else 'n/a'}.\n")

    add("## Temperature, humidity, wind (mean ± std)\n")
    add("| City | Temperature (°C) | Humidity (%) | Wind (km/h) | Dominant wind from |")
    add("|---|---|---|---|---|")
    for c in cities:
        g = df[df["city"] == c]
        add(f"| {c} | {g.temperature_c.mean():.1f} ± {g.temperature_c.std():.1f} | "
            f"{g.humidity_pct.mean():.0f} ± {g.humidity_pct.std():.0f} | "
            f"{g.wind_speed_kmh.mean():.1f} ± {g.wind_speed_kmh.std():.1f} | "
            f"{_dominant_direction(g.wind_direction_deg)} |")

    add("\n## Daily and seasonal rhythm\n")
    for c in cities:
        g = d[d["city"] == c]
        hot_h = g.groupby("local_hour").temperature_c.mean().idxmax()
        uv_h = g.groupby("local_hour").uv_index.mean().idxmax()
        hot_m = g.groupby("local_month").temperature_c.mean().idxmax()
        cold_m = g.groupby("local_month").temperature_c.mean().idxmin()
        wet_m = g.groupby("local_month").precipitation_mm.sum().idxmax()
        add(f"- **{c}:** temperature peaks around {hot_h}:00 local, UV around {uv_h}:00; "
            f"warmest month {hot_m}, coolest month {cold_m}, wettest month {wet_m} (month numbers).")

    add("\n## Rain\n")
    add("| City | Hours with measurable rain (>0.1 mm) | Mean rain probability (%) | Max hourly rain (mm) |")
    add("|---|---|---|---|")
    for c in cities:
        g = df[df["city"] == c]
        add(f"| {c} | {(g.precipitation_mm > 0.1).mean() * 100:.1f}% | {g.rain_probability.mean():.1f} | "
            f"{g.precipitation_mm.max():.1f} |")
    add("\nPrecipitation is zero-inflated and heavy-tailed, so errors on it will be dominated by rare events. "
        "RMSE alone understates that, which is why MAE and the rain-probability output are reported separately.")

    add("\n## Air quality (share of hours per US AQI category, %)\n")
    add("| City | " + " | ".join(aqi_cat.columns) + " |")
    add("|---|" + "---|" * len(aqi_cat.columns))
    for c in aqi_cat.index:
        add(f"| {c} | " + " | ".join(f"{v:.1f}" for v in aqi_cat.loc[c]) + " |")
    add(f"\nUV index is 8 or higher in {(df.uv_index >= 8).mean() * 100:.1f}% of all hours.")

    add("\n## Strongest relationships (|r|, all cities)\n")
    corr = correlation_table(df)
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr.index) for b in corr.columns[i + 1:]]
    for a, b, r in sorted(pairs, key=lambda x: -abs(x[2]))[:6]:
        add(f"- {a} vs {b}: r = {r:+.2f}")

    add("\n## How hard is a 24-hour forecast? (naive baseline)\n")
    add("The naive baseline predicts that conditions 24 h from now equal conditions now. "
        "Every trained model must beat these numbers.\n")
    add("| Metric | Autocorrelation at 24 h | Naive RMSE | Naive MAE | Naive R² |")
    add("|---|---|---|---|---|")
    for m in list(METRICS) + ["wind_dir_sin", "wind_dir_cos"]:
        b = base[base.metric == m]
        a = ac[ac.metric == m]
        if len(b):
            add(f"| {m} | {a.autocorr_24h.mean():.2f} | {b.naive_rmse.mean():.2f} | "
                f"{b.naive_mae.mean():.2f} | {b.naive_r2.mean():.2f} |")
    add("\nA high 24 h autocorrelation means the daily cycle already explains much of the signal "
        "(hard baseline). A low one (typically rain and wind) means there is more room for models to improve.")
    return "\n".join(L) + "\n"


def run_all(df: pd.DataFrame, fig_dir="report/figures", table_dir="report") -> dict:
    fig_dir, table_dir = Path(fig_dir), Path(table_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    figs = [plot_distributions(df, fig_dir), plot_diurnal(df, fig_dir), plot_monthly(df, fig_dir),
            plot_daily_series(df, fig_dir), plot_correlation(df, fig_dir),
            plot_wind_rose(df, fig_dir), plot_aqi_categories(df, fig_dir)]
    tables = {"eda_summary": summary_table(df), "eda_autocorrelation": autocorrelation_table(df),
              "eda_naive_baseline": baseline_table(df), "eda_aqi_categories": aqi_category_table(df),
              "eda_monthly_means": monthly_table(df), "eda_correlation": correlation_table(df)}
    for name, t in tables.items():
        t.to_csv(table_dir / f"{name}.csv")
    md = findings_markdown(df)
    (table_dir / "eda_findings.md").write_text(md, encoding="utf-8")
    return {"figures": figs, "tables": tables, "findings": md}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/backfill.csv")
    args = p.parse_args()
    out = run_all(load_features(args.csv))
    print(out["findings"])
    print("Figures:", *out["figures"], sep="\n  ")


if __name__ == "__main__":
    main()
