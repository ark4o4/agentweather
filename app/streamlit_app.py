"""AgentWeather dashboard.     streamlit run app/streamlit_app.py

Reads only the files the pipeline commits (state/ and report/), so it needs no API keys."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from agents.curve import aqi_category, compass, prevailing_wind_deg  # noqa: E402
from app import data as D  # noqa: E402

BLUE, RED, GRAY, INK, GRID = "#257de0", "#ec4647", "#8a8a8a", "#666666", "#e7e7e7"
LEVEL_ICON = {"advisory": "🟡", "warning": "🟠", "danger": "🔴"}
TIME = "%a %d %b, %H:%M"

st.set_page_config(page_title="AgentWeather Florida", page_icon="🌤️", layout="wide")


@st.cache_data(ttl=300)
def load():
    return D.load_state()


def local(ts):
    return ts.dt.tz_convert(D.LOCAL_TZ) if isinstance(ts, pd.Series) else ts.tz_convert(D.LOCAL_TZ)


def style(fig: go.Figure, title: str, unit: str = "", height: int = 230, legend: bool = False) -> go.Figure:
    fig.update_layout(title=dict(text=f"{title} ({unit})" if unit else title, font=dict(size=14, color="#191919"), x=0, xanchor="left"),
                      height=height, margin=dict(l=8, r=8, t=40 if not legend else 64, b=8), showlegend=legend,
                      hovermode="x unified", plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
                      font=dict(color=INK, size=12), bargap=0.35,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2", automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False})


def table(df: pd.DataFrame, **kw):
    st.dataframe(df, hide_index=True, **kw)


def alert_rows(al: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"First seen": local(al["first_seen"]).dt.strftime(TIME), "City": al["city"],
                         "Hazard": al["hazard"].str.replace("_", " "), "Level": al["level"],
                         "Peak value": al["peak_value"].round(1)})


state = load()
as_of = D.as_of(state)
st.title("AgentWeather Florida")
if as_of is None:
    st.info("No forecasts yet. They appear here after the first hourly run saves its results in `state/`.")
else:
    age = (pd.Timestamp.now(tz="UTC") - as_of).total_seconds() / 3600
    st.caption(f"Forecasts use weather up to {local(as_of):{TIME}} (Florida time). All times are Florida time.")
    if age > 12:
        st.warning(f"The newest data is {age:.0f} hours old, so part of this forecast is already in the past.")

tabs = st.tabs(["Forecast", "Alerts and report", "Accuracy", "Agent activity", "Drift", "Models", "Data"])

# ------------------------------------------------------------------ forecast
with tabs[0]:
    if as_of is not None:
        cities = sorted(state["forecast_ledger"]["city"].unique())
        city = st.selectbox("City", cities, width=240)
        curve, obs = D.next_24h(state, city), D.recent_observations(state, city)
        active = state["alerts"]
        active = active[D.is_true(active["active"]) & (active["city"] == city)] if len(active) else active
        for _, a in active.iterrows():
            st.warning(f"{LEVEL_ICON.get(a['level'], '')} **{a['level'].capitalize()}: "
                       f"{a['hazard'].replace('_', ' ')}** around {local(a['peak_time']):{TIME}}. "
                       "Advice is under *Alerts and report*.")
        if curve.empty:
            st.info("No forecast for this city yet.")
        else:
            c = st.columns(6)
            c[0].metric("Temperature", f"{curve.temperature_c.min():.0f} to {curve.temperature_c.max():.0f} °C")
            c[1].metric("Chance of rain", f"{curve.rain_probability.max():.0f}%", f"{curve.precipitation_mm.sum():.1f} mm in total",
                        delta_color="off", delta_arrow="off")
            c[2].metric("Air quality", f"{curve.aqi.max():.0f} AQI", aqi_category(curve.aqi.max()), delta_color="off", delta_arrow="off")
            c[3].metric("Wind", f"{curve.wind_speed_kmh.max():.0f} km/h", f"mostly from {compass(prevailing_wind_deg(curve))}",
                        delta_color="off", delta_arrow="off")
            c[4].metric("Humidity", f"{curve.humidity_pct.mean():.0f}%")
            c[5].metric("UV index", f"{curve.uv_index.max():.0f}")
            st.caption("Highest values in the 24 hours after the last update (humidity is the average).")

            left, right = st.columns(2)
            for i, (col, (title, unit)) in enumerate(D.METRICS.items()):
                fig = go.Figure()
                if len(obs):
                    fig.add_scatter(x=local(obs["timestamp"]), y=obs[col], name="Observed", line=dict(color=GRAY, width=2))
                fig.add_scatter(x=curve.index.tz_convert(D.LOCAL_TZ), y=curve[col], name="Forecast",
                                line=dict(color=BLUE, width=2))
                fig.update_traces(hovertemplate="%{y:.1f}")
                if curve[col].max() <= 0 and (obs.empty or obs[col].max() <= 0):
                    fig.update_yaxes(range=[0, 1])              # a dry day is a line at zero, not a -1 to 1 axis
                with (left, right)[i % 2]:
                    show(style(fig, title, unit, legend=True), f"fc_{col}")
            with right.expander("Forecast as a table"):
                t = curve[list(D.METRICS)].round(1).rename(columns={k: f"{v[0]} ({v[1]})" for k, v in D.METRICS.items()})
                t.insert(0, "Time", curve.index.tz_convert(D.LOCAL_TZ).strftime(TIME))
                t["Wind from"] = [compass(d) for d in curve["wind_direction_deg"]]
                table(t)

# ------------------------------------------------------------------ alerts + report
with tabs[1]:
    left, right = st.columns(2)
    with left:
        st.subheader("Weather report")
        rep = state["reports"]
        if rep.empty:
            st.info("No report has been written yet.")
        else:
            r = rep.sort_values("created_at").iloc[-1]
            by = "the language model" if r["text_source"] == "llm" else "the backup template (the language model was unavailable)"
            st.caption(f"{local(r['created_at']):{TIME}}, written by {by}")
            st.text(r["text"])
    with right:
        st.subheader("Active alerts")
        al = state["alerts"]
        on = al[D.is_true(al["active"])] if len(al) else al
        if on.empty:
            st.success("No active alerts.")
        for _, a in on.iterrows():
            with st.container(border=True):
                st.markdown(f"{LEVEL_ICON.get(a['level'], '')} **{a['city']}: {a['hazard'].replace('_', ' ')}** ({a['level']})")
                st.text(a["text"])
        if len(al) > len(on):
            with st.expander(f"Past alerts ({len(al) - len(on)})"):
                old = al[~D.is_true(al["active"])].sort_values("first_seen", ascending=False)
                table(alert_rows(old))

    quality = D.alert_quality()
    if quality is not None:
        st.subheader("How reliable are the alerts?")
        q = quality[(quality[["hits", "misses", "false_alarms"]].sum(axis=1) > 0) | (quality["hazard"] == "all")]
        days = int(quality[["hits", "misses", "false_alarms", "quiet_days"]].iloc[0].sum())
        st.caption(f"The same rules on {days} past city-days ({quality['first_day'].iloc[0]} to {quality['last_day'].iloc[0]}) "
                   "that the models were not trained on. Hazards that neither happened nor were forecast are left out.")
        table(pd.DataFrame({"Hazard": q["hazard"].str.replace("_", " ").str.capitalize(), "Correct alerts": q["hits"],
                            "Missed": q["misses"], "False alarms": q["false_alarms"]}))

# ------------------------------------------------------------------ accuracy
with tabs[2]:
    st.subheader("Were the forecasts right?")
    scored = D.scored_forecasts(state)
    acc = D.accuracy_table(scored)
    if acc.empty:
        st.info("Nothing to check yet. A forecast can be scored 24 hours after it was made.")
    else:
        st.caption("Every past forecast is compared with what really happened. The naive forecast says tomorrow will be "
                   "the same as today.")
        table(acc, column_config={k: st.column_config.NumberColumn(format="%.2f") for k in ("Our error (RMSE)", "Naive error (RMSE)")})
        a, b, _ = st.columns([1, 1, 2])
        ccity = a.selectbox("City", sorted(scored["city"].unique()), key="acc_city")
        metric = b.selectbox("Metric", list(D.METRICS), format_func=D.nice, key="acc_metric")
        d = scored[(scored["city"] == ccity) & (scored["target"] == metric)]
        fig = go.Figure()
        fig.add_scatter(x=local(d["forecast_for"]), y=d["actual"], name="What happened", line=dict(color=GRAY, width=2))
        fig.add_scatter(x=local(d["forecast_for"]), y=d["value"], name="Forecast made 24 h earlier", line=dict(color=BLUE, width=2))
        fig.update_traces(hovertemplate="%{y:.1f}")
        show(style(fig, *D.METRICS[metric], height=320, legend=True), "acc")

# ------------------------------------------------------------------ agents
with tabs[3]:
    runs, calls, fails = state["runs"], state["llm_calls"], state["failures"]
    if runs.empty:
        st.info("The agents have not run yet.")
    else:
        runs = runs.sort_values("started", ascending=False)
        c = st.columns(4)
        c[0].metric("Agent runs", len(runs))
        c[1].metric("Runs without a crash", f"{(runs['status'] == 'ok').mean() * 100:.0f}%")
        c[2].metric("Language model calls", int((calls["status"] == "ok").sum()), "successful", delta_color="off", delta_arrow="off")
        c[3].metric("Failures handled", len(fails))
        st.subheader("Alerts")
        al = state["alerts"]
        if al.empty:
            st.success("The Alert Agent has checked every run. No forecast has reached a hazard limit so far.")
        else:
            al = al.sort_values("first_seen", ascending=False)
            t = alert_rows(al)
            t.insert(0, "Status", ["Active" if x else "Ended" for x in D.is_true(al["active"])])
            t["Written by"] = al["text_source"].map({"llm": "Language model", "template": "Backup template"})
            table(t)
        st.subheader("What the agents decided")
        pick = st.selectbox("Run", runs["run_id"], width=360,
                            format_func=lambda r: f"{local(runs.set_index('run_id').loc[r, 'started']):{TIME}}")
        dec = state["decisions"]
        dec = dec[dec["run_id"] == pick]
        table(pd.DataFrame({"Step": dec["node"].map(lambda n: n.replace("_", " ").capitalize()),
                            "Decision": dec["decision"], "Why": dec["detail"]}))
        rc = calls[calls["run_id"] == pick]
        for _, k in rc.iterrows():
            with st.expander(f"Language model call: {k['agent']} agent, {k['status']}, {k['latency_ms']:.0f} ms"):
                st.caption(f"Model: {k['model']}")
                st.markdown("**Prompt**")
                st.code(k["prompt"], language=None, wrap_lines=True)
                st.markdown("**Answer**" if pd.notna(k["response"]) else "**Error**")
                st.code(str(k["response"] if pd.notna(k["response"]) else k["error"]), language=None, wrap_lines=True)
    st.subheader("Failures and how they were handled")
    if fails.empty:
        st.success("No failures logged.")
    else:
        f = fails.sort_values("ts", ascending=False)
        table(pd.DataFrame({"Time": local(f["ts"]).dt.strftime(TIME), "Agent": f["agent"], "Part": f["component"],
                            "Error": f["error"], "What the pipeline did": f["recovery"]}))

# ------------------------------------------------------------------ drift
with tabs[4]:
    drift = D.latest_drift(state)
    st.subheader("Has the weather or the model changed?")
    if drift.empty:
        st.info("No drift scores yet. They start after the next training run stores its reference data.")
    for kind, title, note in (
            ("data", "Weather compared with the training data", "A score above its limit means these days are more unusual than "
             "99% of similar periods in the training data. Three or more trigger retraining."),
            ("model", "Recent forecast error", "The limit is the naive forecast's error, kept between 1 and 1.5 times the "
             "model's normal error, because calm weather makes the naive forecast almost perfect. Three or more above "
             "their limit trigger retraining.")):
        d = drift[drift["kind"] == kind] if len(drift) else drift
        if len(d):
            st.markdown(f"**{title}**")
            st.caption(note)
            table(pd.DataFrame({"Measure": d["name"].map(D.nice), "Score": d["score"], "Limit": d["threshold"],
                                "Status": ["⚠️ Above limit" if x else "✅ Normal" for x in D.is_true(d["drifted"])]}),
                  column_config={k: st.column_config.NumberColumn(format="%.2f") for k in ("Score", "Limit")})
    ev = D.retraining_events(state)
    st.subheader("Retraining requests")
    if ev.empty:
        st.caption("None so far.")
    else:
        what = {"retrain_dispatched": "Sent to GitHub", "retrain_dry_run": "Test run, not sent", "retrain_failed": "Failed to send"}
        table(pd.DataFrame({"Time": local(ev["ts"]).dt.strftime(TIME), "Result": ev["action"].map(lambda a: what.get(a, a)),
                            "Team alert": ev["team_alert"].map({"team_alert_sent": "GitHub issue", "team_alert_failed": "Failed",
                                                                "team_alert_dry_run": "Test run, not sent"}).fillna("None"),
                            "Simulated": ["Yes" if x else "No" for x in D.is_true(ev["simulated"])], "Reason": ev["detail"]}))

# ------------------------------------------------------------------ models
with tabs[5]:
    cmp_path, imp_path = D.REPORT_DIR / "model_comparison.csv", D.REPORT_DIR / "rf_feature_importance.csv"
    st.subheader("Which model is best?")
    if not cmp_path.exists():
        st.info("The comparison appears here after the next training run saves its report.")
    else:
        m = pd.read_csv(cmp_path)
        m = m[m["model"] != "baseline"]
        st.caption("Error compared with the naive forecast on data the models never saw. Below 1.00 is better than naive; "
                   "the lowest value in each row is that metric's best model.")
        w = m.pivot(index="target", columns="model", values="rmse_ratio").reindex(D.TARGET_BASE)
        w.loc["Average"] = w.mean()
        w.index = [i if i == "Average" else D.nice(i) for i in w.index]
        w = w.rename(columns=D.MODEL_NAMES).rename_axis(None, axis=1)
        st.dataframe(w.style.format("{:.2f}").highlight_min(axis=1, props="background-color:#cce3fd;font-weight:600"))
        with st.expander("All scores: RMSE, MAE and R²"):
            a = pd.read_csv(cmp_path)
            a["Metric"], a["Model"] = a["target"].map(D.nice), a["model"].map(lambda n: D.MODEL_NAMES.get(n, n))
            table(a.rename(columns={"rmse": "RMSE", "mae": "MAE", "r2": "R²"})[["Metric", "Model", "RMSE", "MAE", "R²"]].sort_values(
                ["Metric", "RMSE"]), column_config={k: st.column_config.NumberColumn(format="%.2f") for k in ("RMSE", "MAE", "R²")})
    ex = D.explanations()
    if ex is not None:
        st.subheader("Why did it forecast this?")
        a, b, _ = st.columns([1, 1, 2])
        ecity = a.selectbox("City", sorted(ex["shap_newest"]["city"].unique()), key="ex_city")
        emetric = b.selectbox("Metric", list(D.METRICS), format_func=D.nice, key="ex_metric")
        unit = D.METRICS[emetric][1]
        near = ex["shap_newest"].query("city == @ecity and target == @emetric")
        first = near.iloc[0]
        used = D.MODEL_NAMES[first["model"]]
        note = "" if first["model"] == first["champion"] else (
            f" The best model for this metric is {D.MODEL_NAMES[first['champion']]}, which these methods can't explain "
            f"here, so this is {used} instead.")
        when = local(pd.Timestamp(first["origin_time"]) + pd.Timedelta(hours=24))
        st.markdown(f"{used} forecast **{first['forecast']:.1f} {unit}** for {when:{TIME}}. "
                    f"Its typical forecast is {first['typical']:.1f} {unit}.{note}")
        left, right = st.columns(2)
        top = near.head(8)[::-1]
        fig = go.Figure(go.Bar(x=top["effect"], y=top["input"], orientation="h", text=[f"{v:+.2f}" for v in top["effect"]],
                               textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:+.2f}<extra></extra>",
                               marker=dict(color=[BLUE if v >= 0 else RED for v in top["effect"]], cornerradius=4)))
        fig = style(fig, "SHAP: what pushed this forecast up or down", unit, height=340)
        span = max(top["effect"].abs().max(), 1e-6)
        fig.update_xaxes(range=[min(top["effect"].min(), 0) - 0.25 * span, max(top["effect"].max(), 0) + 0.25 * span])
        fig.update_layout(hovermode="closest")
        with left:
            show(fig, "shap_one")
        with right:
            lm = ex["lime_newest"].query("city == @ecity and target == @emetric")
            st.markdown("**LIME: a second opinion on the same forecast**")
            table(pd.DataFrame({"Because": lm["rule"], f"Effect ({unit})": lm["effect"]}),
                  column_config={f"Effect ({unit})": st.column_config.NumberColumn(format="%+.2f")})
            st.caption(f"LIME fits a simple formula around this one forecast. The formula explains "
                       f"{max(lm['fit_r2'].iloc[0], 0) * 100:.0f}% of the model's behaviour nearby, so a low number means "
                       "treat it with care.")
        ov = ex["shap_importance"].query("target == @emetric").head(8)[::-1]
        fig = go.Figure(go.Bar(x=ov["mean_abs_shap"], y=ov["input"], orientation="h", hovertemplate="%{x:.2f}<extra></extra>",
                               marker=dict(color=BLUE, cornerradius=4)))
        fig = style(fig, f"{D.nice(emetric)}: what matters most overall (average SHAP effect)", unit, height=320)
        fig.update_layout(hovermode="closest")
        show(fig, "shap_all")
    elif imp_path.exists():
        imp = pd.read_csv(imp_path, index_col=0)["importance"].head(12)[::-1]
        fig = go.Figure(go.Bar(x=imp.values, y=[str(i).replace("_", " ") for i in imp.index], orientation="h",
                               marker=dict(color=BLUE, cornerradius=4), hovertemplate="%{x:.3f}<extra></extra>"))
        fig = style(fig, "What the Random Forest relies on most (share of importance)", height=380)
        fig.update_layout(hovermode="closest")
        show(fig, "imp")

# ------------------------------------------------------------------ data
with tabs[6]:
    st.subheader("A year of Florida weather")
    figs = {"eda_daily_series.png": "Daily averages", "eda_diurnal.png": "Typical day", "eda_monthly.png": "By month",
            "eda_distributions.png": "Distributions", "eda_correlation.png": "How the measurements relate",
            "eda_aqi_categories.png": "Air quality categories", "eda_wind_rose.png": "Wind directions"}
    found = [(D.REPORT_DIR / "figures" / f, t) for f, t in figs.items() if (D.REPORT_DIR / "figures" / f).exists()]
    if not found:
        st.info("Run `python -m analysis.eda` to create the charts.")
    cols = st.columns(2)
    for i, (p, t) in enumerate(found):
        cols[i % 2].image(str(p), caption=t)
    md = D.REPORT_DIR / "eda_findings.md"
    if md.exists():
        with st.expander("Written findings"):
            st.markdown(md.read_text(encoding="utf-8"))
