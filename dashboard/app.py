"""CapacityIQ dashboard (Module 7).

Run from the project root:
    .venv\\Scripts\\python.exe -m streamlit run dashboard/app.py
Optional backend (the dashboard falls back to direct calls if it is not running):
    .venv\\Scripts\\python.exe -m uvicorn api.main:app --reload
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

# Reference palette: validated categorical slots + fixed status colors.
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e7e6e2"
GOOD, WARN, CRIT = "#0ca30c", "#fab219", "#d03b3b"
NAVY = "#0f2742"

st.set_page_config(page_title="CapacityIQ", page_icon="🏥", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea {{
    font-family: 'Inter', 'Segoe UI', sans-serif;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px; }}
section[data-testid="stSidebar"] {{ background: #ffffff; border-right: 1px solid {GRID}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}

/* header bar */
.ciq-header {{
    background: linear-gradient(120deg, {NAVY} 0%, #1b4c7f 100%);
    border-radius: 16px; padding: 18px 26px; color: #fff;
    display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 12px; margin-bottom: 14px;
}}
.ciq-header h1 {{ color: #fff; font-size: 1.55rem; font-weight: 700; margin: 0; padding: 0; }}
.ciq-header .sub {{ color: #c9d6e6; font-size: 0.86rem; margin-top: 3px; }}
.ciq-pill {{
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px;
    border-radius: 999px; font-size: 0.8rem; font-weight: 600; margin-left: 6px;
    background: rgba(255,255,255,0.14); color: #fff; white-space: nowrap;
}}
.ciq-pill.surge {{ background: {ORANGE}; }}
.ciq-pill.online {{ background: rgba(12,163,12,0.85); }}
.ciq-dot {{ width: 8px; height: 8px; border-radius: 50%; background: currentColor; display: inline-block; }}

/* KPI cards */
.kpi {{
    background: #fff; border: 1px solid {GRID}; border-left: 6px solid var(--c);
    border-radius: 14px; padding: 14px 18px; height: 100%;
    box-shadow: 0 1px 2px rgba(16,24,40,0.04);
}}
.kpi .top {{ display: flex; justify-content: space-between; align-items: center; }}
.kpi .label {{ color: {MUTED}; font-size: 0.85rem; font-weight: 500; }}
.kpi .icon {{ font-family: 'Material Symbols Rounded'; font-size: 20px; color: var(--c);
             background: color-mix(in srgb, var(--c) 13%, white); border-radius: 10px;
             width: 34px; height: 34px; display: inline-flex; align-items: center;
             justify-content: center; }}
.kpi .value {{ font-size: 2.1rem; font-weight: 700; color: {INK}; line-height: 1.15; margin-top: 6px; }}
.kpi .foot {{ display: flex; justify-content: space-between; align-items: center; margin-top: 6px;
             font-size: 0.8rem; color: {MUTED}; gap: 8px; }}
.kpi .status {{ font-weight: 700; color: var(--c); white-space: nowrap; }}

/* alert chips */
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 6px 0; }}
.chip {{ display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px;
        border-radius: 999px; font-size: 0.84rem; font-weight: 500; border: 1px solid; }}
.chip.crit {{ background: #fdecec; color: #9b1c1c; border-color: #f5c2c2; }}
.chip.warn {{ background: #fff6e0; color: #7a5200; border-color: #f7dc9a; }}
.chip.ok {{ background: #e8f6e8; color: #0b6b0b; border-color: #bfe5bf; }}

/* panels (panel()) */
[class*="st-key-panel_"] {{
    background: #fff; border-radius: 14px !important; border-color: {GRID} !important;
    box-shadow: 0 1px 2px rgba(16,24,40,0.04);
}}
.mi {{ font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal;
      line-height: 1; vertical-align: middle; font-size: 18px; }}
.panel-title {{ font-weight: 600; font-size: 0.98rem; color: {INK}; margin-bottom: 0; }}
.panel-sub {{ color: {MUTED}; font-size: 0.8rem; margin-top: 1px; }}
.side-h {{ font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; color: {MUTED};
          text-transform: uppercase; margin: 14px 0 2px 0; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 500; padding: 8px 14px; }}
</style>""", unsafe_allow_html=True)


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


_panel_n = [0]


def panel():
    """A white bordered card (unique key -> CSS class st-key-panel_N)."""
    _panel_n[0] += 1
    return st.container(border=True, key=f"panel_{_panel_n[0]}")


def show(fig):
    st.plotly_chart(fig, config={"displayModeBar": False})


def panel_title(title, sub=None):
    st.markdown(f'<div class="panel-title">{title}</div>'
                + (f'<div class="panel-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


def kpi(col, label, value, foot, status, color, icon):
    col.markdown(f"""
    <div class="kpi" style="--c:{color}">
      <div class="top"><span class="label">{label}</span><span class="icon">{icon}</span></div>
      <div class="value">{value}</div>
      <div class="foot"><span>{foot}</span><span class="status">● {status}</span></div>
    </div>""", unsafe_allow_html=True)


def style(fig, height=300, y_title=None, legend=True):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=4, r=4, t=28, b=4),
        font=dict(color=INK, size=12, family="Inter, Segoe UI, sans-serif"),
        hovermode="x unified", showlegend=legend, bargap=0.35, barcornerradius=4,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    traceorder="normal", font=dict(size=12)),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=y_title)
    return fig


def tidy(df, names):
    return df[list(names)].rename(columns=names)


@st.cache_data(show_spinner=False)
def get_forecast(surge):
    return client.forecast(surge)


@st.cache_data(show_spinner=False)
def get_allocation(beds_t, surge):
    return client.allocation(dict(beds_t), surge)


@st.cache_data(show_spinner=False)
def get_staffing(staff_t, surge):
    return client.staffing(dict(staff_t), surge)


@st.cache_data(show_spinner=False)
def get_analytics():
    return client.analytics()


@st.cache_data(show_spinner=False)
def get_options():
    return client.admission_options()


@st.cache_data(show_spinner=False)
def get_importance():
    return client.importance()


# ================= SIDEBAR: planning inputs =================
with st.sidebar:
    st.markdown(f"<div style='font-size:1.35rem;font-weight:700;color:{NAVY}'>🏥 CapacityIQ</div>"
                f"<div style='color:{MUTED};font-size:0.85rem'>Planning controls</div>",
                unsafe_allow_html=True)

    st.markdown('<div class="side-h">What-if scenario</div>', unsafe_allow_html=True)
    surge = st.slider("Patient surge (%)", 0, 50, 0, 5,
                      help="Simulate more arrivals than forecast. 0 = baseline.")

    st.markdown('<div class="side-h">Beds available</div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    beds = {"General": b1.number_input("General", 0, 200, 15),
            "ICU": b2.number_input("ICU", 0, 50, 6),
            "Isolation": b3.number_input("Isolation", 0, 50, 0)}

    st.markdown('<div class="side-h">Nurses on shift</div>', unsafe_allow_html=True)
    n1, n2, n3 = st.columns(3)
    staff = {"Day (07-15)": n1.number_input("Day", 0, 100, 20, help="07:00-15:00"),
             "Evening (15-23)": n2.number_input("Evening", 0, 100, 16, help="15:00-23:00"),
             "Night (23-07)": n3.number_input("Night", 0, 100, 10, help="23:00-07:00")}

    st.divider()
    st.caption("Data: Iowa ED arrivals 2013–2018 · Yale ED triage (560k visits). "
               "Bed and staff numbers are planning assumptions. Decision support only: "
               "final decisions remain with hospital staff.")

beds_t, staff_t = tuple(beds.items()), tuple(staff.items())

with st.spinner("Computing plan…"):
    fc, fc0 = get_forecast(surge), get_forecast(0)
    alloc = get_allocation(beds_t, surge)
    stf = get_staffing(staff_t, surge)

util = pd.DataFrame(alloc["utilization"])
staff_rows = pd.DataFrame(stf["rows"])
scenarios = staff_rows["scenario"].unique().tolist()
current = staff_rows[staff_rows["scenario"] == scenarios[-1]]
short = current[current["status"] == "shortage"]
online = client.api_online()

# ================= HEADER BAR =================
scen_pill = ('<span class="ciq-pill">Baseline</span>' if surge == 0
             else f'<span class="ciq-pill surge">What-if: +{surge}% surge</span>')
api_pill = ('<span class="ciq-pill online"><span class="ciq-dot"></span>API online</span>' if online
            else '<span class="ciq-pill"><span class="ciq-dot"></span>Direct mode</span>')
st.markdown(f"""
<div class="ciq-header">
  <div>
    <h1>Emergency Department Operations</h1>
    <div class="sub">Forecast period {fc['forecast'][0]['date']} → {fc['forecast'][-1]['date']}
      · forecasting · admission · beds · staffing · explainability</div>
  </div>
  <div>{scen_pill}{api_pill}</div>
</div>""", unsafe_allow_html=True)

tabs = st.tabs([":material/dashboard: Overview", ":material/show_chart: Forecast",
                ":material/person_search: Admission", ":material/bed: Beds",
                ":material/groups: Staffing", ":material/bar_chart: Analytics",
                ":material/description: Briefing"])

# ================= OVERVIEW =================
with tabs[0]:
    icu = util[util["bed_type"] == "ICU"]
    icu_pct = float(icu["demand_vs_capacity_%"].iloc[0]) if len(icu) else 0.0
    diff = fc["expected_daily"] - fc0["expected_daily"]
    n_un = len(alloc["unassigned"])

    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Expected arrivals / day", fc["expected_daily"],
        f"+{diff} vs baseline" if diff else "14-day forecast average",
        "Surge" if diff else "Forecast", ORANGE if diff else BLUE, "trending_up")
    kpi(k2, "ICU demand vs capacity", f"{icu_pct:.0f}%" if len(icu) else "n/a",
        f"{int(icu['used'].iloc[0] + icu['unmet'].iloc[0])} need ICU · {int(icu['capacity'].iloc[0])} beds"
        if len(icu) else "no ICU beds set",
        "Critical" if icu_pct > 100 else ("High" if icu_pct > 85 else "OK"),
        CRIT if icu_pct > 100 else (WARN if icu_pct > 85 else GOOD), "bed")
    kpi(k3, "Admitted patients without a bed", n_un, f"of {alloc['patients']} admitted",
        "Critical" if n_un else "OK", CRIT if n_un else GOOD, "local_hospital")
    kpi(k4, "Shifts short of nurses", f"{len(short)} / {len(current)}",
        f"1:{stf['ratio']} nurse-patient ratio",
        "Short" if len(short) else "Covered", WARN if len(short) else GOOD, "groups")

    chips = []
    for u in alloc["utilization"]:
        if u["unmet"] > 0:
            chips.append(f'<span class="chip crit"><span class="mi">bed</span> {u["bed_type"]}: '
                         f'{plural(u["unmet"], "patient")} without a bed</span>')
    for r in short.itertuples():
        chips.append(f'<span class="chip warn"><span class="mi">groups</span> {r.shift.split(" ")[0]} shift short by '
                     f'{plural(-r.gap, "nurse")}</span>')
    if not chips:
        chips.append('<span class="chip ok"><span class="mi">check_circle</span> No bed or staffing shortages in this scenario</span>')
    st.markdown(f'<div class="chips">{"".join(chips)}</div>', unsafe_allow_html=True)

    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1, panel():
        panel_title("Patient arrivals", "Last 4 weeks observed, next 14 days forecast")
        h = pd.DataFrame(fc["history"]).tail(28)
        f = pd.DataFrame(fc["forecast"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h["date"], y=h["arrivals"], name="Observed",
                                 line=dict(color=MUTED, width=2),
                                 hovertemplate="%{y} arrivals<extra>Observed</extra>"))
        fig.add_trace(go.Scatter(x=list(f["date"]) + list(f["date"][::-1]),
                                 y=list(f["upper"]) + list(f["lower"][::-1]), fill="toself",
                                 fillcolor="rgba(42,120,214,0.14)", line=dict(width=0),
                                 hoverinfo="skip", name="Uncertainty"))
        fig.add_trace(go.Scatter(x=f["date"], y=f["yhat"], name="Forecast",
                                 line=dict(color=BLUE, width=2, dash="dash"),
                                 hovertemplate="%{y:.0f} arrivals<extra>Forecast</extra>"))
        show(style(fig, 270, "arrivals / day"))
    with c2, panel():
        panel_title("Bed demand", "Placed vs no bed, line = capacity")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=util["bed_type"], y=util["used"], name="Placed",
                             marker_color=BLUE, marker_line=dict(color="#fff", width=2)))
        fig.add_trace(go.Bar(x=util["bed_type"], y=util["unmet"], name="No bed",
                             marker_color=ORANGE, marker_line=dict(color="#fff", width=2)))
        fig.add_trace(go.Scatter(x=util["bed_type"], y=util["capacity"], name="Capacity",
                                 mode="markers", marker=dict(symbol="line-ew", size=60, color=INK,
                                                             line=dict(color=INK, width=3)),
                                 hovertemplate="capacity %{y}<extra></extra>"))
        fig.update_layout(barmode="stack")
        show(style(fig, 270, "patients"))

    c3, c4 = st.columns([1.5, 1], gap="medium")
    with c3, panel():
        panel_title("Nurses required vs available", f"{scenarios[-1]} · per shift")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=current["shift"], y=current["required_nurses"], name="Required",
                             marker_color=ORANGE))
        fig.add_trace(go.Bar(x=current["shift"], y=current["available_nurses"], name="Available",
                             marker_color=BLUE))
        fig.update_layout(barmode="group")
        show(style(fig, 250, "nurses"))
    with c4, panel():
        panel_title("What drives admissions", "Top factors overall (SHAP)")
        gi = pd.DataFrame(get_importance()).head(6).iloc[::-1]
        fig = go.Figure(go.Bar(x=gi["importance"], y=gi["feature"], orientation="h",
                               marker_color=BLUE, hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        show(style(fig, 250, None, legend=False).update_layout(hovermode="closest"))

# ================= FORECAST =================
with tabs[1]:
    m = fc["metrics"]
    a, b, c = st.columns(3)
    kpi(a, "Test MAE", f"{m['mae']:.1f}", "patients per day, average miss", "Accuracy", BLUE, "track_changes")
    kpi(b, "Test MAPE", f"{m['mape']:.1f}%", "average miss as a percentage", "Accuracy", BLUE, "percent")
    kpi(c, "Evaluated on", f"{m['test_days']} days", "chronological holdout", "Unseen data", BLUE, "calendar_month")
    st.write("")
    with panel():
        panel_title("Daily ED arrivals: observed vs forecast",
                    "Prophet (trend + weekly + yearly seasonality). The surge slider scales the forecast.")
        h, f = pd.DataFrame(fc["history"]), pd.DataFrame(fc["forecast"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h["date"], y=h["arrivals"], name="Observed",
                                 line=dict(color=MUTED, width=2),
                                 hovertemplate="%{y} arrivals<extra>Observed</extra>"))
        fig.add_trace(go.Scatter(x=list(f["date"]) + list(f["date"][::-1]),
                                 y=list(f["upper"]) + list(f["lower"][::-1]),
                                 fill="toself", fillcolor="rgba(42,120,214,0.15)", line=dict(width=0),
                                 hoverinfo="skip", name="Uncertainty range"))
        fig.add_trace(go.Scatter(x=f["date"], y=f["yhat"],
                                 name="Forecast" + (f" (+{surge}% surge)" if surge else ""),
                                 line=dict(color=BLUE, width=2, dash="dash"), mode="lines+markers",
                                 marker=dict(size=7),
                                 hovertemplate="%{y:.0f} arrivals<extra>Forecast</extra>"))
        show(style(fig, 420, "arrivals / day"))
    with st.expander("Forecast table"):
        st.dataframe(tidy(f, {"date": "Date", "yhat": "Forecast", "lower": "Lower", "upper": "Upper"}),
                     hide_index=True)

# ================= ADMISSION =================
with tabs[2]:
    opts = get_options()
    left, right = st.columns([1, 1.25], gap="large")
    with left, panel():
        panel_title("Patient at triage", "Information available when the patient arrives")
        with st.form("patient", border=False):
            c1, c2 = st.columns(2)
            age = c1.number_input("Age", 18, 108, 65)
            esi = c2.selectbox("ESI triage level", [1, 2, 3, 4, 5], index=2,
                               help="1 = most urgent, 5 = least urgent")
            gender = c1.selectbox("Gender", opts["gender"])
            mode = c2.selectbox("Arrival mode", opts["arrivalmode"],
                                index=opts["arrivalmode"].index("Walk-in"))
            ins = c1.selectbox("Insurance", opts["insurance_status"])
            hour = c2.selectbox("Arrival hour", opts["arrivalhour_bin"], index=2)
            st.markdown("**Triage vitals**")
            v1, v2, v3 = st.columns(3)
            hr = v1.number_input("Heart rate", 30, 250, 84)
            sbp = v2.number_input("Systolic BP", 50, 300, 131)
            dbp = v3.number_input("Diastolic BP", 20, 200, 80)
            rr = v1.number_input("Resp. rate", 6, 70, 18)
            o2 = v2.number_input("SpO₂ %", 60, 100, 98)
            temp = v3.number_input("Temp °F", 90.0, 106.0, 98.0, 0.1)
            go_btn = st.form_submit_button("Predict admission", type="primary", width="stretch")
    with right:
        if go_btn:
            st.session_state.pred = client.predict_admission({
                "age": age, "esi": esi, "gender": gender, "arrivalmode": mode,
                "insurance_status": ins, "arrivalhour_bin": hour,
                "triage_vital_hr": hr, "triage_vital_sbp": sbp, "triage_vital_dbp": dbp,
                "triage_vital_rr": rr, "triage_vital_o2": o2, "triage_vital_temp": temp})
        with panel():
            if "pred" in st.session_state:
                p = st.session_state.pred
                prob = p["probability"]
                likely = prob >= 0.5
                panel_title("Prediction", f"Logistic Regression · test AUC {p['model_auc']}")
                st.metric("Probability of admission", f"{prob:.0%}")
                st.progress(prob)
                if likely:
                    st.badge("Likely admission: plan a bed", icon=":material/bed:", color="orange")
                else:
                    st.badge("Likely discharge", icon=":material/home:", color="blue")
                st.markdown("**Why? What pushed this prediction (SHAP)**")
                r = pd.DataFrame(p["reasons"]).iloc[::-1]
                fig = go.Figure(go.Bar(
                    x=r["shap"], y=r["feature"], orientation="h",
                    marker_color=[RED if v > 0 else BLUE for v in r["shap"]],
                    hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
                show(style(fig, 260, None, legend=False).update_layout(hovermode="closest"))
                st.caption("Red pushes toward admission, blue toward discharge "
                           "(log-odds, relative to an average patient).")
            else:
                panel_title("Prediction")
                st.info("Enter the triage details and click **Predict admission**.",
                        icon=":material/arrow_back:")

    with panel():
        panel_title("What drives admissions overall", "Mean |SHAP| across 1,500 test patients")
        gi = pd.DataFrame(get_importance()).iloc[::-1]
        fig = go.Figure(go.Bar(x=gi["importance"], y=gi["feature"], orientation="h",
                               marker_color=BLUE, hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        show(style(fig, 300, None, legend=False).update_layout(hovermode="closest"))
        st.caption("Insurance status is a socioeconomic proxy, so its influence is flagged as a "
                   "fairness concern for review.")

# ================= BEDS =================
with tabs[3]:
    cols = st.columns(len(util))
    for col, u in zip(cols, alloc["utilization"]):
        kpi(col, f"{u['bed_type']} beds", f"{u['used']}/{u['capacity']}",
            f"{plural(u['unmet'], 'patient')} without a bed · demand "
            f"{u['demand_vs_capacity_%']:.0f}% of capacity",
            "Critical" if u["unmet"] else "OK", CRIT if u["unmet"] else GOOD, "bed")
    st.write("")
    with panel():
        panel_title("Bed demand by type",
                    f"Greedy best-fit allocation of {alloc['patients']} admitted patients "
                    "(most urgent first, first compatible free bed). Black line = capacity.")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=util["bed_type"], y=util["used"], name="Placed in a bed",
                             marker_color=BLUE, marker_line=dict(color="#fff", width=2)))
        fig.add_trace(go.Bar(x=util["bed_type"], y=util["unmet"], name="No bed available",
                             marker_color=ORANGE, marker_line=dict(color="#fff", width=2)))
        fig.add_trace(go.Scatter(x=util["bed_type"], y=util["capacity"], name="Capacity",
                                 mode="markers", marker=dict(symbol="line-ew", size=90, color=INK,
                                                             line=dict(color=INK, width=4)),
                                 hovertemplate="capacity %{y}<extra></extra>"))
        fig.update_layout(barmode="stack")
        show(style(fig, 340, "patients"))
    c1, c2 = st.columns(2)
    with c1, panel():
        panel_title(f"Unassigned patients ({len(alloc['unassigned'])})", "Kept visible with a reason")
        ua = pd.DataFrame(alloc["unassigned"])
        if len(ua):
            st.dataframe(tidy(ua, {"patient_id": "Patient", "esi": "ESI",
                                   "required_bed_type": "Needs", "reason": "Reason"}),
                         hide_index=True, height=300)
        else:
            st.success("Every patient was placed.", icon=":material/check_circle:")
    with c2, panel():
        panel_title(f"Allocation plan ({len(alloc['assignments'])})", "Patient → bed")
        st.dataframe(tidy(pd.DataFrame(alloc["assignments"]),
                          {"patient_id": "Patient", "esi": "ESI", "bed_type": "Bed type",
                           "bed_id": "Bed"}), hide_index=True, height=300)

# ================= STAFFING =================
with tabs[4]:
    scen = scenarios[-1]
    if len(scenarios) > 1:
        scen = st.segmented_control("Scenario", scenarios, default=scenarios[-1], key="scen") or scen
    view = staff_rows[staff_rows["scenario"] == scen]
    cols = st.columns(len(view))
    for col, r in zip(cols, view.itertuples()):
        ok = r.status == "ok"
        kpi(col, f"{r.shift} shift", f"{r.required_nurses} needed",
            f"{r.available_nurses} available · {r.patients} patients",
            "Covered" if ok else f"Short by {-r.gap}", GOOD if ok else WARN, "groups")
    st.write("")
    with panel():
        panel_title(f"Nurses required vs available ({scen})",
                    f"Required = patients in shift ÷ {stf['ratio']} (1:{stf['ratio']} ratio). "
                    f"Baseline volume {stf['daily_volume']} patients/day.")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=view["shift"], y=view["required_nurses"], name="Required",
                             marker_color=ORANGE))
        fig.add_trace(go.Bar(x=view["shift"], y=view["available_nurses"], name="Available",
                             marker_color=BLUE))
        fig.update_layout(barmode="group")
        show(style(fig, 340, "nurses"))

# ================= ANALYTICS =================
with tabs[5]:
    an = get_analytics()
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    c1, c2 = st.columns(2)
    with c1, panel():
        panel_title("Average daily arrivals by month", "Busiest: September")
        mo = pd.DataFrame(an["monthly"])
        fig = go.Figure(go.Bar(x=[names[m - 1] for m in mo["month"]], y=mo["avg_arrivals"],
                               marker_color=BLUE, hovertemplate="%{x}: %{y:.1f}<extra></extra>"))
        show(style(fig, 300, "arrivals / day", legend=False))
    with c2, panel():
        panel_title("Average daily arrivals by weekday", "Busiest: Monday")
        wd = pd.DataFrame(an["weekday"])
        fig = go.Figure(go.Bar(x=wd["day"].str[:3], y=wd["avg_arrivals"], marker_color=BLUE,
                               hovertemplate="%{x}: %{y:.1f}<extra></extra>"))
        show(style(fig, 300, "arrivals / day", legend=False))
    with panel():
        panel_title("Demand by year", "SQL aggregation over the SQLite database")
        st.dataframe(tidy(pd.DataFrame(an["yearly"]),
                          {"year": "Year", "days": "Days", "avg_arrivals": "Avg arrivals/day",
                           "peak_day": "Busiest day"}), hide_index=True)

# ================= BRIEFING =================
with tabs[6]:
    with panel():
        panel_title("Operational briefing",
                    "A plain-language summary of the numbers above. The language model only "
                    "rephrases computed values; any number it invents is rejected.")
        if st.button("Generate briefing", type="primary", icon=":material/description:"):
            with st.spinner("Writing briefing…"):
                st.session_state.brief = client.briefing(beds, staff, surge)
        if "brief" in st.session_state:
            b = st.session_state.brief
            if b["source"].startswith("gemini"):
                st.badge(f"Written by {b['source'].split(':', 1)[1]} · all numbers verified",
                         icon=":material/verified:", color="green")
            else:
                st.badge("Template briefing (LLM unavailable)", icon=":material/info:",
                         color="gray", help=b.get("error") or "")
            st.markdown(b["text"])
            with st.expander("Facts sent to the model (aggregate only, no patient data)"):
                st.json(b["facts"])
