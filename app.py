import inspect

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Credit Card Fraud Detection | Research Dashboard",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="auto",
)

# ----------------------------- Research data -----------------------------
TOTAL_VALIDATION = 56
VALIDATION = {
    "XGBoost baseline": {"caught": 30, "false_alerts": 3, "ap": 0.7800},
    "LIME + XGBoost · Round 2": {"caught": 45, "false_alerts": 3, "ap": 0.8522},
}
LATER_TEST = {
    "XGBoost baseline": {"total": 52, "caught": 26, "false_alerts": 0, "ap": 0.7618},
    "LIME + XGBoost · Round 2": {"total": 52, "caught": 39, "false_alerts": 5, "ap": 0.7638},
}
ROUND_DATA = pd.DataFrame({
    "Round": ["Baseline", "Round 1", "Round 2", "Round 3"],
    "Frauds caught": [30, 42, 45, 33],
    "False alerts": [3, 2, 3, 2],
    "Training-label errors": [38, 38, 60, 90],
})
ROBUSTNESS = pd.DataFrame({
    "Training-label swap rate": ["5%", "10%", "20%"],
    "XGBoost alone": [0.7848, 0.7527, 0.7379],
    "LIME + XGBoost": [0.7908, 0.7812, 0.7906],
})

NAV = [
    "Research Overview",
    "Dataset & Methodology",
    "Model Performance",
    "Refinement Rounds",
    "XAI & Robustness",
    "Computational Efficiency",
]
NAV_META = {
    "Research Overview": ("01", "◈"),
    "Dataset & Methodology": ("02", "▤"),
    "Model Performance": ("03", "▥"),
    "Refinement Rounds": ("04", "↻"),
    "XAI & Robustness": ("05", "◎"),
    "Computational Efficiency": ("06", "◷"),
}

BASELINE_COLOR = "#123B67"
HYBRID_COLOR = "#2589D8"
PLOTLY_WIDTH_ARGS = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.plotly_chart).parameters
    else {"use_container_width": True}
)
DATAFRAME_WIDTH_ARGS = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.dataframe).parameters
    else {"use_container_width": True}
)

# ----------------------------- Visual system -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --navy:#0B1F3A; --dark-blue:#123B67; --blue:#1769AA; --bright-blue:#2589D8;
  --light-blue:#EAF4FF; --paper:#F5F8FC; --white:#FFFFFF; --ink:#172B4D;
  --muted:#52657A; --line:#DFE7F0; --success:#16845B; --warning:#D99020;
  --error:#C94343;
}
html, body, [class*="css"], .stApp {
  font-family:'Inter','Segoe UI',sans-serif !important;
  color:var(--ink) !important;
}
.stApp, [data-testid="stAppViewContainer"] {background:var(--paper) !important;}
[data-testid="stHeader"] {background:rgba(245,248,252,.96) !important;}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, label, .stCaption, small {
  color:var(--ink) !important;
}
[data-testid="stSidebar"] {
  background:var(--navy) !important;
  border-right:1px solid #1B3B5E;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#C1D0E0 !important;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  padding:10px 11px; border-radius:8px; margin:4px 0;
  color:#D7E4F1 !important; transition:background .16s ease, box-shadow .16s ease;
  font-size:14px !important; line-height:1.4;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  background:#123B67;box-shadow:inset 3px 0 #72B7F0;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  color:#A9C6E3 !important; font-size:.7rem; font-weight:700; letter-spacing:.1em;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {color:#D7E4F1 !important;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background:#1769AA; box-shadow:inset 3px 0 #72B7F0; color:#FFFFFF !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {color:#FFFFFF !important;}
[data-testid="stSidebar"] input[type="radio"] {accent-color:#2589D8 !important;}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) > div > div > div {
  background:#2589D8 !important;
}
.block-container {max-width:1500px;padding-top:1.5rem;padding-bottom:2.5rem;}
h1,h2,h3,h4 {font-family:'Inter',sans-serif !important;color:var(--navy) !important;letter-spacing:-.025em;}
h1 {font-size:1.9rem !important;font-weight:700 !important;}
h2 {font-size:1.45rem !important;font-weight:700 !important;}
h3 {font-size:1.15rem !important;font-weight:650 !important;}
p {line-height:1.65;}
.brand {display:flex;align-items:center;gap:11px;padding:12px 7px 20px;}
.brand-mark {display:flex;align-items:center;justify-content:center;flex:0 0 38px;height:38px;
  border:1px solid #355879;border-radius:10px;background:#123B67;color:#8CCAFF;font-size:19px;}
.brand-title {font-size:14px;font-weight:700;letter-spacing:.045em;color:#FFFFFF;line-height:1.35;}
.brand-subtitle {font-size:11px;color:#C1D0E0;margin-top:4px;line-height:1.4;}
.hero {
  background:var(--navy); border:1px solid #1C4268; border-left:4px solid var(--bright-blue);
  border-radius:14px; padding:23px 27px; color:var(--white); margin:0 0 23px 0;
  box-shadow:0 8px 22px rgba(11,31,58,.09);
}
.hero-meta {display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:0 0 11px;}
.hero-index {display:inline-flex;align-items:center;justify-content:center;min-width:27px;height:23px;
  padding:0 6px;border:1px solid #355879;border-radius:6px;color:#A9D7FC;font-size:11px;font-weight:700;}
.hero-divider {color:#7293B2;font-size:13px;}
.hero-label {color:#A9D7FC;font-size:11px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;line-height:1.4;}
.hero h1 {color:var(--white) !important;font-size:clamp(1.75rem,2.5vw,2.125rem) !important;
  line-height:1.24 !important;font-weight:700 !important;margin:0 0 8px 0;overflow-wrap:anywhere;}
.hero p {color:#D7E4F1 !important;font-size:.93rem;margin:0;max-width:1000px;line-height:1.6;}
.section-kicker {font-size:.7rem;letter-spacing:.13em;text-transform:uppercase;
  color:var(--blue);font-weight:700;margin:10px 0 12px;}
.section-heading {display:flex;align-items:center;gap:9px;margin:18px 0 10px;color:var(--navy);
  font-size:19px;font-weight:650;line-height:1.35;letter-spacing:-.02em;}
.section-heading-icon {display:inline-flex;align-items:center;justify-content:center;flex:0 0 29px;height:29px;
  border:1px solid #D6E6F5;border-radius:8px;background:var(--light-blue);color:var(--blue);font-size:15px;}
.panel {
  background:var(--white);border:1px solid var(--line);border-radius:13px;
  padding:19px 21px;box-shadow:0 4px 14px rgba(11,31,58,.045);height:100%;
}
.panel-title {font-family:'Inter',sans-serif;font-size:1rem;font-weight:700;
  color:var(--navy);margin-bottom:8px;}
.panel p {font-size:.9rem;line-height:1.65;margin:.35rem 0;color:var(--muted);}
.panel ul {padding-left:19px;margin:8px 0 0;}
.panel li {font-size:.86rem;line-height:1.6;margin:5px 0;color:var(--muted);}
.panel strong {color:var(--dark-blue);}
.panel-sub {font-size:.83rem;color:var(--muted);line-height:1.5;}
.kpi {
  background:var(--white);border:1px solid var(--line);border-top:3px solid var(--blue);
  border-radius:12px;padding:15px 16px;min-height:139px;box-sizing:border-box;
  display:flex;flex-direction:column;
  box-shadow:0 4px 14px rgba(11,31,58,.05);
  transition:box-shadow .16s ease,transform .16s ease;
}
.kpi:hover {box-shadow:0 7px 18px rgba(11,31,58,.09);transform:translateY(-1px);}
.kpi-head {display:flex;align-items:flex-start;justify-content:space-between;gap:8px;margin-bottom:7px;}
.kpi-label {font-size:.76rem;color:var(--muted);font-weight:600;min-height:2.5em;line-height:1.4;overflow-wrap:anywhere;}
.kpi-icon {display:inline-flex;align-items:center;justify-content:center;flex:0 0 27px;height:27px;
  background:var(--light-blue);border-radius:8px;color:var(--blue);font-size:14px;}
.kpi-value {font-family:'Inter',sans-serif;font-size:clamp(1.35rem,2vw,1.75rem);line-height:1.15;
  font-weight:700;color:var(--navy);overflow-wrap:anywhere;}
.kpi-foot {font-size:.72rem;color:var(--muted);margin-top:auto;padding-top:6px;line-height:1.4;overflow-wrap:anywhere;}
.callout {
  background:var(--light-blue);border:1px solid #C9DFF4;border-left:4px solid var(--blue);
  border-radius:9px;padding:14px 16px;color:var(--dark-blue);line-height:1.65;font-size:.88rem;
}
.callout strong, .callout b {color:var(--navy);}
.muted {color:var(--muted) !important;}
hr {border-color:var(--line) !important;margin:1.5rem 0 !important;}
[data-testid="stDataFrame"], .stTable {background:var(--white);border:1px solid var(--line);border-radius:10px;overflow:hidden;}
[data-testid="stDataFrame"] [role="columnheader"] {font-weight:650 !important;color:var(--dark-blue) !important;}
[data-testid="stDataFrame"] [role="gridcell"] {font-size:13px !important;}
[data-testid="stPlotlyChart"] {margin:.3rem 0 .9rem;}
.stButton button {border-radius:8px;}
.workflow {display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:13px;margin:12px 0 19px;}
.workflow-step {position:relative;min-width:0;background:var(--white);border:1px solid var(--line);
  border-radius:11px;padding:13px 10px;text-align:center;box-shadow:0 3px 10px rgba(11,31,58,.035);
  transition:border-color .16s ease,box-shadow .16s ease,transform .16s ease;}
.workflow-step:hover {border-color:#B8D5EF;box-shadow:0 6px 15px rgba(11,31,58,.07);transform:translateY(-1px);}
.workflow-step:not(:last-child)::after {content:"›";position:absolute;right:-11px;top:calc(50% - .65em);
  z-index:1;color:var(--bright-blue);font-size:1.15rem;font-weight:700;line-height:1.2;}
.workflow-icon {display:block;font-size:18px;line-height:1.2;margin-bottom:6px;}
.workflow-index {display:block;color:var(--blue);font-size:.62rem;font-weight:700;letter-spacing:.08em;margin-bottom:4px;}
.workflow-step strong {display:block;color:var(--dark-blue);font-size:.75rem;line-height:1.35;}
.workflow-step span:last-child {display:block;color:var(--muted);font-size:.66rem;margin-top:5px;line-height:1.4;}
.pipeline-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin:8px 0 17px;}
.pipeline-step {display:flex;align-items:flex-start;gap:12px;background:var(--white);border:1px solid var(--line);
  border-radius:10px;padding:13px 14px;box-shadow:0 2px 8px rgba(11,31,58,.025);}
.pipeline-index {display:flex;align-items:center;justify-content:center;flex:0 0 30px;height:30px;
  background:var(--light-blue);color:var(--blue);border-radius:8px;font-size:11px;font-weight:700;}
.pipeline-title {font-size:.86rem;font-weight:650;color:var(--dark-blue);line-height:1.4;}
.pipeline-desc {font-size:.77rem;color:var(--muted);line-height:1.5;margin-top:3px;}
.sidebar-footer {border-top:1px solid #24415F;padding:14px 8px 8px;color:#D7E4F1;font-size:11px;line-height:1.8;}
footer {visibility:hidden;}
@media(max-width:1100px) {
 .workflow {grid-template-columns:repeat(3,minmax(0,1fr));}
 .workflow-step:not(:nth-child(3n))::after {display:block;}
 .workflow-step:nth-child(3n)::after {display:none;}
}
@media(max-width:800px) {
 .block-container {padding:1rem 1rem 1.8rem;}
 .hero {padding:18px 20px;}
 .workflow {grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;}
 .workflow-step:not(:nth-child(2n))::after {display:block;}
 .workflow-step:nth-child(2n)::after {display:none;}
 .pipeline-grid {grid-template-columns:1fr;}
 .kpi {min-height:132px;padding:14px;}
 .section-heading {font-size:18px;}
}
@media(max-width:480px) {
 .block-container {padding-left:.75rem;padding-right:.75rem;}
 .hero {padding:16px;}
 .hero h1 {font-size:1.55rem !important;}
 .workflow {gap:8px;}
 .workflow-step {padding:11px 7px;}
 .kpi {padding:12px;min-height:128px;}
 .panel {padding:16px;}
}
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-mark">◈</div>
      <div>
        <div class="brand-title">RESEARCH ANALYTICS</div>
        <div class="brand-subtitle">Credit Card Fraud Detection</div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "RESEARCH SECTIONS",
        NAV,
        format_func=lambda section: f"{NAV_META[section][0]}  {NAV_META[section][1]}  {section}",
        label_visibility="visible",
    )
    st.markdown("""
    <div class="sidebar-footer">
      <b style="color:#86C5F5">STUDY FOCUS</b><br>
      XAI-guided label refinement<br>
      <span style="color:#C1D0E0">Hybrid model-centric + data-centric approach</span>
    </div>
    """, unsafe_allow_html=True)

def hero(title, subtitle, section):
    section_number, section_label = section.split("/", 1)
    st.markdown(f"""
    <div class="hero">
      <div class="hero-meta">
        <span class="hero-index">{section_number.strip()}</span>
        <span class="hero-divider">|</span>
        <span class="hero-label">{section_label.strip()}</span>
      </div>
      <h1>{title}</h1>
      <p>{subtitle}</p>
    </div>""", unsafe_allow_html=True)

def section_heading(title, icon=""):
    icon_markup = f'<span class="section-heading-icon">{icon}</span>' if icon else ""
    st.markdown(
        f'<div class="section-heading" role="heading" aria-level="2">'
        f'{icon_markup}<span>{title}</span></div>',
        unsafe_allow_html=True,
    )

def kpi(label, value, foot="", icon=""):
    icon_markup = f'<span class="kpi-icon">{icon}</span>' if icon else ""
    st.markdown(f"""<div class="kpi">
      <div class="kpi-head"><div class="kpi-label">{label}</div>{icon_markup}</div>
      <div class="kpi-value">{value}</div><div class="kpi-foot">{foot}</div></div>""",
      unsafe_allow_html=True)

def callout(text):
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)

def metric_frame(data, total):
    rows = []
    for name, x in data.items():
        tp, fp = x["caught"], x["false_alerts"]
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / total
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        rows.append({
            "Method": name, "Frauds caught": f"{tp} / {total}",
            "Missed frauds": total - tp, "False alerts": fp,
            "Precision": precision, "Recall": recall, "F1-score": f1,
            "Average precision": x["ap"],
        })
    return pd.DataFrame(rows)

def style_chart(fig, height=360):
    fig.update_layout(
        height=height, autosize=True,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#52657A", size=12),
        margin=dict(l=18,r=18,t=38,b=24), legend_title_text="",
        legend=dict(font=dict(color="#334B63", size=11), orientation="h", yanchor="bottom", y=1.02),
        xaxis=dict(showgrid=False, linecolor="#D9E3EE", tickfont=dict(color="#52657A", size=11),
                   title_font=dict(color="#334B63", size=12)),
        yaxis=dict(gridcolor="#E8EEF5", zeroline=False, tickfont=dict(color="#52657A", size=11),
                   title_font=dict(color="#334B63", size=12)),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color="#172B4D", bordercolor="#C9D8E8", font_size=12),
    )
    return fig

# ----------------------------- Pages -----------------------------
if page == "Research Overview":
    hero(
        "Evaluating XAI-Guided Iterative Label Refinement for Credit Card Fraud Detection",
        "A Hybrid Model-Centric and Data-Centric Approach · Research analytics dashboard.",
        "01  /  Executive research overview"
    )
    st.markdown('<div class="section-kicker">KEY VALIDATION FINDINGS</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    with cols[0]: kpi("Frauds detected", "45 / 56", "LIME + XGBoost · Round 2", "🛡️")
    with cols[1]: kpi("Additional detections", "+15", "Compared with baseline", "↗")
    with cols[2]: kpi("False alerts", "3", "Same as baseline", "!")
    with cols[3]: kpi("F1-score", "0.8654", "Hybrid model · validation", "F1")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("""
        <div class="panel">
          <div class="panel-title">Research question</div>
          <p>Can explanations generated by <strong>LIME</strong> guide the refinement of noisy training labels,
          helping an <strong>XGBoost</strong> fraud classifier detect more fraudulent transactions without
          increasing false alerts?</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="panel">
          <div class="panel-title">Research contribution</div>
          <ul>
            <li><strong>Model-centric:</strong> use model behaviour and explanation signals to identify suspicious training examples.</li>
            <li><strong>Data-centric:</strong> iteratively refine selected training labels and retrain the classifier.</li>
            <li><strong>Evaluation:</strong> compare the baseline and refined model under controlled validation and later-test settings.</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)
    with right:
        section_heading("Validation detection comparison", "▥")
        chart = pd.DataFrame({
            "Method": list(VALIDATION),
            "Detected": [result["caught"] for result in VALIDATION.values()],
            "Missed": [TOTAL_VALIDATION - result["caught"] for result in VALIDATION.values()],
            "False alerts": [result["false_alerts"] for result in VALIDATION.values()],
        })
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=chart["Method"], x=chart["Detected"], orientation="h",
            text=chart["Detected"], textposition="outside",
            marker_color=[BASELINE_COLOR, HYBRID_COLOR],
            customdata=chart[["Missed", "False alerts"]].to_numpy(),
            hovertemplate=(
                "%{y}<br>Frauds detected: %{x} / 56"
                "<br>Missed frauds: %{customdata[0]}"
                "<br>False alerts: %{customdata[1]}<extra></extra>"
            ),
        ))
        fig.update_layout(
            xaxis_title="Frauds detected (out of 56)", xaxis_range=[0, 56],
            yaxis_title="", yaxis_autorange="reversed", showlegend=False,
        )
        st.plotly_chart(style_chart(fig, 320), **PLOTLY_WIDTH_ARGS)
    section_heading("Research workflow", "↗")
    st.markdown("""
    <div class="workflow">
      <div class="workflow-step"><span class="workflow-icon">📊</span><span class="workflow-index">01</span><strong>Dataset</strong><span>Chronological split</span></div>
      <div class="workflow-step"><span class="workflow-icon">🤖</span><span class="workflow-index">02</span><strong>Baseline model</strong><span>XGBoost classifier</span></div>
      <div class="workflow-step"><span class="workflow-icon">🔎</span><span class="workflow-index">03</span><strong>XAI explanations</strong><span>LIME-guided candidates</span></div>
      <div class="workflow-step"><span class="workflow-icon">↻</span><span class="workflow-index">04</span><strong>Label refinement</strong><span>Iterative retraining</span></div>
      <div class="workflow-step"><span class="workflow-icon">⚙️</span><span class="workflow-index">05</span><strong>Hybrid model</strong><span>Model + data-centric</span></div>
      <div class="workflow-step"><span class="workflow-icon">✓</span><span class="workflow-index">06</span><strong>Evaluation</strong><span>Validation + later test</span></div>
    </div>
    """, unsafe_allow_html=True)
    callout("<b>Primary validation result:</b> Round 2 detected 15 more frauds than XGBoost alone, while both methods produced three false alerts at their selected validation thresholds.")
    st.caption("Results shown are the recorded experimental values supplied for this dashboard. Validation and later-test results are reported separately.")

elif page == "Dataset & Methodology":
    hero("Dataset & experimental methodology",
         "A chronological evaluation pipeline for studying the effect of XAI-guided training-label refinement.",
         "02  /  Data and experimental design")
    cols=st.columns(3)
    with cols[0]: kpi("Transactions","284,807","ULB credit-card fraud dataset","▤")
    with cols[1]: kpi("Recorded frauds","492","Original dataset labels","🛡️")
    with cols[2]: kpi("Fraud prevalence","0.173%","Highly imbalanced classification","%")
    section_heading("Dataset profile", "▤")
    st.markdown("""<div class="panel"><p>The study uses the European cardholder transaction dataset from September 2013.
    Each transaction includes <strong>Time</strong>, <strong>Amount</strong>, 28 anonymized PCA-transformed features,
    and a class label.</p></div>""", unsafe_allow_html=True)
    section_heading("Experimental pipeline", "↗")
    stages = [
        ("01","Chronological split","70% training · 15% validation · 15% later test"),
        ("02","Preprocessing","Fit Time and Amount scaling on the training partition"),
        ("03","Noisy-label baseline","Swap 19 fraud labels and 19 legitimate labels in training"),
        ("04","Candidate ranking","Compare confidence, SHAP, permutation, combined ranking and LIME"),
        ("05","Iterative refinement","Flip selected training labels and retrain XGBoost"),
        ("06","Frozen evaluation","Choose round and thresholds on validation; evaluate on later test"),
    ]
    pipeline_html = "".join(
        f'<div class="pipeline-step"><span class="pipeline-index">{number}</span>'
        f'<div><div class="pipeline-title">{title}</div>'
        f'<div class="pipeline-desc">{description}</div></div></div>'
        for number, title, description in stages
    )
    st.markdown(f'<div class="pipeline-grid">{pipeline_html}</div>', unsafe_allow_html=True)
    callout("The validation set is used for model/threshold selection. The later chronological period is presented separately as the frozen evaluation period.")

elif page == "Model Performance":
    hero("Model performance evaluation",
         "Compare fraud detection, false-alert behaviour and classification metrics for the baseline and the refined model.",
         "03  /  Comparative model evaluation")
    period=st.radio("Evaluation period",["Validation","Later test"],horizontal=True)
    if period=="Validation":
        data=VALIDATION; total=TOTAL_VALIDATION
        section_heading("Validation results", "✓")
        st.caption("Both methods are evaluated on the same 56 actual fraud cases. Each threshold was selected with at most three false alerts.")
    else:
        data=LATER_TEST; total=52
        section_heading("Later-test results", "◷")
        st.caption("Previously evaluated chronological period. The supplied results use 52 actual fraud cases.")
    df=metric_frame(data,total)
    hybrid=df.iloc[1]
    cols=st.columns(4)
    with cols[0]: kpi("Hybrid fraud detection",f'{data[list(data.keys())[1]]["caught"]} / {total}',"Actual frauds detected","🛡️")
    with cols[1]: kpi("Hybrid precision",f'{hybrid["Precision"]:.2%}',"Correct among fraud predictions","✓")
    with cols[2]: kpi("Hybrid recall",f'{hybrid["Recall"]:.2%}',"Actual frauds detected","↗")
    with cols[3]: kpi("Hybrid F1-score",f'{hybrid["F1-score"]:.4f}',"Precision/recall harmonic mean","F1")
    section_heading("Metric comparison", "▥")
    display=df.set_index("Method")[["Frauds caught","Missed frauds","False alerts","Precision","Recall","F1-score","Average precision"]]
    st.dataframe(
        display.style.format({
            "Precision":"{:.2%}", "Recall":"{:.2%}", "F1-score":"{:.4f}",
            "Average precision":"{:.4f}",
        }),
        **DATAFRAME_WIDTH_ARGS,
    )
    fig=go.Figure()
    score_metrics = ["Precision", "Recall", "F1-score", "Average precision"]
    for _, model in df.iterrows():
        color = BASELINE_COLOR if model["Method"] == "XGBoost baseline" else HYBRID_COLOR
        fig.add_trace(go.Bar(
            name=model["Method"], x=score_metrics,
            y=[model[metric] for metric in score_metrics], marker_color=color,
            hovertemplate="%{x}: %{y:.4f}<extra>%{fullData.name}</extra>",
        ))
    fig.update_layout(
        barmode="group", yaxis_title="Score", yaxis_range=[0, 1],
        xaxis_title="Evaluation metric",
    )
    st.plotly_chart(style_chart(fig, 370), **PLOTLY_WIDTH_ARGS)
    if period=="Validation":
        callout("The hybrid model detects 15 additional frauds at the same count of false alerts (3).")
    else:
        callout("On the supplied later-test period, the hybrid model detects 13 more frauds, with five false alerts compared with zero for the baseline. This is a different operating point from validation.")

elif page == "Refinement Rounds":
    hero("Iterative label-refinement analysis",
         "Inspect how detection performance and the recorded training-label error count change across refinement rounds.",
         "04  /  Iterative refinement")
    selected=st.select_slider("Select refinement stage",options=ROUND_DATA["Round"].tolist(),value="Round 2")
    row=ROUND_DATA[ROUND_DATA["Round"]==selected].iloc[0]
    cols=st.columns(3)
    with cols[0]: kpi("Frauds caught",f'{int(row["Frauds caught"])} / 56',selected)
    with cols[1]: kpi("False alerts",int(row["False alerts"]),"Validation")
    with cols[2]: kpi("Training-label errors",int(row["Training-label errors"]),"As recorded for this stage")
    section_heading("Detection performance by round", "↻")
    fig=px.bar(ROUND_DATA,x="Round",y="Frauds caught",text="Frauds caught",color="Frauds caught",
               color_continuous_scale=["#A9C9E8","#1769AA"])
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False,yaxis_title="Frauds detected",yaxis_range=[0,56])
    st.plotly_chart(style_chart(fig, 350), **PLOTLY_WIDTH_ARGS)
    section_heading("Recorded refinement outcomes", "▤")
    st.dataframe(ROUND_DATA.set_index("Round"), **DATAFRAME_WIDTH_ARGS)
    callout("Round 2 gives the highest recorded validation detection count (45 of 56). The supplied notes also report a separate simulated verified-check experiment: 38 checks reduced label errors to 19 and yielded 43 detections with two false alerts.")

elif page == "XAI & Robustness":
    hero("Explainability and robustness analysis",
         "Examine the role of explanation-guided candidate selection and compare model behaviour under different training-label noise rates.",
         "05  /  Explainability and robustness")
    section_heading("Candidate-ranking comparison", "◎")
    xai=pd.DataFrame({
        "Ranking approach":["Confidence","SHAP","Permutation","Combined ranking","LIME"],
        "Selection behaviour":["Reference ranking","Matched confidence in 9/9 conditions","Matched confidence in 9/9 conditions","Matched confidence in 9/9 conditions","Differed from confidence in 9/9 conditions"]
    })
    st.dataframe(xai, hide_index=True, **DATAFRAME_WIDTH_ARGS)
    callout("In the supplied experiment notes, LIME's selected candidates differed from confidence in all nine conditions. SHAP, permutation and combined ranking matched confidence in all nine.")
    section_heading("Test F1 across training-label swap rates", "↗")
    long=ROBUSTNESS.melt(id_vars="Training-label swap rate",var_name="Method",value_name="Mean test F1")
    fig=px.line(long,x="Training-label swap rate",y="Mean test F1",color="Method",markers=True,
                color_discrete_map={"XGBoost alone":BASELINE_COLOR,"LIME + XGBoost":HYBRID_COLOR})
    fig.update_yaxes(range=[.70,.82],tickformat=".2f")
    st.plotly_chart(style_chart(fig, 360), **PLOTLY_WIDTH_ARGS)
    st.dataframe(
        ROBUSTNESS.set_index("Training-label swap rate").style.format("{:.4f}"),
        **DATAFRAME_WIDTH_ARGS,
    )
    k1,k2=st.columns(2)
    with k1: kpi("Higher test F1","8 / 9","Reported conditions","↗")
    with k2: kpi("Noise seeds","3","Per swap-rate experiment","◌")
    st.caption("Notebook 12 operating points · Three seeds per swap rate · Same chronological test period reused across conditions.")

elif page == "Computational Efficiency":
    hero("Computational efficiency",
         "Review the reported single-transaction prediction latency against the stated latency target.",
         "06  /  Inference efficiency")
    cols=st.columns(3)
    with cols[0]: kpi("Median latency","2.39 ms","Warm, prepared single-row prediction","◷")
    with cols[1]: kpi("95th percentile","2.81 ms","Reported p95 latency","◷")
    with cols[2]: kpi("Latency target","200 ms","Upper target","◷")
    section_heading("Latency against target", "◷")
    fig=go.Figure()
    fig.add_trace(go.Bar(x=["Median","95th percentile","Target"],y=[2.39,2.81,200],
                         marker_color=["#2589D8","#1769AA","#C9D8E8"],
                         text=["2.39 ms","2.81 ms","200 ms"],textposition="outside"))
    fig.update_layout(yaxis_title="Latency (milliseconds)",yaxis_type="log")
    st.plotly_chart(style_chart(fig, 340), **PLOTLY_WIDTH_ARGS)
    callout("The selected XGBoost hybrid met the reported p95 latency target. The benchmark covers 50 warm, prepared single-row predictions and excludes training, LIME candidate selection and dashboard rendering.")
    section_heading("Benchmark scope", "▤")
    st.markdown("""
    - **Included:** warm, prepared single-row model predictions.
    - **Sample:** 50 prediction measurements.
    - **Excluded:** model training, LIME selection and dashboard rendering.
    - **Interpretation:** this is inference latency, not end-to-end pipeline latency.
    """)

st.markdown("---")
st.markdown(
    "<div style='display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;"
    "font-size:12px;color:#52657A'>"
    "<span>Credit Card Fraud Detection · Research Analytics</span>"
    "<span>Experimental results are shown as supplied; verify all figures against the final notebook before submission.</span>"
    "</div>", unsafe_allow_html=True
)
