import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Credit Card Fraud Detection | Research Dashboard",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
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
    "Research overview",
    "Dataset & methodology",
    "Model performance",
    "Refinement rounds",
    "XAI & robustness",
    "Computational efficiency",
]

# ----------------------------- Visual system -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  --navy:#10263B; --navy2:#18364D; --teal:#087F78; --teal-soft:#E8F5F2;
  --ink:#172B3A; --muted:#637586; --line:#DFE7EC; --paper:#F4F7F9;
  --white:#FFFFFF; --amber:#B7791F;
}
html, body, [class*="css"], .stApp {
  font-family:'DM Sans',sans-serif !important;
  color:var(--ink) !important;
}
.stApp {background:var(--paper) !important;}
[data-testid="stAppViewContainer"] {background:var(--paper) !important;}
[data-testid="stHeader"] {background:rgba(244,247,249,.92) !important;}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, label, .stCaption, small {
  color:var(--ink) !important;
}
[data-testid="stSidebar"] {
  background:#10263B !important;
  border-right:1px solid #29475D;
}
[data-testid="stSidebar"] * {color:#EAF2F6 !important;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  padding:9px 12px; border-radius:8px; margin:2px 0;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:#1C3B52;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#B9CBD6 !important;}
.block-container {max-width:1440px;padding-top:2.1rem;padding-bottom:3rem;}
h1,h2,h3,h4 {font-family:'Manrope',sans-serif !important;color:var(--navy) !important;letter-spacing:-.025em;}
h1 {font-size:2.0rem !important;font-weight:800 !important;}
h2 {font-size:1.45rem !important;font-weight:750 !important;}
h3 {font-size:1.05rem !important;font-weight:700 !important;}
p {line-height:1.62;}
.hero {
  background:linear-gradient(118deg,#10263B 0%,#183F54 68%,#126E6A 100%);
  border:1px solid #244B5E; border-radius:18px; padding:30px 34px;
  color:#F5FAFC; margin:0 0 24px 0; box-shadow:0 12px 28px rgba(16,38,59,.10);
}
.hero .eyebrow {font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;
  font-weight:700;color:#91D9CE;margin-bottom:12px;}
.hero h1 {color:#FFFFFF !important;font-size:clamp(1.55rem,2.6vw,2.35rem) !important;
  line-height:1.18 !important;margin:0 0 12px 0;}
.hero p {color:#D6E6EC !important;font-size:1rem;margin:0;max-width:980px;}
.section-kicker {font-size:.72rem;letter-spacing:.13em;text-transform:uppercase;
  color:var(--teal);font-weight:700;margin:5px 0 8px;}
.panel {
  background:#FFFFFF;border:1px solid var(--line);border-radius:14px;
  padding:19px 21px;box-shadow:0 3px 12px rgba(16,38,59,.035);height:100%;
}
.panel-title {font-family:'Manrope',sans-serif;font-size:1rem;font-weight:750;
  color:var(--navy);margin-bottom:6px;}
.panel-sub {font-size:.83rem;color:var(--muted);line-height:1.5;}
.kpi {
  background:#FFFFFF;border:1px solid var(--line);border-top:3px solid var(--teal);
  border-radius:12px;padding:17px 19px;min-height:112px;
  box-shadow:0 3px 12px rgba(16,38,59,.035);
}
.kpi-label {font-size:.78rem;color:var(--muted);font-weight:600;margin-bottom:9px;}
.kpi-value {font-family:'Manrope',sans-serif;font-size:1.85rem;line-height:1.1;
  font-weight:800;color:var(--navy);}
.kpi-foot {font-size:.75rem;color:var(--muted);margin-top:7px;}
.callout {
  background:var(--teal-soft);border:1px solid #C8E7E1;border-left:4px solid var(--teal);
  border-radius:9px;padding:13px 16px;color:#174B46;line-height:1.55;
}
.muted {color:var(--muted) !important;}
hr {border-color:var(--line) !important;}
[data-testid="stDataFrame"], .stTable {background:#fff;border-radius:10px;}
.stButton button {border-radius:8px;}
footer {visibility:hidden;}
@media(max-width:800px) {
 .block-container {padding:1rem 1rem 2rem;}
 .hero {padding:22px;}
}
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
with st.sidebar:
    st.markdown("""
    <div style="padding:12px 8px 22px">
      <div style="font-size:11px;letter-spacing:2px;color:#91D9CE;font-weight:700">RESEARCH PORTAL</div>
      <div style="font-family:Manrope;font-size:21px;font-weight:800;color:#FFFFFF;margin-top:7px">FRAUD<span style="color:#75D1C5"> / </span>LAB</div>
      <div style="font-size:12px;color:#B9CBD6;margin-top:4px">Explainable AI · Model evaluation</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("NAVIGATION", NAV, label_visibility="visible")
    st.markdown("---")
    st.markdown("""
    <div style="font-size:11px;line-height:1.8">
      <b style="color:#91D9CE">STUDY FOCUS</b><br>
      XAI-guided label refinement<br>
      <span style="color:#B9CBD6">Hybrid model-centric + data-centric approach</span>
    </div>
    """, unsafe_allow_html=True)

def hero(title, subtitle, section):
    st.markdown(f"""
    <div class="hero">
      <div class="eyebrow">{section}</div>
      <h1>{title}</h1>
      <p>{subtitle}</p>
    </div>""", unsafe_allow_html=True)

def kpi(label, value, foot=""):
    st.markdown(f"""<div class="kpi"><div class="kpi-label">{label}</div>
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
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#334B5D", size=12),
        margin=dict(l=12,r=12,t=25,b=12), legend_title_text="",
        xaxis=dict(showgrid=False, linecolor="#DDE6EB"),
        yaxis=dict(gridcolor="#E8EEF1", zeroline=False),
    )
    return fig

# ----------------------------- Pages -----------------------------
if page == "Research overview":
    hero(
        "Evaluating XAI-Guided Iterative Label Refinement for Credit Card Fraud Detection",
        "A Hybrid Model-Centric and Data-Centric Approach · Research analytics dashboard.",
        "Research dashboard  /  Executive overview"
    )
    st.markdown('<div class="section-kicker">KEY VALIDATION FINDINGS</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    with cols[0]: kpi("Frauds detected", "45 / 56", "LIME + XGBoost · Round 2")
    with cols[1]: kpi("Additional detections", "+15", "Compared with baseline")
    with cols[2]: kpi("False alerts", "3", "Same as baseline")
    with cols[3]: kpi("F1-score", "0.8654", "Hybrid model · validation")

    st.write("")
    left, right = st.columns([1.15, .85], gap="large")
    with left:
        st.markdown("### Research question")
        st.markdown("""Can explanations generated by **LIME** guide the refinement of noisy training labels, helping an **XGBoost** fraud classifier detect more fraudulent transactions without increasing false alerts?""")
        st.markdown("### Research contribution")
        st.markdown("""
        - **Model-centric:** use model behaviour and explanation signals to identify suspicious training examples.
        - **Data-centric:** iteratively refine selected training labels and retrain the classifier.
        - **Evaluation:** compare the baseline and refined model under controlled validation and later-test settings.
        """)
    with right:
        st.markdown("### Validation detection comparison")
        chart = pd.DataFrame({"Method":["XGBoost baseline","LIME + XGBoost · Round 2"],
                              "Detected":[30,45],"Missed":[26,11]})
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Detected",x=chart["Method"],y=chart["Detected"],marker_color="#087F78"))
        fig.add_trace(go.Bar(name="Missed",x=chart["Method"],y=chart["Missed"],marker_color="#D9E2E8"))
        fig.update_layout(barmode="stack", yaxis_title="Number of actual frauds")
        st.plotly_chart(style_chart(fig,330),use_container_width=True)
    callout("<b>Primary validation result:</b> Round 2 detected 15 more frauds than XGBoost alone, while both methods produced three false alerts at their selected validation thresholds.")
    st.caption("Results shown are the recorded experimental values supplied for this dashboard. Validation and later-test results are reported separately.")

elif page == "Dataset & methodology":
    hero("Dataset & experimental methodology",
         "A chronological evaluation pipeline for studying the effect of XAI-guided training-label refinement.",
         "01  /  Data and experimental design")
    cols=st.columns(3)
    with cols[0]: kpi("Transactions","284,807","ULB credit-card fraud dataset")
    with cols[1]: kpi("Recorded frauds","492","Original dataset labels")
    with cols[2]: kpi("Fraud prevalence","0.173%","Highly imbalanced classification")
    st.markdown("### Dataset profile")
    st.markdown("""The study uses the European cardholder transaction dataset from September 2013. Each transaction includes **Time**, **Amount**, 28 anonymized PCA-transformed features, and a class label.""")
    st.markdown("### Experimental pipeline")
    stages = [
        ("01","Chronological split","70% training · 15% validation · 15% later test"),
        ("02","Preprocessing","Fit Time and Amount scaling on the training partition"),
        ("03","Noisy-label baseline","Swap 19 fraud labels and 19 legitimate labels in training"),
        ("04","Candidate ranking","Compare confidence, SHAP, permutation, combined ranking and LIME"),
        ("05","Iterative refinement","Flip selected training labels and retrain XGBoost"),
        ("06","Frozen evaluation","Choose round and thresholds on validation; evaluate on later test"),
    ]
    for n,title,desc in stages:
        a,b=st.columns([.12,.88])
        with a:
            st.markdown(f'<div style="background:#E5F3F0;color:#087F78;font-weight:800;border-radius:9px;padding:10px;text-align:center">{n}</div>',unsafe_allow_html=True)
        with b:
            st.markdown(f"**{title}**  \n<span class='muted'>{desc}</span>",unsafe_allow_html=True)
        st.write("")
    callout("The validation set is used for model/threshold selection. The later chronological period is presented separately as the frozen evaluation period.")

elif page == "Model performance":
    hero("Model performance evaluation",
         "Compare fraud detection, false-alert behaviour and classification metrics for the baseline and the refined model.",
         "02  /  Comparative model evaluation")
    period=st.radio("Evaluation period",["Validation","Later test"],horizontal=True)
    if period=="Validation":
        data=VALIDATION; total=TOTAL_VALIDATION
        st.markdown("### Validation results")
        st.caption("Both methods are evaluated on the same 56 actual fraud cases. Each threshold was selected with at most three false alerts.")
    else:
        data=LATER_TEST; total=52
        st.markdown("### Later-test results")
        st.caption("Previously evaluated chronological period. The supplied results use 52 actual fraud cases.")
    df=metric_frame(data,total)
    hybrid=df.iloc[1]
    cols=st.columns(4)
    with cols[0]: kpi("Hybrid fraud detection",f'{data[list(data.keys())[1]]["caught"]} / {total}',"Actual frauds detected")
    with cols[1]: kpi("Hybrid precision",f'{hybrid["Precision"]:.2%}',"Detected fraud predictions that were correct")
    with cols[2]: kpi("Hybrid recall",f'{hybrid["Recall"]:.2%}',"Actual frauds detected")
    with cols[3]: kpi("Hybrid F1-score",f'{hybrid["F1-score"]:.4f}',"Harmonic mean of precision and recall")
    st.markdown("### Metric comparison")
    display=df.set_index("Method")[["Frauds caught","Missed frauds","False alerts","Precision","Recall","F1-score","Average precision"]]
    st.dataframe(display.style.format({"Precision":"{:.2%}","Recall":"{:.2%}","F1-score":"{:.4f}","Average precision":"{:.4f}"}),use_container_width=True)
    fig=go.Figure()
    for col,color in [("Precision","#385D7A"),("Recall","#087F78"),("F1-score","#C18A35")]:
        fig.add_trace(go.Bar(name=col,x=df["Method"],y=df[col],marker_color=color))
    fig.update_layout(barmode="group",yaxis_title="Score",yaxis_range=[0,1])
    st.plotly_chart(style_chart(fig,390),use_container_width=True)
    if period=="Validation":
        callout("The hybrid model detects 15 additional frauds at the same count of false alerts (3).")
    else:
        callout("On the supplied later-test period, the hybrid model detects 13 more frauds, with five false alerts compared with zero for the baseline. This is a different operating point from validation.")

elif page == "Refinement rounds":
    hero("Iterative label-refinement analysis",
         "Inspect how detection performance and the recorded training-label error count change across refinement rounds.",
         "03  /  Iterative refinement")
    selected=st.select_slider("Select refinement stage",options=ROUND_DATA["Round"].tolist(),value="Round 2")
    row=ROUND_DATA[ROUND_DATA["Round"]==selected].iloc[0]
    cols=st.columns(3)
    with cols[0]: kpi("Frauds caught",f'{int(row["Frauds caught"])} / 56',selected)
    with cols[1]: kpi("False alerts",int(row["False alerts"]),"Validation")
    with cols[2]: kpi("Training-label errors",int(row["Training-label errors"]),"As recorded for this stage")
    st.markdown("### Detection performance by round")
    fig=px.bar(ROUND_DATA,x="Round",y="Frauds caught",text="Frauds caught",color="Frauds caught",
               color_continuous_scale=["#B9DCD6","#087F78"])
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False,yaxis_title="Frauds detected",yaxis_range=[0,56])
    st.plotly_chart(style_chart(fig,360),use_container_width=True)
    st.markdown("### Recorded refinement outcomes")
    st.dataframe(ROUND_DATA.set_index("Round"),use_container_width=True)
    callout("Round 2 gives the highest recorded validation detection count (45 of 56). The supplied notes also report a separate simulated verified-check experiment: 38 checks reduced label errors to 19 and yielded 43 detections with two false alerts.")

elif page == "XAI & robustness":
    hero("Explainability and robustness analysis",
         "Examine the role of explanation-guided candidate selection and compare model behaviour under different training-label noise rates.",
         "04  /  Explainability and robustness")
    st.markdown("### Candidate-ranking comparison")
    xai=pd.DataFrame({
        "Ranking approach":["Confidence","SHAP","Permutation","Combined ranking","LIME"],
        "Selection behaviour":["Reference ranking","Matched confidence in 9/9 conditions","Matched confidence in 9/9 conditions","Matched confidence in 9/9 conditions","Differed from confidence in 9/9 conditions"]
    })
    st.dataframe(xai,hide_index=True,use_container_width=True)
    callout("In the supplied experiment notes, LIME's selected candidates differed from confidence in all nine conditions. SHAP, permutation and combined ranking matched confidence in all nine.")
    st.markdown("### Test F1 across training-label swap rates")
    long=ROBUSTNESS.melt(id_vars="Training-label swap rate",var_name="Method",value_name="Mean test F1")
    fig=px.line(long,x="Training-label swap rate",y="Mean test F1",color="Method",markers=True,
                color_discrete_map={"XGBoost alone":"#385D7A","LIME + XGBoost":"#087F78"})
    fig.update_yaxes(range=[.70,.82],tickformat=".2f")
    st.plotly_chart(style_chart(fig,370),use_container_width=True)
    st.dataframe(ROBUSTNESS.set_index("Training-label swap rate").style.format("{:.4f}"),use_container_width=True)
    k1,k2=st.columns(2)
    with k1: kpi("Higher test F1","8 / 9","Reported conditions")
    with k2: kpi("Noise seeds","3","Per swap-rate experiment")
    st.caption("Notebook 12 operating points · Three seeds per swap rate · Same chronological test period reused across conditions.")

elif page == "Computational efficiency":
    hero("Computational efficiency",
         "Review the reported single-transaction prediction latency against the stated latency target.",
         "05  /  Inference efficiency")
    cols=st.columns(3)
    with cols[0]: kpi("Median latency","2.39 ms","Warm, prepared single-row prediction")
    with cols[1]: kpi("95th percentile","2.81 ms","Reported p95 latency")
    with cols[2]: kpi("Latency target","200 ms","Upper target")
    st.markdown("### Latency against target")
    fig=go.Figure()
    fig.add_trace(go.Bar(x=["Median","95th percentile","Target"],y=[2.39,2.81,200],
                         marker_color=["#087F78","#385D7A","#D9E2E8"],
                         text=["2.39 ms","2.81 ms","200 ms"],textposition="outside"))
    fig.update_layout(yaxis_title="Latency (milliseconds)",yaxis_type="log")
    st.plotly_chart(style_chart(fig,360),use_container_width=True)
    callout("The selected XGBoost hybrid met the reported p95 latency target. The benchmark covers 50 warm, prepared single-row predictions and excludes training, LIME candidate selection and dashboard rendering.")
    st.markdown("### Benchmark scope")
    st.markdown("""
    - **Included:** warm, prepared single-row model predictions.
    - **Sample:** 50 prediction measurements.
    - **Excluded:** model training, LIME selection and dashboard rendering.
    - **Interpretation:** this is inference latency, not end-to-end pipeline latency.
    """)

st.markdown("---")
st.markdown(
    "<div style='display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;"
    "font-size:12px;color:#718391'>"
    "<span>Credit Card Fraud Detection · Research Analytics</span>"
    "<span>Experimental results are shown as supplied; verify all figures against the final notebook before submission.</span>"
    "</div>", unsafe_allow_html=True
)
