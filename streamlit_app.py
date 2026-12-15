"""CreditFlow dashboard using the verified UCI dataset and notebook models."""

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_score, recall_score, f1_score

from common import ROOT, load_data, load_task
from dashboard_backend import fitted_models, next_action, predict_row

NAVY, TEAL, PALE, GRID = "#173344", "#438681", "#B8D2CD", "#E5ECE9"
MONTHS = ["Apr", "May", "Jun", "Jul", "Aug", "Sep"]
NAMES = {"M1": "M1 · Linear", "M2": "M2 · Polynomial Ridge", "M3": "M3 · Logistic", "M4": "M4 · Nonlinear logistic", "M5": "M5 · KNN"}

st.set_page_config(page_title="CreditFlow | Analytics", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp,[data-testid="stAppViewContainer"],[data-testid="stHeader"] {background:#F6F8F6;color:#173344}
[data-testid="stSidebar"] {background:#173344;position:fixed;border-right:1px solid #294B5A}
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span {color:#EEF4F2!important}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.5rem .7rem;border-radius:8px}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#2A5962}
.block-container {max-width:1420px;padding:2rem 2.4rem 4rem}
h1,h2,h3 {color:#173344;letter-spacing:-.025em} h1 {font-size:2.15rem!important}
[data-testid="stMetric"] {background:white;border:1px solid #E2EAE6;border-radius:12px;padding:1rem 1.2rem;min-height:125px}
[data-testid="stMetricLabel"] {color:#667D87} [data-testid="stMetricValue"] {color:#173344;font-weight:650}
div[data-testid="stDataFrame"] {border:1px solid #E2EAE6;border-radius:10px}
[data-testid="stPlotlyChart"] {background:white;border:1px solid #E2EAE6;border-radius:12px;padding:.6rem}
.eyebrow {color:#438681;font-size:.75rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
.note-card {background:white;border:1px solid #E2EAE6;border-left:4px solid #438681;border-radius:10px;padding:1rem 1.2rem;margin:.7rem 0 1.1rem;color:#173344}
</style>""", unsafe_allow_html=True)


@st.cache_data
def project_data():
    frame = load_data().set_index("ID")
    r, c = load_task("R"), load_task("C")
    if not np.array_equal(r["ids_test"], c["ids_test"]):
        raise RuntimeError("Regression and classification test IDs differ")
    results = json.loads((ROOT / "ml_verification_results.json").read_text(encoding="utf-8"))
    selection = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))
    return frame, r, c, results, selection


@st.cache_resource(show_spinner="Building the five verified models once…")
def model_registry():
    return fitted_models()


def plot_style(fig, height=330):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10,r=10,t=30,b=10),
        font=dict(family="Arial, sans-serif", color=NAVY), paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", y=1.15, x=0), hovermode="x unified")
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def heading(kicker, title, subtitle):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


def note(html):
    st.markdown(f'<div class="note-card">{html}</div>', unsafe_allow_html=True)


def overview(frame, r, results, selection):
    heading("Project overview", "CreditFlow analytics", "Repayment forecasting and next-month default scoring on the official UCI credit-card dataset.")
    a,b,c,d = st.columns(4)
    a.metric("Customers", f"{len(frame):,}")
    b.metric("Train / validation / test", f"{len(r['ids_train']):,} / {len(r['ids_val']):,} / {len(r['ids_test']):,}")
    c.metric("Selected repayment model", f"M{selection['regression_member']}")
    d.metric("Selected default model", f"M{selection['classification_member']}")
    st.markdown("### Selected model performance")
    left,right = st.columns(2)
    m2,m3 = results["m2"],results["m3"]
    with left:
        st.metric("M2 · validation RMSE", f"{m2['val_metrics']['rmse']:,.0f} NT$")
        st.caption(f"Held-out test RMSE: {m2['test_metrics']['rmse']:,.0f} NT$. Selected by validation RMSE.")
    with right:
        st.metric("M3 · validation F1", f"{m3['val_metrics']['f1']:.3f}")
        st.caption(f"Held-out test F1: {m3['test_metrics']['f1']:.3f}. Selected by validation F1.")
    st.markdown("### Two prediction dates")
    left,right = st.columns(2)
    with left: note("<b>September repayment forecast</b><br>Uses April–August repayment status, bills, and payments. Target: September payment amount in NT$.")
    with right: note("<b>October default score</b><br>Uses information through September. The score predicts the next-month default label and is not calibrated.")
    st.info("Academic prototype. Suggested actions use arbitrary demonstration thresholds, not a validated bank policy. No approval, denial, or automated contact decision is made.")


def customer_page(frame, test_ids, models, selection):
    heading("Customer predictions", "Held-out customer view", "Choose an ID from the shared test split. Observed history and model forecasts are labeled separately.")
    customer = st.selectbox("Customer ID · held-out test set", [int(i) for i in test_ids], key="customer_id")
    row = frame.loc[customer].to_dict()
    left,right = st.columns(2)
    with left: reg = st.selectbox("Repayment model", ["M2","M1"], format_func=lambda x:NAMES[x], key="reg_model")
    with right: cls = st.selectbox("Default model", ["M3","M4","M5"], format_func=lambda x:NAMES[x], key="cls_model")
    if reg != f"M{selection['regression_member']}" or cls != f"M{selection['classification_member']}":
        st.caption("Alternate model selected for comparison. The frozen demo choices remain M2 and M3, selected on validation data.")
    repayment = predict_row(reg, row, models[reg])["prediction"]
    score = predict_row(cls, row, models[cls])["score"]
    a,b,c = st.columns(3)
    a.metric("September repayment · forecast", f"{repayment:,.0f} NT$")
    b.metric("October default · score", f"{score:.1%}")
    c.metric("Next Best Action · suggestion", next_action(score))
    if repayment < 0: st.warning("Negative repayment forecast: the raw model output is shown unchanged as a limitation.")
    st.caption("M5's score is a neighbor vote fraction. No classifier score is calibrated as a probability.")
    bills = [row[f"BILL_AMT{i}"] for i in range(6,0,-1)]
    payments = [row[f"PAY_AMT{i}"] for i in range(6,0,-1)]
    st.markdown("### Historical activity and forecast")
    fig = go.Figure()
    fig.add_scatter(x=MONTHS, y=bills, mode="lines+markers", name="Observed bills · Apr–Sep", line=dict(color=PALE,width=2))
    fig.add_scatter(x=MONTHS[:5], y=payments[:5], mode="lines+markers", name="Observed payments · Apr–Aug", line=dict(color=NAVY,width=3))
    fig.add_scatter(x=MONTHS[4:], y=[payments[4],repayment], mode="lines+markers", name="September forecast", line=dict(color=TEAL,width=3,dash="dash"), marker=dict(symbol=["circle","diamond"]))
    fig.update_yaxes(title="Amount (NT$)")
    st.plotly_chart(plot_style(fig), width="stretch", key="customer_history")
    st.caption("August is the last observed payment for the repayment forecast. September data is available to the later October default model.")
    with st.expander("Observed values and held-out outcomes"):
        st.dataframe(pd.DataFrame({"Month":MONTHS,"Observed bill (NT$)":bills,"Observed payment (NT$)":payments}).set_index("Month"), width="stretch")
        st.write(f"Observed September payment: **{payments[-1]:,.0f} NT$** · Observed October default: **{int(row['default'])}** (1 = default)")
        st.caption("Outcomes are shown for review; they are not used to fit the model or produce this customer's forecast.")
    st.markdown("### Explore a feature row")
    st.caption("Starts from this real test row. Edited values are illustrative scenarios and never alter evaluation metrics.")
    with st.form("scenario"):
        values = {}
        groups = [("Limit and repayment status",["LIMIT_BAL","PAY_0"]+[f"PAY_{i}" for i in range(2,7)]),
                  ("Monthly bills",[f"BILL_AMT{i}" for i in range(1,7)]),
                  ("Monthly payments",[f"PAY_AMT{i}" for i in range(1,7)])]
        for group,names in groups:
            with st.expander(group):
                cols=st.columns(3)
                for i,name in enumerate(names):
                    values[name]=cols[i%3].number_input(name,value=float(row[name]),step=1.0,key=f"scenario_{customer}_{name}")
        submitted=st.form_submit_button("Predict this row")
    if submitted:
        r=predict_row(reg,values,models[reg]); c=predict_row(cls,values,models[cls])
        st.success(f"September repayment forecast: {r['prediction']:,.0f} NT$ · October default score: {c['score']:.1%} · {next_action(c['score'])}")


def comparison_page(results):
    heading("Model comparison", "Validation and test results", "Separate tasks and held-out metrics. The demo models were selected using validation only.")
    st.markdown("### September repayment · regression")
    rows=[]
    for key in ("m1","m2"):
        x=results[key]
        rows.append({"Model":key.upper(),"Features":len(x["params"]["features"]),"Validation RMSE":x["val_metrics"]["rmse"],"Test RMSE":x["test_metrics"]["rmse"],"Test MAE":x["test_metrics"]["mae"],"Test R²":x["test_metrics"]["r2"]})
    reg=pd.DataFrame(rows)
    st.dataframe(reg,hide_index=True,width="stretch",column_config={k:st.column_config.NumberColumn(format="%.0f") for k in ("Validation RMSE","Test RMSE","Test MAE")})
    fig=go.Figure()
    fig.add_bar(x=reg.Model,y=reg["Validation RMSE"],name="Validation RMSE",marker_color=TEAL)
    fig.add_bar(x=reg.Model,y=reg["Test RMSE"],name="Test RMSE",marker_color=NAVY)
    fig.update_layout(barmode="group"); fig.update_yaxes(title="RMSE (NT$)")
    st.plotly_chart(plot_style(fig,310),width="stretch",key="reg_comparison")
    note("<b>M2 generalization limit:</b> M2 had the lowest validation RMSE (11,965 NT$), so it remains the frozen demo choice. Its test RMSE (19,915 NT$) exceeds M1 (16,304 NT$) and the train-mean baseline (18,129 NT$). No tuning was performed on test results.")
    st.markdown("### October default · classification")
    rows=[]
    for key in ("m3","m4","m5"):
        x=results[key]
        rows.append({"Model":key.upper(),"Features":len(x["params"].get("features",x["params"].get("feature_names",[]))),"Validation F1":x["val_metrics"]["f1"],"Test F1":x["test_metrics"]["f1"],"Test accuracy":x["test_metrics"]["accuracy"],"Test precision":x["test_metrics"]["precision"],"Test recall":x["test_metrics"]["recall"]})
    cls=pd.DataFrame(rows)
    st.dataframe(cls,hide_index=True,width="stretch",column_config={k:st.column_config.NumberColumn(format="%.3f") for k in ("Validation F1","Test F1","Test accuracy","Test precision","Test recall")})
    fig=go.Figure()
    fig.add_bar(x=cls.Model,y=cls["Validation F1"],name="Validation F1",marker_color=TEAL)
    fig.add_bar(x=cls.Model,y=cls["Test F1"],name="Test F1",marker_color=NAVY)
    fig.update_layout(barmode="group");fig.update_yaxes(title="F1",range=[0,.6])
    st.plotly_chart(plot_style(fig,310),width="stretch",key="cls_comparison")
    st.caption("M3 had the highest validation F1. M5 nearest-neighbor ties caused a small rerun difference documented in VERIFICATION.md; this table uses the verified final-notebook result.")


def confusion_chart(matrix,title):
    z=np.asarray(matrix)
    fig=go.Figure(go.Heatmap(z=z,x=["Predicted 0","Predicted 1"],y=["Actual 0","Actual 1"],
        colorscale=[[0,"#F0F6F4"],[1,TEAL]],showscale=False,text=z,texttemplate="%{text:,}",textfont=dict(size=17,color=NAVY)))
    fig.update_layout(title=dict(text=title,font=dict(size=15)),yaxis_autorange="reversed")
    return plot_style(fig,290)


@st.cache_data
def validation_scores(member):
    data=load_task("C")
    return fitted_models()[member].predict_score(data["X_val"]),data["y_val"]


def analytics_page(results,models):
    heading("Analytics", "Model diagnostics", "Learning curves and classification diagnostics from the real UCI experiment.")
    st.markdown("### Learning curve")
    learning=st.selectbox("Gradient-descent model",["M1","M2","M3","M4"],format_func=lambda x:NAMES[x])
    history=models[learning].loss_history
    fig=go.Figure(go.Scatter(x=np.arange(1,len(history)+1),y=history,mode="lines",line=dict(color=TEAL,width=2.5),name=NAMES[learning]))
    fig.update_xaxes(title="Training update");fig.update_yaxes(title="Training objective")
    st.plotly_chart(plot_style(fig,310),width="stretch",key="learning_curve")
    st.caption("M1/M2 use scaled repayment targets; M2 includes Ridge regularization. M3/M4 use log loss. Objective scales are not directly comparable.")
    st.markdown("### Confusion matrices")
    classifier=st.selectbox("Classifier",["M3","M4","M5"],format_func=lambda x:NAMES[x],key="analytics_classifier")
    item=results[classifier.lower()]
    left,right=st.columns(2)
    with left: st.plotly_chart(confusion_chart(item["val_metrics"]["confusion_matrix"],"Validation · threshold 0.50"),width="stretch",key="val_matrix")
    with right: st.plotly_chart(confusion_chart(item["test_metrics"]["confusion_matrix"],"Held-out test · threshold 0.50"),width="stretch",key="test_matrix")
    st.caption("Rows are actual classes; columns are predicted classes. Class 1 means next-month default. M5 stored counts can differ slightly on rerun due to tied distances.")
    st.markdown("### Validation threshold analysis")
    scores,labels=validation_scores(classifier)
    thresholds=np.linspace(.05,.95,19)
    fig=go.Figure()
    for name,fn,color in (("Precision",precision_score,NAVY),("Recall",recall_score,PALE),("F1",f1_score,TEAL)):
        values=[fn(labels,scores>=t,zero_division=0) for t in thresholds]
        fig.add_scatter(x=thresholds,y=values,mode="lines+markers",name=name,line=dict(color=color,width=2))
    fig.add_vline(x=.5,line_dash="dash",line_color="#667D87",annotation_text="Reported 0.50")
    fig.update_xaxes(title="Score threshold",range=[0,1]);fig.update_yaxes(title="Validation metric",range=[0,1])
    st.plotly_chart(plot_style(fig),width="stretch",key="threshold_chart")
    st.caption("Computed from validation rows only. Reported comparisons use threshold 0.50. The separate NBA thresholds of 0.30 and 0.70 were not optimized here.")
    note("<b>Interpretation limits:</b> Scores are not calibrated probabilities; KNN uses neighbor vote fractions. The historical UCI data and arbitrary action thresholds do not support lending decisions or automated customer contact. M2 generalizes poorly and negative repayment forecasts are possible.")


frame,r_data,c_data,results,selection=project_data()
models=model_registry()  # Builds once on startup; page/customer changes reuse fitted models.
with st.sidebar:
    st.markdown("## ◈ CreditFlow")
    st.caption("FINANCIAL ANALYTICS · ACADEMIC DEMO")
    st.divider()
    page=st.radio("Navigate",["Overview","Customer Predictions","Model Comparison","Analytics"],label_visibility="collapsed")
    st.divider()
    st.caption("UCI credit-card clients · 30,000 records")
    st.caption("M2 repayment · M3 default selected on validation")

if page=="Overview": overview(frame,r_data,results,selection)
elif page=="Customer Predictions": customer_page(frame,r_data["ids_test"],models,selection)
elif page=="Model Comparison": comparison_page(results)
else: analytics_page(results,models)
