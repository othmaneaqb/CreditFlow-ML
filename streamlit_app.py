"""CreditFlow: compact SaaS-style dashboard for the verified academic models."""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score

from common import ROOT, load_data, load_task
from dashboard_backend import fitted_models, next_action, predict_row
from dashboard_ui import (
    GREEN, LAVENDER, NAVY, PURPLE, MONTHS, NAMES, brand, callout, kpi,
    compact_table, metric_pair, page_title, panel_title, payment_chart, plot_style, rank_list,
    stylesheet,
)

st.set_page_config(page_title="CreditFlow | Banking Intelligence", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
stylesheet()


@st.cache_data
def project_data():
    frame = load_data().set_index("ID")
    regression, classification = load_task("R"), load_task("C")
    if not np.array_equal(regression["ids_test"], classification["ids_test"]):
        raise RuntimeError("Regression and classification test IDs differ")
    results = json.loads((ROOT / "ml_verification_results.json").read_text(encoding="utf-8"))
    selection = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))
    return frame, regression, classification, results, selection


@st.cache_resource(show_spinner="Preparing the verified models once…")
def model_registry():
    return fitted_models()


@st.cache_data
def validation_scores(member):
    data = load_task("C")
    return fitted_models()[member].predict_score(data["X_val"]), data["y_val"]


@st.cache_data
def regression_errors():
    data = load_task("R")
    predictions = fitted_models()["M2"].predict(data["X_test"])
    return predictions - data["y_test"]


@st.cache_data
def mean_baseline_rmse():
    baseline = pd.read_csv(ROOT / "results" / "regression.csv").iloc[0]
    return float(baseline["rmse"])


def navigate(target):
    st.session_state.page = target


def product_shell():
    current = st.session_state.page
    with st.container(key="cf_topbar"):
        columns = st.columns([1.38, .84, 1.5, 1.34, .85, 1.55], vertical_alignment="center", gap="small")
        with columns[0]: brand()
        for col, label, target in [
            (columns[1], "Overview", "Overview"),
            (columns[2], "Customer Predictions", "Customer Predictions"),
            (columns[3], "Model Comparison", "Model Comparison"),
            (columns[4], "Analytics", "Analytics"),
        ]:
            with col:
                active = current == target or (target == "Customer Predictions" and current == "Customers")
                st.button(label, key=f"top_{target.lower().replace(' ', '_')}", type="primary" if active else "secondary",
                          width="stretch", on_click=navigate, args=(target,))
        with columns[5]:
            st.markdown('<span class="cf-prototype">◇ Academic Prototype</span>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown('<div class="cf-side-label">Main</div>', unsafe_allow_html=True)
        for label, target in [
            ("Overview", "Overview"),
            ("Customers", "Customers"),
            ("Predictions", "Customer Predictions"),
            ("Models", "Model Comparison"),
            ("Analytics", "Analytics"),
        ]:
            st.button(label, key=f"side_{target.lower().replace(' ', '_')}", type="primary" if current == target else "secondary",
                      width="stretch", on_click=navigate, args=(target,))
        st.markdown('<div class="cf-side-divider"></div><div class="cf-side-label">Project info</div>', unsafe_allow_html=True)
        st.caption("▣  UCI Credit Card")
        st.caption("◈  5 ML Models")
        st.caption("▢  2 Prediction Dates")
        st.markdown('<div style="height:4rem"></div><div class="cf-side-note">ⓘ &nbsp;Academic project<br>(not a banking decision system)</div>', unsafe_allow_html=True)


def prediction_for(customer_id, frame, models, regression="M2", classification="M3"):
    row = frame.loc[int(customer_id)].to_dict()
    repayment = predict_row(regression, row, models[regression])["prediction"]
    score = predict_row(classification, row, models[classification])["score"]
    return row, repayment, score


def payment_history(row):
    return [float(row[f"PAY_AMT{i}"]) for i in range(6, 0, -1)]


def overview(frame, regression, results, models, selection):
    page_title("CreditFlow – Project Overview", "Repayment forecasting and next-month default scoring using the official UCI credit-card clients dataset.")
    cols = st.columns([1, 1.3, 1, 1], gap="small")
    cards = [
        ("Customers", f"{len(frame):,}", "♧", "", False),
        ("Train / Validation / Test", f"{len(regression['ids_train']):,} / {len(regression['ids_val']):,} / {len(regression['ids_test']):,}", "▤", "", True),
        ("Repayment model", f"M{selection['regression_member']}", "▣", "Polynomial", False),
        ("Default model", f"M{selection['classification_member']}", "◇", "Logistic", False),
    ]
    for col, args in zip(cols, cards):
        with col: kpi(*args)

    m2, m3 = results["m2"], results["m3"]
    left, right = st.columns(2, gap="small")
    with left:
        metric_pair("↗  Repayment prediction (September)", "Validation RMSE", f"{m2['val_metrics']['rmse']:,.0f} NT$",
                    "Test RMSE", f"{m2['test_metrics']['rmse']:,.0f} NT$")
    with right:
        metric_pair("◇  Default prediction (October)", "Validation F1", f"{m3['val_metrics']['f1']:.3f}",
                    "Test F1", f"{m3['test_metrics']['f1']:.3f}")

    customer = int(regression["ids_test"][0])
    row, forecast, score = prediction_for(customer, frame, models)
    left, right = st.columns([1.38, 1], gap="small")
    with left:
        with st.container(border=True, key="cf_panel_overview_payments"):
            panel_title(f"▥  Payment evolution & September forecast · test ID {customer}")
            st.plotly_chart(payment_chart(payment_history(row), forecast, 255), width="stretch", key="overview_payments")
    with right:
        with st.container(border=True, key="cf_panel_overview_ranking"):
            panel_title("♧  Top classification models · validation F1")
            ranked = sorted(((NAMES[k.upper()], results[k]["val_metrics"]["f1"]) for k in ("m3", "m4", "m5")),
                            key=lambda item: item[1], reverse=True)
            rank_list(ranked)
        with st.container(border=True, key="cf_panel_overview_risk"):
            panel_title(f"◇  Customer risk summary · test ID {customer}")
            st.markdown(f'<span class="cf-mini-label">October default score</span> &nbsp; '
                        f'<span class="cf-badge">{score:.1%} · uncalibrated</span>', unsafe_allow_html=True)

    left, right = st.columns(2, gap="small")
    with left:
        with st.container(border=True, key="cf_panel_overview_action"):
            panel_title("◎  Next Best Action")
            st.markdown(f'<span class="cf-badge green">{next_action(score)}</span>', unsafe_allow_html=True)
            st.caption("Suggested from the October score using the fixed demonstration thresholds.")
    with right:
        with st.container(border=True, key="cf_panel_overview_dates"):
            panel_title("▢  Two different prediction dates")
            st.markdown('<div class="cf-footnote">• September repayment: April–August history → September.<br>• October default: data through September → October.</div>', unsafe_allow_html=True)
    callout("Academic prototype for education. M2 was selected on validation but has weaker test RMSE. Scores are uncalibrated; this is not a banking decision system.")


def customers_page(frame, ids):
    page_title("Customers · Held-out Test Set", "Explore real historical records from the shared 6,000-customer test split.")
    customer = st.selectbox("Search customer ID", [int(i) for i in ids], key="directory_customer")
    row = frame.loc[customer]
    cols = st.columns(4, gap="small")
    for col, args in zip(cols, [
        ("Customer ID", str(customer), "♧", "Test split", False),
        ("Credit limit", f"{row['LIMIT_BAL']:,.0f} NT$", "▣", "Observed", False),
        ("September bill", f"{row['BILL_AMT1']:,.0f} NT$", "▤", "Observed", True),
        ("September payment", f"{row['PAY_AMT1']:,.0f} NT$", "◇", "Observed", True),
    ]):
        with col: kpi(*args)
    with st.container(border=True, key="cf_panel_customer_history"):
        panel_title("Historical bills and payments · observed")
        months = MONTHS
        bills = [row[f"BILL_AMT{i}"] for i in range(6, 0, -1)]
        payments = payment_history(row)
        fig = go.Figure()
        fig.add_bar(x=months, y=payments, name="Observed payment", marker_color=GREEN)
        fig.add_scatter(x=months, y=bills, mode="lines+markers", name="Observed bill", line=dict(color=PURPLE, width=2))
        st.plotly_chart(plot_style(fig, 285, "Amount (NT$)"), width="stretch", key="directory_history")
    st.caption("This is a historical data view. Model inputs exclude demographic attributes and the repayment forecast does not use September outcomes.")
    if st.button("View customer prediction", key="view_customer_prediction", type="primary"):
        st.session_state.customer_id = customer
        navigate("Customer Predictions")
        st.rerun()


def customer_page(frame, ids, models, selection):
    page_title("Customer Predictions", "September repayment estimate and October default score for a held-out customer.")
    select_col, date_r, date_c = st.columns([2.6, 1, 1], gap="small")
    with select_col:
        customer = st.selectbox("Select customer · test set", [int(i) for i in ids], key="customer_id")
    with date_r: kpi("Repayment forecast", "September", "▢", "As of Aug 31")
    with date_c: kpi("Default score", "October", "▢", "As of Sep 30")
    with st.expander("Compare other fitted models"):
        a, b = st.columns(2)
        with a: reg = st.selectbox("Repayment model", ["M2", "M1"], format_func=lambda x: NAMES[x], key="reg_model")
        with b: cls = st.selectbox("Default model", ["M3", "M4", "M5"], format_func=lambda x: NAMES[x], key="cls_model")
        st.caption("M2 and M3 remain the frozen validation-selected demo models.")
    row, forecast, score = prediction_for(customer, frame, models, reg, cls)
    predicted_class = int(score >= .5)
    class_label = "Default" if predicted_class else "No default"
    payments = payment_history(row)
    chart_col, score_col = st.columns([1.7, 1], gap="small")
    with chart_col:
        with st.container(border=True, key="cf_panel_prediction_history"):
            panel_title("▥  Historical payments & September estimate")
            st.plotly_chart(payment_chart(payments, forecast, 295), width="stretch", key="customer_payments")
    with score_col:
        with st.container(border=True, key="cf_panel_prediction_forecast"):
            panel_title("▣  September repayment · forecast")
            st.markdown(f'<div class="cf-big-value green">{forecast:,.0f} NT$</div><div class="cf-mini-label">April–August inputs · {reg}</div>', unsafe_allow_html=True)
            if forecast < 0: callout("Negative raw forecast: a model limitation. No clipping was applied.", "warning")
        with st.container(border=True, key="cf_panel_prediction_score"):
            panel_title("◇  October default · model score")
            st.markdown(f'<div class="cf-big-value">{score:.3f}</div><div class="cf-mini-label">{cls} · uncalibrated · '
                        f'{class_label} (class {predicted_class} at 0.50)</div>', unsafe_allow_html=True)
            st.progress(min(max(float(score), 0.0), 1.0))
            st.markdown('<div class="cf-footnote">0.00 &nbsp; &nbsp; 0.30 &nbsp; &nbsp; 0.70 &nbsp; &nbsp; 1.00</div>', unsafe_allow_html=True)
    with st.container(border=True, key="cf_panel_prediction_action"):
        panel_title("◎  Next Best Action")
        st.markdown(f'<span class="cf-badge green">{next_action(score)}</span>', unsafe_allow_html=True)
        st.caption("Demonstration rule: <0.30 routine follow-up; 0.30–<0.70 reminder; ≥0.70 offer repayment-support contact.")
    if reg != f"M{selection['regression_member']}" or cls != f"M{selection['classification_member']}":
        callout("An alternate model is selected for comparison. Project selections remain M2 and M3 based on validation.")
    with st.expander("Observed bills, payments, and held-out outcomes"):
        history = pd.DataFrame({"Month": MONTHS,
                                "Observed bill (NT$)": [row[f"BILL_AMT{i}"] for i in range(6, 0, -1)],
                                "Observed payment (NT$)": payments}).set_index("Month")
        st.dataframe(history, width="stretch")
        st.write(f"Observed September payment: **{payments[-1]:,.0f} NT$** · Observed October default: **{int(row['default'])}** (1 = default)")
        st.caption("Held-out outcomes are displayed for review and are never used to fit the model or construct this customer's forecast inputs.")
    with st.expander("Explore one feature row · illustrative scenario"):
        st.caption("Starts with this real row. Edits do not change the reported evaluation metrics.")
        with st.form("scenario"):
            values = {}
            groups = [("Limit and repayment status", ["LIMIT_BAL", "PAY_0"] + [f"PAY_{i}" for i in range(2, 7)]),
                      ("Bills", [f"BILL_AMT{i}" for i in range(1, 7)]),
                      ("Payments", [f"PAY_AMT{i}" for i in range(1, 7)])]
            for group, names in groups:
                st.markdown(f"**{group}**")
                cols = st.columns(3)
                for i, name in enumerate(names):
                    values[name] = cols[i % 3].number_input(name, value=float(row[name]), step=1.0, key=f"scenario_{customer}_{name}")
            submitted = st.form_submit_button("Predict this row")
        if submitted:
            r, c = predict_row(reg, values, models[reg]), predict_row(cls, values, models[cls])
            st.success(f"September forecast: {r['prediction']:,.0f} NT$ · October score: {c['score']:.1%} · {next_action(c['score'])}")


def comparison_page(results):
    page_title("Model Comparison", "Five from-scratch models compared on separate regression and classification tasks.")
    left, right = st.columns(2, gap="small")
    with left:
        with st.container(border=True, key="cf_panel_comparison_regression"):
            panel_title("↗  Regression · September repayment")
            rows = []
            for member in ("m1", "m2"):
                result = results[member]
                rows.append({"Model": NAMES[member.upper()],
                             "Val RMSE": result["val_metrics"]["rmse"], "Val MAE": result["val_metrics"]["mae"], "Val R²": result["val_metrics"]["r2"],
                             "Test RMSE": result["test_metrics"]["rmse"], "Test MAE": result["test_metrics"]["mae"], "Test R²": result["test_metrics"]["r2"]})
            reg = pd.DataFrame(rows)
            compact_table(["Model", "Val RMSE", "Val MAE", "Val R²", "Test RMSE", "Test MAE", "Test R²"],
                          [[r["Model"], f'{r["Val RMSE"]:,.0f}', f'{r["Val MAE"]:,.0f}', f'{r["Val R²"]:.3f}',
                            f'{r["Test RMSE"]:,.0f}', f'{r["Test MAE"]:,.0f}', f'{r["Test R²"]:.3f}'] for r in rows], selected="M2")
            st.caption("RMSE and MAE in NT$. M1 uses 15 features; M2 uses 3 selected features.")
    with right:
        with st.container(border=True, key="cf_panel_comparison_classification"):
            panel_title("◇  Classification · October default")
            rows = []
            for member in ("m3", "m4", "m5"):
                result = results[member]
                row = {"Model": NAMES[member.upper()]}
                for prefix, metrics in (("Val", result["val_metrics"]), ("Test", result["test_metrics"])):
                    row.update({f"{prefix} F1": metrics["f1"], f"{prefix} Prec": metrics["precision"],
                                f"{prefix} Recall": metrics["recall"], f"{prefix} Acc": metrics["accuracy"]})
                rows.append(row)
            cls = pd.DataFrame(rows)
            compact_table(["Model", "Val F1", "Val P", "Val R", "Val Acc", "Test F1", "Test P", "Test R", "Test Acc"],
                          [[r["Model"]] + [f'{r[k]:.3f}' for k in ("Val F1", "Val Prec", "Val Recall", "Val Acc",
                                                                    "Test F1", "Test Prec", "Test Recall", "Test Acc")] for r in rows], selected="M3")
            st.caption("Positive class = 1. All classifiers use the 19 canonical classification features.")
    left, right = st.columns(2, gap="small")
    with left:
        with st.container(border=True, key="cf_panel_comparison_rmse"):
            panel_title("▥  RMSE comparison · lower is better")
            fig = go.Figure()
            fig.add_bar(x=reg.Model, y=reg["Val RMSE"], name="Validation", marker_color=GREEN)
            fig.add_bar(x=reg.Model, y=reg["Test RMSE"], name="Test", marker_color=LAVENDER)
            fig.update_layout(barmode="group")
            st.plotly_chart(plot_style(fig, 250, "RMSE (NT$)"), width="stretch", key="reg_compare")
    with right:
        with st.container(border=True, key="cf_panel_comparison_f1"):
            panel_title("▥  F1 comparison · higher is better")
            fig = go.Figure()
            fig.add_bar(x=cls.Model, y=cls["Val F1"], name="Validation", marker_color=GREEN)
            fig.add_bar(x=cls.Model, y=cls["Test F1"], name="Test", marker_color=LAVENDER)
            fig.update_layout(barmode="group")
            fig.update_yaxes(range=[0, .6])
            st.plotly_chart(plot_style(fig, 250, "F1"), width="stretch", key="cls_compare")
    callout(f"M2 was selected by validation RMSE ({results['m2']['val_metrics']['rmse']:,.0f} NT$), but its test RMSE "
            f"({results['m2']['test_metrics']['rmse']:,.0f} NT$) is worse than M1 ({results['m1']['test_metrics']['rmse']:,.0f} NT$) "
            f"and the train-mean baseline ({mean_baseline_rmse():,.0f} NT$). No tuning was performed on test data.", "warning")
    st.caption("M3 is the validation-selected classifier. The stored M5 result has a small nearest-neighbor tie discrepancy on rerun, documented in VERIFICATION.md.")


def confusion_chart(matrix, title):
    z = np.asarray(matrix)
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"],
                               colorscale=[[0, "#f4f0ff"], [1, "#c2b4f5"]], showscale=False,
                               text=z, texttemplate="%{text:,}", textfont=dict(size=12, color=NAVY)))
    fig = plot_style(fig, 260)
    fig.update_layout(title=dict(text=title, font=dict(size=11, color=NAVY), x=0, xanchor="left"),
                      margin=dict(l=25, r=8, t=38, b=20), yaxis_autorange="reversed")
    return fig


def analytics_page(results, models):
    page_title("Analytics", "Training behavior, classification diagnostics, and held-out errors from the real UCI experiment.")
    left, right = st.columns([1, 1], gap="small")
    with left:
        with st.container(border=True, key="cf_panel_analytics_learning"):
            panel_title("⌁  Training convergence")
            learning = st.selectbox("Gradient-descent model", ["M1", "M2", "M3", "M4"], format_func=lambda x: NAMES[x])
            history = models[learning].loss_history
            fig = go.Figure(go.Scatter(x=np.arange(1, len(history) + 1), y=history, mode="lines",
                                       line=dict(color=PURPLE, width=2), name=NAMES[learning]))
            fig.update_xaxes(title="Training update")
            st.plotly_chart(plot_style(fig, 255, "Training objective"), width="stretch", key="learning_curve")
    with right:
        with st.container(border=True, key="cf_panel_analytics_confusion"):
            panel_title("◇  Confusion matrices")
            classifier = st.selectbox("Classifier", ["M3", "M4", "M5"], format_func=lambda x: NAMES[x], key="analytics_classifier")
            item = results[classifier.lower()]
            st.plotly_chart(confusion_chart(item["test_metrics"]["confusion_matrix"], "Test · threshold 0.50"),
                            width="stretch", key="test_matrix")
            with st.expander("View validation confusion matrix"):
                st.plotly_chart(confusion_chart(item["val_metrics"]["confusion_matrix"], "Validation · threshold 0.50"),
                                width="stretch", key="val_matrix")
    left, right = st.columns(2, gap="small")
    with left:
        with st.container(border=True, key="cf_panel_analytics_threshold"):
            panel_title("◎  Validation threshold exploration")
            scores, labels = validation_scores(classifier)
            thresholds = np.linspace(.05, .95, 19)
            fig = go.Figure()
            for name, fn, color in (("Precision", precision_score, PURPLE), ("Recall", recall_score, LAVENDER), ("F1", f1_score, GREEN)):
                fig.add_scatter(x=thresholds, y=[fn(labels, scores >= t, zero_division=0) for t in thresholds],
                                mode="lines+markers", name=name, line=dict(color=color, width=2))
            fig.add_vline(x=.5, line_dash="dash", line_color="#98A2B3")
            fig.update_xaxes(title="Score threshold", range=[0, 1]); fig.update_yaxes(range=[0, 1])
            st.plotly_chart(plot_style(fig, 270, "Validation metric"), width="stretch", key="threshold_chart")
    with right:
        with st.container(border=True, key="cf_panel_analytics_error"):
            panel_title("▥  M2 held-out repayment error")
            errors = regression_errors()
            fig = go.Figure(go.Histogram(x=errors, nbinsx=55, marker_color=LAVENDER, name="Prediction − observed"))
            fig.update_xaxes(title="Prediction minus observed payment (NT$)")
            st.plotly_chart(plot_style(fig, 270, "Customers"), width="stretch", key="error_histogram")
            st.markdown(f'<div class="cf-footnote">Median absolute error: {np.median(np.abs(errors)):,.0f} NT$ · '
                        f'90th percentile: {np.percentile(np.abs(errors), 90):,.0f} NT$ (computed on held-out test rows).</div>',
                        unsafe_allow_html=True)
    callout("Evaluation: the shared stratified split has 19,200 train, 4,800 validation, and 6,000 test customers. Models and preprocessing fit on train only. Validation selects M2/M3; test reports final performance. Scores are uncalibrated and NBA thresholds are demonstration rules.")
    st.caption("M1/M2 training objectives use scaled repayment targets; M2 includes Ridge regularization. M3/M4 use log loss, so the vertical scales are not directly comparable. M5 has no gradient-descent curve. Historical data and arbitrary action thresholds do not support automated banking decisions.")


frame, regression, classification, results, selection = project_data()
if "page" not in st.session_state: st.session_state.page = "Overview"
product_shell()
models = model_registry()  # One initial fit; page and customer changes reuse these objects.

page = st.session_state.page
if page == "Overview": overview(frame, regression, results, models, selection)
elif page == "Customers": customers_page(frame, regression["ids_test"])
elif page == "Customer Predictions": customer_page(frame, regression["ids_test"], models, selection)
elif page == "Model Comparison": comparison_page(results)
else: analytics_page(results, models)
