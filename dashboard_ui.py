"""Shared CreditFlow visual components. All values come from caller data."""

from html import escape

import plotly.graph_objects as go
import streamlit as st

NAVY = "#111827"
PURPLE = "#6D4EDB"
LAVENDER = "#9B83E8"
GREEN = "#22A376"
GRID = "#E5E7EB"
MONTHS = ["Apr", "May", "Jun", "Jul", "Aug", "Sep"]
NAMES = {
    "M1": "M1 · Linear",
    "M2": "M2 · Polynomial",
    "M3": "M3 · Logistic",
    "M4": "M4 · Nonlinear",
    "M5": "M5 · KNN",
}


def stylesheet():
    from common import ROOT

    css = (ROOT / "dashboard.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def brand():
    st.markdown(
        '<div class="cf-brand"><span class="cf-brand-mark"><i></i><i></i><i></i></span>'
        '<span><span class="cf-brand-name">CreditFlow</span><br><span class="cf-brand-sub">Banking Intelligence</span></span></div>',
        unsafe_allow_html=True,
    )


def page_title(title, subtitle):
    st.markdown(f'<div class="cf-page-title">{escape(title)}</div><div class="cf-page-sub">{escape(subtitle)}</div>', unsafe_allow_html=True)


def kpi(label, value, icon="◈", detail="", green=False):
    kind = "green" if green else ""
    detail_html = f'<div class="cf-kpi-detail">{escape(detail)}</div>' if detail else ""
    st.markdown(
        f'<div class="cf-kpi"><span class="cf-kpi-icon {kind}">{escape(icon)}</span><span>'
        f'<div class="cf-kpi-label">{escape(label)}</div><div class="cf-kpi-value">{escape(str(value))}</div>{detail_html}'
        '</span></div>', unsafe_allow_html=True,
    )


def metric_pair(title, left_label, left_value, right_label, right_value):
    st.markdown(
        f'<div class="cf-metric"><div class="cf-metric-title">{escape(title)}</div>'
        '<div class="cf-metric-line">'
        f'<div><div class="cf-metric-label">{escape(left_label)}</div><div class="cf-metric-value">{escape(str(left_value))}</div></div>'
        '<div class="cf-metric-sep"></div>'
        f'<div><div class="cf-metric-label">{escape(right_label)}</div><div class="cf-metric-value dark">{escape(str(right_value))}</div></div>'
        '</div></div>', unsafe_allow_html=True,
    )


def callout(message, kind="info"):
    st.markdown(f'<div class="cf-callout {escape(kind)}">{escape(message)}</div>', unsafe_allow_html=True)


def panel_title(title):
    st.markdown(f'<div class="cf-panel-title">{escape(title)}</div>', unsafe_allow_html=True)


def compact_table(headers, rows, selected=None):
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = ""
    for row in rows:
        row_class = ' class="cf-selected"' if selected and str(row[0]).startswith(selected) else ""
        body += f"<tr{row_class}>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
    st.markdown(f'<div class="cf-table-wrap"><table class="cf-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>',
                unsafe_allow_html=True)


def rank_list(rows, maximum=0.6):
    for rank, (label, score) in enumerate(rows, 1):
        width = min(100, 100 * float(score) / maximum)
        st.markdown(
            f'<div class="cf-rank"><span class="cf-rank-num">{rank}</span>'
            f'<span class="cf-rank-body">{escape(label)}<div class="cf-rank-track"><div class="cf-rank-fill" style="width:{width:.1f}%"></div></div></span>'
            f'<span class="cf-rank-score">{score:.3f}</span></div>', unsafe_allow_html=True,
        )


def plot_style(fig, height=260, y_title=None):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=25, r=8, t=16, b=20),
        font=dict(family="Inter, Arial, sans-serif", size=11, color=NAVY),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", y=1.15, x=0, font=dict(size=10, color="#344054")),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(size=10, color="#475467"),
                     title_font=dict(size=11, color="#344054"))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, title=y_title,
                     tickfont=dict(size=10, color="#475467"), title_font=dict(size=11, color="#344054"))
    return fig


def payment_chart(payments, forecast, height=260):
    fig = go.Figure()
    fig.add_bar(x=MONTHS[:5], y=payments[:5], marker_color=GREEN, name="Observed payment · Apr–Aug")
    fig.add_bar(x=[MONTHS[5]], y=[forecast], marker_color=LAVENDER, name="Forecast · Sep")
    fig.update_layout(bargap=0.22)
    return plot_style(fig, height, "Payment amount (NT$)")
