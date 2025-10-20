#!/usr/bin/env python3
import os
from functools import lru_cache
import numpy as np
import pandas as pd

import dash
from dash import Dash, html, dcc, Input, Output, State, dash_table
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx  # NEW: for the SNA layout

# --------------------------
# Config / input files
# --------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

AI_OUTPUT_DIR = os.path.join(BASE_DIR, "output-data", "ai-outputs")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

CSV_ENRICHED_JOINT = os.path.join(AI_OUTPUT_DIR, "enriched_with_joint_clusters.csv")
CSV_ENRICHED = os.path.join(AI_OUTPUT_DIR, "enriched_with_clusters.csv")
CSV_SIGNALS = os.path.join(AI_OUTPUT_DIR, "signals_node_period.csv")
CSV_NODE_METRICS = os.path.join(REPORTS_DIR, "node_metrics.csv")

APP_TITLE = "Organisational Insights — Interactive Reports"
DEFAULT_K = 4

# --------------------------
# Helpers
# --------------------------
def period_sort_key(p: str):
    y, q = p.split()
    return (int(y), int(q[1]))


def gini(arr) -> float:
    x = np.asarray(arr, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return 0.0
    x = np.sort(x)
    s = x.sum()
    if s == 0:
        return 0.0
    n = x.size
    return (2 * np.arange(1, n + 1) * x).sum() / (n * s) - (n + 1) / n


ALERTS_CFG = dict(
    BETWEEN_Z_THR=1.6,
    LEAD_Z_THR=1.2,
    CONFLICT_Z_THR=1.5,
    DEGREE_LOW_Z=-0.5,
    DISENG_Z_THR=1.5,
    ORG_GINI_THR=0.60,
)

# --------------------------
# Load data (with caching)
# --------------------------
@lru_cache(maxsize=1)
def load_frames():
    if os.path.exists(CSV_ENRICHED_JOINT):
        enriched = pd.read_csv(CSV_ENRICHED_JOINT)
        used = CSV_ENRICHED_JOINT
    elif os.path.exists(CSV_ENRICHED):
        enriched = pd.read_csv(CSV_ENRICHED)
        used = CSV_ENRICHED
    else:
        raise FileNotFoundError(
            f"Missing enriched CSV in {AI_OUTPUT_DIR}"
        )

    for c in ["period", "node_id"]:
        if c in enriched.columns:
            enriched[c] = enriched[c].astype(str)
    for c in [col for col in enriched.columns if col.endswith("_z")]:
        enriched[c] = enriched[c].fillna(0.0)

    signals = pd.read_csv(CSV_SIGNALS) if os.path.exists(CSV_SIGNALS) else pd.DataFrame()
    if not signals.empty:
        signals["period"] = signals["period"].astype(str)
        signals["node_id"] = signals["node_id"].astype(str)

    node_metrics = pd.read_csv(CSV_NODE_METRICS) if os.path.exists(CSV_NODE_METRICS) else pd.DataFrame()
    if not node_metrics.empty:
        node_metrics["period"] = node_metrics["period"].astype(str)
        node_metrics["node_id"] = node_metrics["node_id"].astype(str)

    if "betweenness" in enriched.columns:
        org_trends = (
            enriched.groupby("period")["betweenness"]
            .apply(gini)
            .rename("betweenness_gini")
            .reset_index()
        )
    else:
        org_trends = pd.DataFrame(columns=["period", "betweenness_gini"])

    periods = sorted(enriched["period"].dropna().unique().tolist(), key=period_sort_key)

    return enriched, signals, node_metrics, org_trends, periods, used


# --------------------------
# Derivations
# --------------------------
def kpis_for_period(enriched: pd.DataFrame, org_trends: pd.DataFrame, p: str):
    dfp = enriched[enriched["period"] == p]
    nodes = dfp["node_id"].nunique()
    edges_est = float(dfp["degree"].fillna(0).sum()) / 2.0
    label_col = "state_label_joint" if "state_label_joint" in dfp.columns else "state_label"
    clusters = int(dfp[label_col].nunique()) if label_col in dfp.columns else 0
    gini_val = 0.0
    if not org_trends.empty and p in org_trends["period"].values:
        gini_val = float(org_trends.loc[org_trends["period"] == p, "betweenness_gini"].values[0])
    return dict(nodes=nodes, edges=int(round(edges_est)), clusters=clusters, gini=gini_val)


def sentiment_counts_for_period(signals: pd.DataFrame, p: str) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame(columns=["Signal", "Count"])
    dfp = signals[signals["period"] == p]
    cols = ["positive_engagement", "conflict", "stress_burnout", "disengagement"]
    present = [c for c in cols if c in dfp.columns]
    if not present:
        return pd.DataFrame(columns=["Signal", "Count"])
    data = [{"Signal": c, "Count": int(dfp[c].sum())} for c in present]
    return pd.DataFrame(data)


def compute_alerts_for_period(enriched: pd.DataFrame, p: str, cfg=ALERTS_CFG):
    df = enriched[enriched["period"] == p].copy()
    alerts = []

    if "conflict_z" in df.columns:
        conf_hot = df[(df["conflict_z"] >= cfg["CONFLICT_Z_THR"]) & (df["degree_z"] >= 0)]
        for _, r in conf_hot.iterrows():
            rate = r.get("conflict_rate", np.nan)
            details = f"Conflict rate={rate:.2f}, degree_z={r.get('degree_z',0):.2f}" if not pd.isna(rate) else f"Conflict spike (z={r.get('conflict_z',0):.2f})"
            alerts.append(dict(type="Conflict Hotspot", node_id=r["node_id"], details=details))

    if "eigenvector_z" in df.columns:
        lead = df[(df["eigenvector_z"] >= cfg["LEAD_Z_THR"])]
        for _, r in lead.iterrows():
            alerts.append(dict(type="Leadership Shift", node_id=r["node_id"], details=f"Eigenvector ↑ (z={r.get('eigenvector_z',0):.2f})"))

    g = gini(df["betweenness"].fillna(0).values) if "betweenness" in df.columns else 0.0
    if g >= cfg["ORG_GINI_THR"]:
        alerts.append(dict(type="Org Bottleneck Concentration", node_id="", details=f"High betweenness concentration (Gini={g:.2f}) → single points of failure risk"))

    out = pd.DataFrame(alerts)
    if not out.empty:
        out.insert(0, "period", p)
    return out


def top_bottlenecks_table(node_metrics: pd.DataFrame, p: str, k: int = 10):
    if node_metrics.empty:
        return pd.DataFrame(columns=["node_id", "betweenness", "degree", "community_id"])
    need = ["node_id", "betweenness", "degree", "community_id"]
    if not set(need).issubset(node_metrics.columns):
        return pd.DataFrame(columns=need)
    dfp = node_metrics[node_metrics["period"] == p]
    if dfp.empty:
        return pd.DataFrame(columns=need)
    return dfp[need].nlargest(k, "betweenness")


def cluster_size_series(enriched: pd.DataFrame, p: str):
    label_col = "state_label_joint" if "state_label_joint" in enriched.columns else "state_label"
    dfp = enriched[enriched["period"] == p]
    if dfp.empty or label_col not in dfp.columns:
        return pd.Series(dtype=int)
    s = dfp[label_col].astype(int).value_counts().sort_index()
    s.index.name = "cluster"
    return s


def nodes_for_cluster(enriched: pd.DataFrame, p: str, cluster_label: int):
    label_col = "state_label_joint" if "state_label_joint" in enriched.columns else "state_label"
    dfp = enriched[(enriched["period"] == p) & (enriched[label_col] == cluster_label)].copy()
    keep = [
        "node_id", "degree", "betweenness", "eigenvector", "clustering",
        "positive_engagement_rate", "conflict_rate", "stress_burnout_rate", "disengagement_rate"
    ]
    keep = [c for c in keep if c in dfp.columns]
    out = dfp[keep].sort_values("betweenness", ascending=False)
    return out

# ===========================================================
# ==========  DASH APP FACTORY (Flask-integrated) ============
# ===========================================================
def init_reporting_dash(server):
    """Attach the reporting Dash app to an existing Flask server."""
    enriched, signals, node_metrics, org_trends, periods, used_file = load_frames()

    dash_app = Dash(
        __name__,
        server=server,
        url_base_pathname="/org_insights/",
        title=APP_TITLE,
        suppress_callback_exceptions=True
    )

    # ---------------- Layout ----------------
    dash_app.layout = html.Div([
        html.H2(APP_TITLE),
        html.Div(f"Data source: {used_file}", style={"color": "#666", "fontSize": "12px"}),

        html.Div([
            html.Div("Select period:", style={"fontWeight": 600, "marginRight": "8px"}),
            dcc.Dropdown(
                id="period-dd",
                options=[{"label": p, "value": p} for p in periods],
                value=periods[-1] if periods else None,
                clearable=False,
                style={"minWidth": "220px"}
            ),
        ], style={"display": "flex", "gap": "6px", "alignItems": "center", "margin": "12px 0 16px"}),

        html.Div(id="kpi-cards", style={"display": "grid", "gridTemplateColumns": "repeat(4, minmax(160px,1fr))", "gap": "10px"}),

        html.Div([
            html.H3("Sentiment counts (per period)"),
            dash_table.DataTable(
                id="sentiment-table",
                columns=[{"name": "Signal", "id": "Signal"}, {"name": "Count", "id": "Count"}],
                data=[],
                style_table={"maxWidth": "420px"},
                style_cell={"fontSize": "13px", "padding": "6px"},
            )
        ], style={"marginTop": "10px"}),

        html.Div([
            html.Div([
                html.H3("Alerts"),
                dash_table.DataTable(
                    id="alerts-table",
                    columns=[{"name": c, "id": c} for c in ["type", "node_id", "details"]],
                    data=[], page_size=8,
                    style_table={"overflowX": "auto"},
                    style_cell={"fontSize": "13px", "padding": "6px"},
                    row_selectable="single"
                ),
                html.Div(id="alert-detail", style={"marginTop": "8px", "fontSize": "13px", "color": "#333"})
            ], style={"flex": "1"}),

            html.Div([
                html.H3("Top bottlenecks"),
                dash_table.DataTable(
                    id="bottlenecks-table",
                    columns=[{"name": c, "id": c} for c in ["node_id", "betweenness", "degree", "community_id"]],
                    data=[], page_size=8,
                    style_table={"overflowX": "auto"},
                    style_cell={"fontSize": "13px", "padding": "6px"},
                )
            ], style={"flex": "1"})
        ], style={"display": "flex", "gap": "16px", "marginTop": "12px"}),

        html.H3("Behavioural clusters"),
        html.Div([
            dcc.Graph(id="cluster-pie", style={"flex": "0 0 420px"}, config={"displayModeBar": False}),
            html.Div(id="cluster-right", style={"flex": "1"})
        ], style={"display": "flex", "gap": "16px", "marginTop": "10px"})
    ], style={"maxWidth": "1200px", "margin": "18px auto", "padding": "0 10px"})

    # ---------------- Callbacks ----------------
    @dash_app.callback(
        Output("kpi-cards", "children"),
        Output("sentiment-table", "data"),
        Output("alerts-table", "data"),
        Output("bottlenecks-table", "data"),
        Input("period-dd", "value")
    )
    def update_period_view(period):
        if not period:
            from dash import no_update
            return no_update, [], [], []
        kpi = kpis_for_period(enriched, org_trends, period)
        cards = [
            html.Div([
                html.Div(label, style={"color": "#666", "fontSize": "12px"}),
                html.Div(str(val), style={"fontSize": "22px", "fontWeight": 700})
            ], style={"border": "1px solid #eee", "borderRadius": "10px", "padding": "10px", "background": "#fafafa"})
            for label, val in [
                ("Nodes", kpi["nodes"]),
                ("Edges (est.)", kpi["edges"]),
                ("Clusters", kpi["clusters"]),
                ("Betweenness Gini", f"{float(kpi.get('gini', 0)):0.2f}")
            ]
        ]
        sent_df = sentiment_counts_for_period(signals, period)
        sent_data = sent_df.to_dict("records") if not sent_df.empty else []
        alerts_df = compute_alerts_for_period(enriched, period)
        alerts_data = alerts_df[["type", "node_id", "details"]].to_dict("records") if not alerts_df.empty else []
        bott_df = top_bottlenecks_table(node_metrics if not node_metrics.empty else enriched, period)
        bott_data = bott_df.to_dict("records") if not bott_df.empty else []
        return cards, sent_data, alerts_data, bott_data

    return dash_app


# --------------------------
# Debug standalone run
# --------------------------
if __name__ == "__main__":
    from flask import Flask
    flask_app = Flask(__name__)
    init_reporting_dash(flask_app)
    flask_app.run(debug=True, host="0.0.0.0", port=5000)
