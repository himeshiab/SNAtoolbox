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
CSV_ENRICHED_JOINT = "./enriched_with_joint_clusters.csv"
CSV_ENRICHED       = "./enriched_with_clusters.csv"
CSV_SIGNALS        = "./signals_node_period.csv"
CSV_NODE_METRICS   = "./node_metrics.csv"

APP_TITLE = "Organisational Insights — Interactive Reports"
DEFAULT_K = 4  # for legends; not used for clustering itself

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
    # enriched (prefer joint)
    if os.path.exists(CSV_ENRICHED_JOINT):
        enriched = pd.read_csv(CSV_ENRICHED_JOINT)
        used = CSV_ENRICHED_JOINT
    elif os.path.exists(CSV_ENRICHED):
        enriched = pd.read_csv(CSV_ENRICHED)
        used = CSV_ENRICHED
    else:
        raise FileNotFoundError("Missing enriched CSV. Expected enriched_with_joint_clusters.csv or enriched_with_clusters.csv")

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
    edges_est = float(dfp["degree"].fillna(0).sum()) / 2.0  # degree is weighted degree (sum of weights)
    label_col = "state_label_joint" if "state_label_joint" in dfp.columns else "state_label"
    clusters = int(dfp[label_col].nunique()) if label_col in dfp.columns else 0
    gini_val = 0.0
    if not org_trends.empty and p in org_trends["period"].values:
        gini_val = float(org_trends.loc[org_trends["period"] == p, "betweenness_gini"].values[0])
    return dict(nodes=nodes, edges=int(round(edges_est)), clusters=clusters, gini=gini_val)

def sentiment_counts_for_period(signals: pd.DataFrame, p: str) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame(columns=["Signal","Count"])
    dfp = signals[signals["period"] == p]
    cols = ["positive_engagement", "conflict", "stress_burnout", "disengagement"]
    present = [c for c in cols if c in dfp.columns]
    if not present:
        return pd.DataFrame(columns=["Signal","Count"])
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
        return pd.DataFrame(columns=["node_id","betweenness","degree","community_id"])
    need = ["node_id","betweenness","degree","community_id"]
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
    keep = ["node_id", "degree", "betweenness", "eigenvector", "clustering",
            "positive_engagement_rate","conflict_rate","stress_burnout_rate","disengagement_rate"]
    keep = [c for c in keep if c in dfp.columns]
    out = dfp[keep].sort_values("betweenness", ascending=False)
    return out

# --------- NEW: SNA from behavioural clusters via kNN in feature space ---------
def _cluster_feature_matrix(enriched: pd.DataFrame, p: str, cluster_label: int) -> pd.DataFrame:
    label_col = "state_label_joint" if "state_label_joint" in enriched.columns else "state_label"
    dfp = enriched[(enriched["period"] == p) & (enriched[label_col] == cluster_label)].copy()
    # use same families of features as clustering (z-scores + rates + semantics if present)
    sna_z  = [c for c in dfp.columns if c.endswith("_z")]
    rates  = [c for c in ["positive_engagement_rate","conflict_rate","stress_burnout_rate","disengagement_rate"] if c in dfp.columns]
    sems   = [c for c in dfp.columns if c.startswith("sem_")]
    feats  = sna_z + rates + sems
    if not feats:
        return pd.DataFrame(columns=["node_id"])  # fallback
    X = dfp[["node_id"] + feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X

def _knn_edges_from_features(df_feats: pd.DataFrame, k: int = 3):
    """
    Build undirected k-NN edges among rows (excluding self).
    Returns list of (u, v).
    """
    if df_feats.empty:
        return []
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors
    node_ids = df_feats["node_id"].tolist()
    X = df_feats.drop(columns=["node_id"]).values
    Xs = StandardScaler().fit_transform(X)
    k_eff = min(k+1, max(2, len(node_ids)))  # +1 for self; cap
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(Xs)
    dists, idxs = nn.kneighbors(Xs)
    edges = set()
    for i, neigh in enumerate(idxs):
        u = node_ids[i]
        for j in neigh:
            if i == j:
                continue
            v = node_ids[j]
            a, b = (u, v) if u < v else (v, u)
            edges.add((a, b))
    return list(edges)

def make_cluster_network_figure(enriched: pd.DataFrame, p: str, cluster_label: int, k_nn: int = 3) -> go.Figure:
    feats = _cluster_feature_matrix(enriched, p, cluster_label)
    if feats.empty or len(feats) < 2:
        fig = go.Figure()
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=420)
        return fig

    nodes = feats["node_id"].tolist()
    edges = _knn_edges_from_features(feats, k=k_nn)

    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)

    # Layout (spring)
    pos = nx.spring_layout(G, seed=42, k=None)  # auto-k

    # Node attributes for size/color (use betweenness as size if available)
    dfp = enriched[(enriched["period"] == p) & (enriched[("state_label_joint" if "state_label_joint" in enriched.columns else "state_label")] == cluster_label)]
    bet_map = {r["node_id"]: float(r.get("betweenness", 0.0)) for _, r in dfp.iterrows()}
    deg_map = dict(G.degree())
    sizes = []
    colors = []
    for n in G.nodes():
        # size by betweenness (fallback to degree)
        size = 10 + 30 * (bet_map.get(n, 0.0) / (max(bet_map.values()) + 1e-9)) if bet_map else 10 + 2*deg_map.get(n, 1)
        sizes.append(size)
        colors.append(deg_map.get(n, 1))

    # Edge traces
    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=1),
        hoverinfo="none",
        mode="lines",
        name="edges"
    )

    # Node trace
    node_x, node_y, texts = [], [], []
    for n in G.nodes():
        x, y = pos[n]
        node_x.append(x); node_y.append(y)
        texts.append(n)
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        textposition="top center",
        textfont=dict(size=10),
        text=[None]*len(texts),  # hide labels by default; keep hover clean
        hovertext=texts,
        hoverinfo="text",
        marker=dict(size=sizes),
        name="nodes"
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=f"Cluster {cluster_label} — kNN SNA (feature-space)",
        margin=dict(l=0, r=0, t=28, b=0),
        showlegend=False,
        height=420,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False)
    )
    return fig

# --------------------------
# Dash app
# --------------------------
enriched, signals, node_metrics, org_trends, periods, used_file = load_frames()

app = Dash(__name__, title=APP_TITLE)
app.layout = html.Div([
    html.Div([
        html.H2(APP_TITLE, style={"margin": 0}),
        html.Div(f"Data source: {used_file}", style={"color":"#666", "fontSize":"12px"}),
    ], style={"display":"flex","justifyContent":"space-between","alignItems":"baseline"}),

    html.Div([
        html.Div("Select period:", style={"fontWeight":600, "marginRight":"8px"}),
        dcc.Dropdown(
            id="period-dd",
            options=[{"label": p, "value": p} for p in periods],
            value=periods[-1] if periods else None,
            clearable=False,
            style={"minWidth":"220px"}
        ),
    ], style={"display":"flex","gap":"6px","alignItems":"center","margin":"12px 0 16px"}),

    # KPI cards
    html.Div(id="kpi-cards", style={"display":"grid","gridTemplateColumns":"repeat(4, minmax(160px,1fr))","gap":"10px"}),

    # Sentiment table (instead of bar)
    html.Div([
        html.H3("Sentiment counts (per period)"),
        dash_table.DataTable(
            id="sentiment-table",
            columns=[{"name":"Signal","id":"Signal"},{"name":"Count","id":"Count"}],
            data=[],
            style_table={"maxWidth":"420px"},
            style_cell={"fontSize":"13px","padding":"6px"},
        )
    ], style={"marginTop":"10px"}),

    # Alerts + drilldown
    html.Div([
        html.Div([
            html.H3("Alerts"),
            dash_table.DataTable(
                id="alerts-table",
                columns=[{"name": c, "id": c} for c in ["type","node_id","details"]],
                data=[],
                page_size=8,
                style_table={"overflowX":"auto"},
                style_cell={"fontSize":"13px","padding":"6px"},
                row_selectable="single"
            ),
            html.Div(id="alert-detail", style={"marginTop":"8px", "fontSize":"13px", "color":"#333"})
        ], style={"flex":"1"}),

        html.Div([
            html.H3("Top bottlenecks (by betweenness)"),
            dash_table.DataTable(
                id="bottlenecks-table",
                columns=[{"name": c, "id": c} for c in ["node_id","betweenness","degree","community_id"]],
                data=[],
                page_size=8,
                style_table={"overflowX":"auto"},
                style_cell={"fontSize":"13px","padding":"6px"},
            )
        ], style={"flex":"1"})
    ], style={"display":"flex","gap":"16px","marginTop":"12px","alignItems":"flex-start"}),

    # Cluster explorer
    html.Div([
        html.H3("Behavioural clusters"),
        html.Div([
            dcc.Graph(id="cluster-pie", style={"flex":"0 0 420px"}, config={"displayModeBar": False}),
            html.Div(id="cluster-right", style={"flex":"1"})
        ], style={"display":"flex","gap":"16px"})
    ], style={"marginTop":"12px"})
], style={"maxWidth":"1200px","margin":"18px auto","padding":"0 10px","fontFamily":"system-ui, -apple-system, Segoe UI, Roboto, Arial"})

# --------------------------
# Callbacks
# --------------------------
@app.callback(
    Output("kpi-cards","children"),
    Output("sentiment-table","data"),
    Output("alerts-table","data"),
    Output("bottlenecks-table","data"),
    Input("period-dd","value")
)
def update_period_view(period):
    if not period:
        return dash.no_update, [], [], []

    # KPIs
    kpi = kpis_for_period(enriched, org_trends, period)
    cards = []
    for label, val in [("Nodes", kpi["nodes"]),
                       ("Edges (est.)", kpi["edges"]),
                       ("Clusters", kpi["clusters"]),
                       ("Betweenness Gini", f"{kpi['gini']:.2f}")]:
        cards.append(html.Div([
            html.Div(label, style={"color":"#666","fontSize":"12px"}),
            html.Div(str(val), style={"fontSize":"22px","fontWeight":700})
        ], style={"border":"1px solid #eee","borderRadius":"10px","padding":"10px","background":"#fafafa"}))

    # Sentiment table
    sent_df = sentiment_counts_for_period(signals, period)
    sent_data = sent_df.to_dict("records") if not sent_df.empty else []

    # Alerts (recompute from enriched)
    alerts_df = compute_alerts_for_period(enriched, period)
    alerts_data = alerts_df[["type","node_id","details"]].to_dict("records") if not alerts_df.empty else []

    # Top bottlenecks
    bott_df = top_bottlenecks_table(node_metrics if not node_metrics.empty else enriched, period)
    bott_data = bott_df.to_dict("records") if not bott_df.empty else []

    return cards, sent_data, alerts_data, bott_data

@app.callback(
    Output("alert-detail","children"),
    Input("alerts-table","selected_rows"),
    State("alerts-table","data"),
    State("period-dd","value")
)
def on_alert_select(selected_rows, rows, period):
    if not rows or selected_rows is None or len(selected_rows)==0:
        return ""
    row = rows[selected_rows[0]]
    t = row.get("type")
    node = row.get("node_id")
    details = row.get("details","")

    if t in ("Conflict Hotspot", "Leadership Shift") and node:
        dfp = enriched[(enriched["period"] == period) & (enriched["node_id"] == node)]
        if not dfp.empty:
            deg = float(dfp["degree"].iloc[0]) if "degree" in dfp else float("nan")
            bet = float(dfp["betweenness"].iloc[0]) if "betweenness" in dfp else float("nan")
            pe  = float(dfp.get("positive_engagement_rate", pd.Series([np.nan])).iloc[0])
            cf  = float(dfp.get("conflict_rate", pd.Series([np.nan])).iloc[0])
            sb  = float(dfp.get("stress_burnout_rate", pd.Series([np.nan])).iloc[0])
            dg  = float(dfp.get("disengagement_rate", pd.Series([np.nan])).iloc[0])
            return html.Div([
                html.Div([html.B("Node: "), html.Code(node)]),
                html.Div(details, style={"margin":"4px 0 6px"}),
                html.Div(f"degree={deg:.1f} | betweenness={bet:.3f} | pe={pe:.2f} cf={cf:.2f} sb={sb:.2f} dg={dg:.2f}",
                         style={"fontFamily":"ui-monospace, Menlo, Consolas, monospace", "fontSize":"12px", "color":"#444"})
            ])
    return html.Div(details)

@app.callback(
    Output("cluster-pie","figure"),
    Output("cluster-right","children"),
    Input("period-dd","value"),
    Input("cluster-pie","clickData")
)
def update_clusters(period, click):
    if not period:
        return go.Figure(), html.Div()

    s = cluster_size_series(enriched, period)
    if s.empty:
        fig = go.Figure()
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=320)
        return fig, html.Div("No clusters for this period.", style={"color":"#666"})

    # Pie chart (clickable)
    fig = px.pie(
        values=s.values,
        names=[str(i) for i in s.index.tolist()],
        title=None,
        hole=0.45
    )
    fig.update_traces(textposition="inside", textinfo="label+percent")
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=360)

    # Which cluster selected?
    selected = None
    if click and click.get("points"):
        try:
            selected = int(float(click["points"][0].get("label")))
        except Exception:
            selected = None

    right_children = []
    right_children.append(html.Div("Click a slice to explore nodes and network.", style={"fontSize":"12px","color":"#666","marginBottom":"8px"}))

    if selected is not None:
        nodes_df = nodes_for_cluster(enriched, period, selected)
        right_children.append(html.Div(f"Cluster {selected} — {len(nodes_df)} nodes", style={"fontWeight":600,"margin":"6px 0"}))
        # Nodes table
        if not nodes_df.empty:
            right_children.append(dash_table.DataTable(
                columns=[{"name": c, "id": c} for c in nodes_df.columns],
                data=nodes_df.to_dict("records"),
                page_size=8,
                style_table={"overflowX":"auto"},
                style_cell={"fontSize":"13px","padding":"6px"},
            ))
        else:
            right_children.append(html.Div(f"No nodes for cluster {selected}.", style={"color":"#666"}))
        # SNA network (kNN)
        right_children.append(html.Div(style={"height":"8px"}))
        right_children.append(dcc.Graph(
            figure=make_cluster_network_figure(enriched, period, selected, k_nn=3),
            config={"displayModeBar": False},
            style={"height":"440px"}
        ))

    return fig, html.Div(right_children)

# --------------------------
# Main
# --------------------------
if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)
