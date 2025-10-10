from pathlib import Path
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dash import Dash, html, dcc, Input, Output, no_update
from flask import send_from_directory

# ---------- paths ----------
BASE = Path(__file__).resolve().parent
INSIGHT_HTML = BASE / "insight_index.html"
NETWORK_HTML = BASE / "static_network_plotly_signals.html"
REPORTS_DIR = BASE.parent / "reports"
EDGE_DIR = BASE.parent / "edge_visuals"  # <- updated folder name

# Load available CSVs
CANDIDATES = {"predicted_emotions.csv": BASE.parent / "predicted_emotions.csv"}
DATASETS = {name: p for name, p in CANDIDATES.items() if p.exists()}

# ---------- utility functions ----------
def load_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for t in ("timestamp", "time", "date", "datetime", "week", "created_at"):
        if t in df.columns:
            df[t] = pd.to_datetime(df[t], errors="coerce", infer_datetime_format=True)
    return df

def detect_emotion_schema(df: pd.DataFrame):
    preferred = ["emotion", "label", "predicted_emotion", "primary_emotion", "dominant_emotion"]
    for c in preferred:
        if c in df.columns:
            return ("categorical", c)
    for c in df.columns:
        s = df[c]
        if s.dtype == "object" or pd.api.types.is_categorical_dtype(s):
            if 3 <= s.nunique(dropna=True) <= 120:
                return ("categorical", c)
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cand = []
    for c in num_cols:
        s = df[c].dropna()
        if len(s) == 0:
            continue
        q1, q99 = np.nanquantile(s, 0.01), np.nanquantile(s, 0.99)
        if 0.0 <= q1 and q99 <= 1.0:
            cand.append(c)
    if len(cand) >= 5:
        return ("onehot", cand)
    return ("none", None)

def bar_figure_for_emotions(df: pd.DataFrame):
    kind, payload = detect_emotion_schema(df)
    if kind == "categorical":
        col = payload
        top = df[col].astype(str).value_counts().head(15)
        fig = go.Figure(go.Bar(x=top.index.tolist(), y=top.values.tolist(), name=col))
        fig.update_layout(title=f"Top-15 emotions by '{col}'", xaxis_title=col, yaxis_title="Count", height=420)
        return fig, top.index.astype(str).tolist(), ("categorical", col)
    if kind == "onehot":
        cols = payload
        sums = df[cols].sum().sort_values(ascending=False).head(15)
        fig = go.Figure(go.Bar(x=sums.index.tolist(), y=sums.values.tolist(), name="sum"))
        fig.update_layout(title="Top-15 emotions (sum of one-hot/prob columns)", xaxis_title="Emotion", yaxis_title="Sum", height=420)
        return fig, sums.index.astype(str).tolist(), ("onehot", cols)
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    fig = go.Figure()
    if num_cols:
        col = num_cols[0]
        fig.add_trace(go.Histogram(x=df[col], nbinsx=40, name=col))
        fig.update_layout(title=f"Histogram of '{col}'", xaxis_title=col, yaxis_title="Frequency", height=420)
    else:
        fig.update_layout(title="No plottable columns found", height=420)
    return fig, [], ("none", None)

def detect_time_col(df: pd.DataFrame):
    for t in ("timestamp", "time", "date", "datetime", "week", "created_at"):
        if t in df.columns and df[t].notna().sum() > 0:
            return t
    return None

# ---------- edge visuals helpers ----------
def list_edge_files():
    """Return filenames from EDGE_DIR, accepting .html, .htm, or no extension."""
    if not EDGE_DIR.exists():
        return []
    files = []
    for p in EDGE_DIR.iterdir():
        if p.is_file():
            if p.suffix.lower() in {".html", ".htm"} or p.suffix == "":
                files.append(p.name)
    return sorted(files, key=str.lower)

# ---------- tab builders ----------
def render_tab1():
    return html.Div([
        html.H2("SNA Toolbox — Emotions Quick View"),
        html.Div([
            html.Label("Choose dataset"),
            dcc.Dropdown(
                id="ds",
                options=[{"label": k, "value": k} for k in DATASETS.keys()],
                value=next(iter(DATASETS.keys())) if DATASETS else None,
                clearable=False
            ),
        ], style={"maxWidth": "420px"}),
        html.Div([dcc.Graph(id="bar")], style={"marginTop": "12px"}),
        html.Div([
            html.Label("Emotion for time series (optional)"),
            dcc.Dropdown(id="emo", placeholder="Select an emotion after dataset is loaded"),
            dcc.Graph(id="ts"),
        ], style={"marginTop": "12px"})
    ], style={"padding": "12px"})

def render_tab3():
    return html.Div([
        html.Iframe(
            id="network-iframe",
            src="/network/static_network_plotly_signals.html",
            style={"width": "100%", "height": "600px", "border": "none"}
        ),
        html.Hr(),
        html.Div([
            html.Label("Edge visuals"),
            dcc.Dropdown(
                id="edge-select",
                options=[],           # filled by callback below
                value=None,
                placeholder="Select an edge visual HTML…",
                clearable=True,
            )
        ], style={"maxWidth": "520px", "marginBottom": "12px"}),
        html.Iframe(
            id="edge-iframe",
            src="about:blank",
            style={"width": "100%", "height": "800px", "border": "none"}
        )
    ], style={"padding": "12px"})

# ---------- app + routes ----------
app = Dash(__name__, suppress_callback_exceptions=True)
server = app.server

# Serve report files
@server.route("/reports/<path:filename>")
def serve_report(filename):
    return send_from_directory(REPORTS_DIR, filename)

# Serve the insight index under /reports/ so relative links inside it work
@server.route("/reports/insight_index.html")
def serve_insight_index():
    return send_from_directory(BASE, "insight_index.html")

# Serve the static network visualisation page under /network/
@server.route("/network/<path:filename>")
def serve_network(filename):
    return send_from_directory(BASE, filename)

# Serve edge visuals folder under /edge_visuals/
@server.route("/edge_visuals/<path:filename>")
def serve_edge_visual(filename):
    return send_from_directory(EDGE_DIR, filename)

# ---------- layouts ----------
app.validation_layout = html.Div([
    dcc.Tabs(id="tabs", value="tab1", children=[
        dcc.Tab(label="Emotions Quick View", value="tab1"),
        dcc.Tab(label="Organisational Insights Index", value="tab2"),
        dcc.Tab(label="Network Visualisations", value="tab3"),
    ]),
    html.Div(id="tabs-content"),

    # validation content for dynamic IDs
    render_tab1(),
    html.Div([
        html.Iframe(
            id="insight-iframe",
            src="/reports/insight_index.html",
            style={"width": "100%", "height": "800px", "border": "none"}
        )
    ]),
    render_tab3(),
])

# Actual dynamic layout
app.layout = html.Div([
    dcc.Tabs(id="tabs", value="tab1", children=[
        dcc.Tab(label="Emotions Quick View", value="tab1"),
        dcc.Tab(label="Organisational Insights Index", value="tab2"),
        dcc.Tab(label="Network Visualisations", value="tab3"),
    ]),
    html.Div(id="tabs-content")
])

# ---------- tab switcher ----------
@app.callback(Output("tabs-content", "children"), Input("tabs", "value"))
def render_tab(tab):
    if tab == "tab1":
        return render_tab1()
    if tab == "tab2":
        return html.Div([
            html.Iframe(
                id="insight-iframe",
                src="/reports/insight_index.html",
                style={"width": "100%", "height": "800px", "border": "none"}
            )
        ], style={"padding": "12px"})
    # tab3
    return render_tab3()

# ---------- callbacks ----------
@app.callback(
    Output("bar", "figure"),
    Output("emo", "options"),
    Output("emo", "value"),
    Input("ds", "value"),
)
def update_bar(ds_name):
    if not ds_name:
        return go.Figure(), [], None
    path = DATASETS[ds_name]
    df = load_df(path)
    fig, emo_options, _ = bar_figure_for_emotions(df)
    options = [{"label": e, "value": e} for e in emo_options]
    return fig, options, None

@app.callback(
    Output("ts", "figure"),
    Input("ds", "value"),
    Input("emo", "value")
)
def update_ts(ds_name, emotion):
    if not ds_name:
        return go.Figure()
    path = DATASETS[ds_name]
    df = load_df(path)
    tcol = detect_time_col(df)
    if tcol is None:
        fig = go.Figure()
        fig.update_layout(title="(No time column found — skipping time series)", height=360)
        return fig

    kind, payload = detect_emotion_schema(df)
    bin_time = df[tcol].dt.to_period("W").apply(lambda r: r.start_time)

    if emotion is None:
        s = pd.Series(1, index=df.index).groupby(bin_time).sum()
        fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines+markers", name="volume"))
        fig.update_layout(title=f"Overall volume per week — {ds_name}", xaxis_title="Week", yaxis_title="#Rows", height=360)
        return fig

    if kind == "categorical":
        col = payload
        mask = df[col].astype(str) == str(emotion)
        s = pd.Series(1, index=df.index)[mask].groupby(bin_time[mask]).sum()
        fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines+markers", name=emotion))
        fig.update_layout(title=f"Weekly count — '{emotion}'", xaxis_title="Week", yaxis_title="Count", height=360)
        return fig

    if kind == "onehot":
        cols = payload
        if emotion in cols:
            s = df.groupby(bin_time)[emotion].sum()
            fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines+markers", name=emotion))
            fig.update_layout(title=f"Weekly sum — '{emotion}'", xaxis_title="Week", yaxis_title="Sum", height=360)
            return fig

    fig = go.Figure()
    fig.update_layout(title="(Emotion/time schema not found — no time series)", height=360)
    return fig

# Refresh edge dropdown when you switch to the Network tab
@app.callback(
    Output("edge-select", "options"),
    Output("edge-select", "value"),
    Input("tabs", "value"),
)
def refresh_edge_list(tab):
    if tab != "tab3":
        return no_update, no_update
    files = list_edge_files()
    options = [{"label": f, "value": f} for f in files]
    value = files[0] if files else None
    return options, value

# Update edge iframe when selection changes
@app.callback(
    Output("edge-iframe", "src"),
    Input("edge-select", "value"),
)
def update_edge_iframe(filename):
    if filename:
        return f"/edge_visuals/{filename}"
    return "about:blank"

if __name__ == "__main__":
    app.run(debug=True)
