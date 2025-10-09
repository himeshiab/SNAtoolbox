from pathlib import Path
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dash import Dash, html, dcc, Input, Output

BASE = Path(__file__).resolve().parent

# Your four files (only those that actually exist will appear in the dropdown)
CANDIDATES = {
    "predicted_emotions.csv": BASE.parent / "data" / "processed" / "predicted_emotions.csv",
    "goemotions_1.csv":      BASE.parent / "traning_data" / "goemotions_1.csv",
    "goemotions_2.csv":      BASE.parent / "traning_data" / "goemotions_2.csv",
    "goemotions_3.csv":      BASE.parent / "traning_data" / "goemotions_3.csv",
}
DATASETS = {name: p for name, p in CANDIDATES.items() if p.exists()}

app = Dash(__name__)
server = app.server

def load_df(path: Path) -> pd.DataFrame:
    """Read CSV, normalize column names, and try to parse common time columns."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for t in ("timestamp", "time", "date", "datetime", "week", "created_at"):
        if t in df.columns:
            df[t] = pd.to_datetime(df[t], errors="coerce", infer_datetime_format=True)
    return df

def detect_emotion_schema(df: pd.DataFrame):
    """
    Detect the emotion field pattern.
    Returns ("categorical", column) or ("onehot", columns) or ("none", None)

    - "categorical": there is a single label/emotion column
    - "onehot": there are multiple emotion columns (0/1 or probability-like values)
    - "none": no suitable columns found
    """
    # 1) Prefer explicit categorical columns
    preferred = ["emotion", "label", "predicted_emotion", "primary_emotion", "dominant_emotion"]
    for c in preferred:
        if c in df.columns:
            return ("categorical", c)

    # 2) Otherwise, look for an object/categorical column with a reasonable number of unique values
    for c in df.columns:
        s = df[c]
        if s.dtype == "object" or pd.api.types.is_categorical_dtype(s):
            nunique = s.nunique(dropna=True)
            if 3 <= nunique <= 120:
                return ("categorical", c)

    # 3) Try one-hot / probability columns (many numeric columns whose values mostly lie in [0,1])
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cand = []
    for c in num_cols:
        s = df[c].dropna()
        if len(s) == 0:
            continue
        # Treat as probability/indicator if most values lie in [0,1]; avoid IDs/counts
        q1, q99 = np.nanquantile(s, 0.01), np.nanquantile(s, 0.99)
        if 0.0 <= q1 and q99 <= 1.0:
            cand.append(c)
    if len(cand) >= 5:
        return ("onehot", cand)

    return ("none", None)

def bar_figure_for_emotions(df: pd.DataFrame):
    """Build a Top-15 bar chart for emotions based on detected schema."""
    kind, payload = detect_emotion_schema(df)
    if kind == "categorical":
        col = payload
        top = df[col].astype(str).value_counts().head(15)
        fig = go.Figure(go.Bar(x=top.index.tolist(), y=top.values.tolist(), name=col))
        fig.update_layout(
            title=f"Top-15 emotions by '{col}'",
            xaxis_title=col,
            yaxis_title="Count",
            height=420
        )
        # Also return the candidates for the time-series dropdown
        return fig, top.index.astype(str).tolist(), ("categorical", col)

    if kind == "onehot":
        cols = payload
        sums = df[cols].sum().sort_values(ascending=False).head(15)
        fig = go.Figure(go.Bar(x=sums.index.tolist(), y=sums.values.tolist(), name="sum"))
        fig.update_layout(
            title="Top-15 emotions (sum of one-hot/prob columns)",
            xaxis_title="Emotion",
            yaxis_title="Sum",
            height=420
        )
        return fig, sums.index.astype(str).tolist(), ("onehot", cols)

    # Fallback: if nothing suitable, draw a histogram for a numeric column (to avoid a blank page)
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    fig = go.Figure()
    if num_cols:
        col = num_cols[0]
        fig.add_trace(go.Histogram(x=df[col], nbinsx=40, name=col))
        fig.update_layout(
            title=f"Histogram of '{col}'",
            xaxis_title=col,
            yaxis_title="Frequency",
            height=420
        )
    else:
        fig.update_layout(title="No plottable columns found", height=420)
    return fig, [], ("none", None)

def detect_time_col(df: pd.DataFrame):
    """Return a usable time column if present, otherwise None."""
    for t in ("timestamp", "time", "date", "datetime", "week", "created_at"):
        if t in df.columns and df[t].notna().sum() > 0:
            return t
    return None

app.layout = html.Div([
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

    html.Div([
        dcc.Graph(id="bar"),
    ], style={"marginTop": "12px"}),

    html.Div([
        html.Label("Emotion for time series (optional)"),
        dcc.Dropdown(id="emo", placeholder="Select an emotion after dataset is loaded"),
        dcc.Graph(id="ts"),
    ], style={"marginTop": "12px"})
], style={"fontFamily": "Segoe UI, Roboto, Arial", "padding": "12px"})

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
    fig, emo_options, _schema = bar_figure_for_emotions(df)
    options = [{"label": e, "value": e} for e in emo_options]
    # Default to no selection (let the user pick). If you prefer auto-select: emo_options[0] if emo_options else None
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
    # Aggregate to weekly granularity (works whether your raw data is day/week)
    bin_time = df[tcol].dt.to_period("W").apply(lambda r: r.start_time)

    if emotion is None:
        # No emotion selected: show overall weekly volume
        s = pd.Series(1, index=df.index).groupby(bin_time).sum()
        fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines+markers", name="volume"))
        fig.update_layout(
            title=f"Overall volume per week — {ds_name}",
            xaxis_title="Week",
            yaxis_title="#Rows",
            height=360
        )
        return fig

    if kind == "categorical":
        col = payload
        mask = df[col].astype(str) == str(emotion)
        s = pd.Series(1, index=df.index)[mask].groupby(bin_time[mask]).sum()
        fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines+markers", name=emotion))
        fig.update_layout(
            title=f"Weekly count — '{emotion}'",
            xaxis_title="Week",
            yaxis_title="Count",
            height=360
        )
        return fig

    if kind == "onehot":
        cols = payload
        if emotion in cols:
            s = df.groupby(bin_time)[emotion].sum()
            fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines+markers", name=emotion))
            fig.update_layout(
                title=f"Weekly sum — '{emotion}'",
                xaxis_title="Week",
                yaxis_title="Sum",
                height=360
            )
            return fig

    # Fallback: unsupported schema or the selected emotion column not found
    fig = go.Figure()
    fig.update_layout(title="(Emotion/time schema not found — no time series)", height=360)
    return fig

if __name__ == "__main__":
    app.run(debug=True)
