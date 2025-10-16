# ============================
# Reporting from enriched_with_joint_clusters.csv
# ============================
import os, json, re
import pandas as pd
import numpy as np
import jinja2
from pathlib import Path
from datetime import datetime
from textwrap import dedent
from collections import defaultdict, Counter

# ---- paths
ENRICHED_JOINT = "./enriched_with_joint_clusters.csv"
REPORT_DIR     = "./reports"

# ---- tiny helpers
def _gini(x: pd.Series) -> float:
    v = np.sort(np.asarray(x.fillna(0.0)))
    s = v.sum()
    if s <= 0 or v.size == 0: return 0.0
    n = v.size
    return (2*np.arange(1, n+1)*v).sum()/(n*s) - (n+1)/n

def _periods(df: pd.DataFrame):
    return sorted(df["period"].dropna().unique().tolist())

# ---- template & naming
REPORT_TEMPLATE_HTML = dedent("""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{{ title }}</title>
  <style>
    body { font-family: system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif; margin: 24px; color: #111; }
    h1 { margin: 0 0 8px; }
    h2 { margin: 24px 0 8px; border-bottom: 1px solid #eee; padding-bottom: 4px; }
    .muted { color: #666; font-size: 12px; }
    .kpi { display:inline-block; min-width:130px; padding:6px 10px; margin-right:10px; background:#f8f8ff; border-radius:8px; }
    .alert { background:#fffbe6; border:1px solid #ffe3a6; padding:10px; border-radius:8px; margin:8px 0; }
    table { border-collapse:collapse; width:100%; margin-top:5px; }
    th, td { text-align:left; padding:6px; border-bottom:1px solid #eee; font-size:13px; }
    th { background:#fafafa; }
    .mono { font-family: ui-monospace, Menlo, Consolas, monospace; }
    .card { border:1px solid #eee; border-radius:8px; padding:10px; margin-bottom:12px; }
    .pill { background:#eef7ff; color:#003366; border-radius:12px; padding:2px 8px; font-size:12px; }
  </style>
</head>
<body>
  <h1>{{ title }}</h1>
  <div class="muted">Generated: {{ now }} | Period: <b>{{ period }}</b></div>

  <h2>At a glance</h2>
  <div>
    <span class="kpi">Nodes: <b>{{ kpi.nodes }}</b></span>
    <span class="kpi">Edges (≈): <b>{{ kpi.edges }}</b></span>
    <span class="kpi">Clusters: <b>{{ kpi.clusters }}</b></span>
    <span class="kpi">Betweenness Gini: <b>{{ "%.2f"|format(kpi.gini) }}</b></span>
  </div>

  <h2>Alerts</h2>
  {% if alerts %}
    {% for a in alerts %}
      <div class="alert">
        <b>{{ a.type.replace("_", " ").title() }}</b> — {{ a.details }}
        {% if a.node_id %}<div class="muted mono">Node: {{ a.node_id }}</div>{% endif %}
      </div>
    {% endfor %}
  {% else %}
    <p class="muted">No alerts for this period.</p>
  {% endif %}

  <h2>Key People (Top Bottlenecks)</h2>
  <table>
    <thead><tr><th>Node</th><th>Betweenness</th><th>Degree</th><th>Community</th></tr></thead>
    <tbody>
    {% for r in top_bottlenecks %}
      <tr>
        <td class="mono">{{ r.node_id }}</td>
        <td>{{ "%.3f"|format(r.betweenness) }}</td>
        <td>{{ "%.1f"|format(r.degree) }}</td>
        <td>{{ r.community_id }}</td>
      </tr>
    {% endfor %}
    </tbody>
  </table>

  <h2>Behavioural Clusters</h2>
  {% for c in clusters %}
  <div class="card">
    <div><span class="pill">Cluster {{ c.label }}</span> · {{ c.interpretation }}</div>
    <div class="muted">Size: {{ c.size }} nodes{% if c.top_terms %} | Keywords: {{ c.top_terms }}{% endif %}</div>
    {% if c.summary %}<p>{{ c.summary }}</p>{% else %}<p class="muted">No summary available.</p>{% endif %}
  </div>
  {% endfor %}
</body>
</html>
""").strip()

from jinja2 import Environment, select_autoescape
_env = Environment(autoescape=select_autoescape(enabled_extensions=("html",)))
_template = _env.from_string(REPORT_TEMPLATE_HTML)

# ---- simple vocab → label mapping for auto summaries
_LABEL_RULES = {
    "small_talk":[r"\b(hi|hello|thanks|thank|cheers|congrats|welcome|lunch|coffee)\b", r"\b(fyi|cc|bcc)\b"],
    "leadership":[r"\b(announce|resign|promotion|org(ani[sz]e| chart)|reorg|lead(er|ership)|management)\b"],
    "operations":[r"\b(schedule|meeting|logistics|room|travel|booking|deadline|action|follow[- ]?up)\b"],
    "commercial":[r"\b(contract|deal|counterparty|price|invoice|po|purchase|sell|credit|trade|settlement)\b"],
    "external_politics":[r"\b(press|media|politic|election|congress|iraq|bush|clinton|cnn|fox)\b"]
}
_LABEL_TITLES = {
    "small_talk":"Small-talk / casual reconnect → low-stakes chatter",
    "leadership":"Leadership announcements & management changes → executive / structural updates",
    "operations":"Logistics & coordination → operations / scheduling",
    "commercial":"Commercial / deal flow → contracts, pricing, counterparties",
    "external_politics":"Broader political / external commentary → off-topic / culture",
    "_default":"Mixed / uncategorised"
}
CLUSTER_INTERPRET = {
    0:"Small-talk / casual reconnect → low-stakes chatter",
    1:"Leadership announcements & management changes → executive / structural updates",
    2:"Logistics & coordination → operations / scheduling",
    3:"Broader political / external commentary → off-topic / culture",
}

def _cluster_name(label:int) -> str:
    return CLUSTER_INTERPRET.get(int(label), f"Cluster {label}")

def _score_text_bucket(text:str):
    scores = defaultdict(int)
    t = (text or "").lower()
    for label, pats in _LABEL_RULES.items():
        for pat in pats:
            hits = len(re.findall(pat, t))
            if hits: scores[label] += hits
    return scores

def _auto_cluster_summaries(enriched_df: pd.DataFrame, period: str) -> dict:
    """Return {cluster:int -> label:str} using semantic keywords in that period."""
    out = {}
    dfp = enriched_df[enriched_df["period"] == period].copy()
    if "state_label" not in dfp.columns: return out
    # pick a keywords column if present
    kw_col = None
    for c in ["sem_top_terms","top_terms","keywords"]:
        if c in dfp.columns:
            kw_col = c; break
    for cl, g in dfp.groupby("state_label"):
        if pd.isna(cl) or int(cl) < 0: continue
        kw_text = " ".join(g[kw_col].dropna().astype(str).tolist()) if kw_col else ""
        scores = _score_text_bucket(kw_text)
        if scores:
            best = max(scores.items(), key=lambda x: x[1])[0]
            out[int(cl)] = _LABEL_TITLES.get(best, _LABEL_TITLES["_default"])
        else:
            # fallback to showing some keywords
            toks = re.findall(r"[A-Za-z][A-Za-z0-9_\-]{2,}", kw_text.lower())
            top = [w for w,_ in Counter(toks).most_common(12)]
            out[int(cl)] = f"{_LABEL_TITLES['_default']}" + (f" ({', '.join(top[:8])})" if top else "")
    return out

def _compute_org_trends(enriched_df: pd.DataFrame) -> pd.DataFrame:
    if "betweenness" not in enriched_df.columns:
        return pd.DataFrame(columns=["period","betweenness_gini"])
    t = (enriched_df.groupby("period")["betweenness"]
         .apply(_gini).rename("betweenness_gini").reset_index())
    return t

def _ensure_roll_z(enriched_df: pd.DataFrame) -> pd.DataFrame:
    df = enriched_df.copy()
    if "betweenness_z" in df.columns and "eigenvector_z" in df.columns and "degree_z" in df.columns:
        return df
    def rolling_z(s, window=4, min_periods=3):
        m = s.rolling(window, min_periods=min_periods).mean()
        v = s.rolling(window, min_periods=min_periods).std(ddof=0)
        return (s - m) / (v.replace(0, np.nan))
    df["__po"] = df["period"].apply(lambda p: (int(p.split()[0]), int(p.split()[1][1])))
    df = df.sort_values(["node_id","__po"])
    for col in ["degree","betweenness","eigenvector"]:
        if col in df.columns and f"{col}_z" not in df.columns:
            df[f"{col}_z"] = df.groupby("node_id")[col].transform(lambda s: rolling_z(s))
    return df.drop(columns=["__po"])

def _generate_alerts(enriched_df: pd.DataFrame, org_trends: pd.DataFrame) -> pd.DataFrame:
    df = _ensure_roll_z(enriched_df)
    alerts = []
    med_cluster = df.groupby("period")["clustering"].transform("median") if "clustering" in df.columns else pd.Series(index=df.index, dtype=float)
    # rules (lightweight; same spirit as earlier)
    for _, r in df.iterrows():
        p = r["period"]; nid = r["node_id"]
        # leadership shift (proxy: high eigen z)
        if r.get("eigenvector_z", np.nan) >= 1.2:
            alerts.append(dict(period=p, type="leadership_shift", node_id=nid,
                               score=float(r["eigenvector_z"]), details=f"Eigenvector ↑ (z={r['eigenvector_z']:.2f})"))
        # bottleneck
        if r.get("betweenness_z", np.nan) >= 1.6 and (("clustering" in df.columns and r.get("clustering", np.nan) <= med_cluster.loc[r.name]) or "clustering" not in df.columns):
            alerts.append(dict(period=p, type="bottleneck", node_id=nid,
                               score=float(r["betweenness_z"]), details=f"High betweenness (z={r['betweenness_z']:.2f})"))
        # conflict hotspot (if rates available)
        if "conflict_rate" in df.columns and "degree_z" in df.columns:
            if r.get("conflict_rate", 0.0) >= 0.20 and r.get("degree_z", 0.0) >= 0:
                alerts.append(dict(period=p, type="conflict_hotspot", node_id=nid,
                                   score=float(r["conflict_rate"]), details=f"Conflict rate={r['conflict_rate']:.2f}, degree_z={r['degree_z']:.2f}"))
    # org-level gini alert
    for _, row in org_trends.iterrows():
        if row["betweenness_gini"] >= 0.60:
            alerts.append(dict(period=row["period"], type="org_bottleneck_concentration", node_id=None,
                               score=float(row["betweenness_gini"]),
                               details=f"High betweenness concentration (Gini={row['betweenness_gini']:.2f}) → single points of failure risk"))
    if not alerts:
        return pd.DataFrame(columns=["period","type","node_id","score","details"])
    a = pd.DataFrame(alerts)
    a = a.sort_values(["period","type","score"], ascending=[True, True, False]).reset_index(drop=True)
    return a

def _kpis_for_period(df: pd.DataFrame, org_trends: pd.DataFrame, period: str) -> dict:
    gini = float(org_trends.loc[org_trends["period"] == period, "betweenness_gini"].max()) if not org_trends.empty else 0.0
    nodes = df.loc[df["period"] == period, "node_id"].nunique()
    edges_est = int(np.nansum(df.loc[df["period"] == period, "degree"]) / 2) if "degree" in df.columns else 0
    clusters = int(df.loc[df["period"] == period, "state_label"].nunique()) if "state_label" in df.columns else 0
    return dict(nodes=nodes, edges=edges_est, gini=gini, clusters=clusters)

def _top_bottlenecks(df: pd.DataFrame, period: str, k=10):
    cols = ["node_id","betweenness","degree","community_id"]
    avail = [c for c in cols if c in df.columns]
    if not {"node_id","betweenness"}.issubset(set(avail)):
        return []
    tmp = df[df["period"]==period].copy()
    if "degree" not in tmp.columns: tmp["degree"] = 0.0
    if "community_id" not in tmp.columns: tmp["community_id"] = -1
    rows = tmp.nlargest(k, "betweenness")[["node_id","betweenness","degree","community_id"]]
    return rows.to_dict(orient="records")

def _cluster_cards(df: pd.DataFrame, period: str, cluster_summaries: dict):
    cards = []
    dfp = df[df["period"] == period].copy()
    if "state_label" not in dfp.columns: return cards
    # choose a terms col if exists
    terms_col = None
    for c in ["sem_top_terms","top_terms","keywords"]:
        if c in dfp.columns:
            terms_col = c; break
    for label, g in dfp.groupby("state_label"):
        if pd.isna(label): continue
        label = int(label)
        top_terms = ""
        if terms_col and not g[terms_col].dropna().empty:
            top_terms = g[terms_col].dropna().astype(str).head(1).iloc[0]
        cards.append(dict(
            label=label,
            interpretation=_cluster_name(label),
            size=len(g),
            summary=cluster_summaries.get(label, ""),
            top_terms=top_terms
        ))
    cards.sort(key=lambda x: x["label"])
    return cards

def _render_period_html(period: str, df: pd.DataFrame, alerts_df: pd.DataFrame, org_trends: pd.DataFrame, cluster_summaries: dict, title_prefix: str):
    html = _template.render(
        title=f"{title_prefix} — {period}",
        now=datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        period=period,
        kpi=_kpis_for_period(df, org_trends, period),
        alerts=alerts_df[alerts_df["period"]==period].to_dict(orient="records") if not alerts_df.empty else [],
        top_bottlenecks=_top_bottlenecks(df, period),
        clusters=_cluster_cards(df, period, cluster_summaries),
    )
    return html

def _period_filename(period: str) -> str:
    return f"org_insights_{period.replace(' ', '_')}.html"

def _period_jsonname(period: str) -> str:
    return f"org_insights_{period.replace(' ', '_')}.json"

def generate_reports_from_enriched(
    enriched_csv: str = ENRICHED_JOINT,
    report_dir: str = REPORT_DIR,
    title_prefix: str = "Organisational Insights — Executive Report",
    make_index_html: bool = True,
    overrides: dict | None = None
):
    # load enriched
    df = pd.read_csv(enriched_csv, low_memory=False)
    if "period" not in df.columns or "node_id" not in df.columns:
        raise KeyError("enriched file must contain 'period' and 'node_id' columns.")
    Path(report_dir).mkdir(parents=True, exist_ok=True)

    # org trends + alerts (computed from enriched)
    org_trends = _compute_org_trends(df)
    alerts_df  = _generate_alerts(df, org_trends)

    manifest = []
    for period in _periods(df):
        auto = _auto_cluster_summaries(df, period)
        cluster_summaries = {**auto, **(overrides or {})}
        html = _render_period_html(period, df, alerts_df, org_trends, cluster_summaries, title_prefix)

        out_html = os.path.join(report_dir, _period_filename(period))
        with open(out_html, "w", encoding="utf-8") as f:
            f.write(html)

        # sidecar json
        n_alerts = int((alerts_df["period"] == period).sum()) if not alerts_df.empty else 0
        gini_val = float(org_trends.loc[org_trends["period"] == period, "betweenness_gini"].max()) if not org_trends.empty else 0.0
        meta = {
            "period": period,
            "html": out_html,
            "json": os.path.join(report_dir, _period_jsonname(period)),
            "alerts": n_alerts,
            "betweenness_gini": gini_val,
            "cluster_labels": cluster_summaries
        }
        with open(meta["json"], "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        manifest.append(meta)

    # index.json
    index_json = os.path.join(report_dir, "index.json")
    with open(index_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # index.html
    if make_index_html:
        rows = []
        for item in sorted(manifest, key=lambda d: d["period"]):
            rows.append(f"""
            <tr>
              <td>{item['period']}</td>
              <td style="text-align:right">{item.get('alerts', 0)}</td>
              <td style="text-align:right">{item.get('betweenness_gini', 0):.2f}</td>
              <td><a href="{os.path.relpath(item['html'], report_dir)}" target="_blank">Open report</a></td>
            </tr>""")
        index_html = f"""<!doctype html>
<html><head><meta charset="utf-8" />
<title>Organisational Insights — Reports Index</title>
<style>
body {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto; margin: 24px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border-bottom: 1px solid #eee; padding: 10px 8px; }}
th {{ text-align: left; background: #fafafa; }}
</style></head><body>
  <h1>Organisational Insights — Reports Index</h1>
  <div style="color:#666;font-size:12px;">Directory: {report_dir}</div>
  <table>
    <thead><tr><th>Period</th><th style="text-align:right"># Alerts</th><th style="text-align:right">Betweenness Gini</th><th>Report</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</body></html>"""
        with open(os.path.join(report_dir, "index.html"), "w", encoding="utf-8") as f:
            f.write(index_html)

    print(f"✅ Generated {len(manifest)} reports in {report_dir}")
    print(f"• Index JSON: {index_json}")
    if make_index_html:
        print(f"• Index HTML: {os.path.join(report_dir, 'index.html')}")

# --- quick entrypoint to just build reports from the enriched file ---
if __name__ == "__main__":
    if os.path.exists(ENRICHED_JOINT):
        generate_reports_from_enriched()
    else:
        print(f"⚠️ {ENRICHED_JOINT} not found. Run your pipeline to create it first.")
