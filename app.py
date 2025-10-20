import os
import re
import subprocess
from functools import lru_cache
from io import StringIO
from pathlib import Path
from html import unescape

import pandas as pd
from flask import Flask, render_template, jsonify, url_for, request

from modules.ai.reporting import init_reporting_dash

BASE = Path(__file__).resolve().parent

METRICS_PATH = BASE / "modules" / "metrics" / "output_metrics.csv"
REPORTS_DIR = BASE / "reports" / "period_reports"
EDGE_VIS_DIR = BASE / "modules" / "visualization" / "edge_visuals"
NODE_METRICS_PATHS = [
    BASE / "output-data" / "ai-outputs" / "node_metrics.csv",
    BASE / "reports" / "node_metrics.csv",
]

app = Flask(__name__, template_folder="templates", static_folder="static")

ASSET_VERSION = os.environ.get("ASSET_VERSION")
STATIC_ROOT = Path(app.static_folder or BASE / "static")


@app.context_processor
def inject_asset_url():
    @lru_cache(maxsize=None)
    def _asset_signature(path: str):
        # Environment variable wins if provided so deployments can bust caches explicitly.
        if ASSET_VERSION:
            return ASSET_VERSION

        candidate = STATIC_ROOT / path
        if candidate.exists():
            try:
                stamp = int(candidate.stat().st_mtime)
            except OSError:
                # If stat fails we just skip adding a signature.
                return None
            return str(stamp)
        return None

    def asset_url(path: str) -> str:
        signature = _asset_signature(path)
        if signature is None:
            return url_for("static", filename=path)
        return url_for("static", filename=path, v=signature)

    return {"asset_url": asset_url}

# Mount the Dash dashboard inside Flask
init_reporting_dash(app)

# ----------------------------------------
# Mount Dash app for network visualizations
# ----------------------------------------
try:
    from modules.visualization.app_dash import init_dash
    dash_app = init_dash(app)  # attaches Dash to existing Flask app under a prefix
    print("✅ Dash visualization app mounted at /network_dashboard/")
except Exception as e:
    print(f"⚠️ Dash integration skipped or failed: {e}")

# Registry of admin modules (UI + API wiring)
MODULE_ORDER = [
    "preprocessing",
    "privacy",
    "network_construction",
    "network_metrics",
    "ai_module",
    "reporting",
    "visualisation",
]

MODULE_REGISTRY = {
    "preprocessing": {
        "title": "Preprocessing",
        "subtitle": "clean raw message metadata",
        "cta": "Run module",
        "script": BASE / "modules" / "preprocessing" / "Preprocessing_Notebook.py",
        "preview": BASE / "output-data" / "messages_preprocessed_raw_ids.csv",
    },
    "privacy": {
        "title": "Privacy",
        "subtitle": "apply masking policies",
        "cta": "Run anonymisation",
        "script": BASE / "modules" / "preprocessing" / "Privacy_Notebook.py",
        "preview": BASE / "output-data" / "messages_preprocessed_public.csv",
    },
    "network_construction": {
        "title": "Network construction",
        "subtitle": "assemble communication graph",
        "cta": "Run builder",
        "message": "Hook up the network construction pipeline to enable this action.",
        "preview_placeholder": "Graph build output will appear here once connected.",
    },
    "network_metrics": {
        "title": "Network metrics",
        "subtitle": "recalculate centralities",
        "cta": "Recompute metrics",
        "message": "Connect the analytics notebook to refresh metrics from the CLI.",
    },
    "ai_module": {
        "title": "ai-module",
        "subtitle": "embed AI augmentations",
        "cta": "Trigger AI run",
        "message": "AI module wiring pending integration.",
    },
    "reporting": {
        "title": "Reporting",
        "subtitle": "refresh period exports",
        "cta": "Generate reports",
        "message": "Connect reporting scripts to enable automatic exports.",
        "preview_placeholder": "Report summaries will be listed here after integration.",
    },
    "visualisation": {
        "title": "Visualisation",
        "subtitle": "update dashboards",
        "cta": "Refresh viz",
        "message": "Link visualisation deployment script to refresh dashboards.",
    },
}


# --- Helpers -------------------------------------------------
def _safe_float(value) -> float:
    try:
        if pd.isna(value):
            return 0.0
    except TypeError:
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _safe_int(value) -> int:
    try:
        if pd.isna(value):
            return 0
    except TypeError:
        pass
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _format_metric(value, digits: int = 3) -> str:
    try:
        if pd.isna(value):
            return "—"
    except TypeError:
        pass

    try:
        number = float(value)
    except (TypeError, ValueError):
        text = str(value).strip() if value is not None else ""
        return text or "—"

    if digits == 0 or number.is_integer():
        return f"{int(round(number)):,}"

    formatted = f"{number:.{digits}f}".rstrip("0").rstrip(".")
    return formatted or "0"


def _period_sort_key(period: str):
    match = re.match(r"\s*(\d{4})\s*[Qq](\d)\s*", str(period))
    if match:
        return int(match.group(1)), int(match.group(2))
    return (0, str(period))


def build_period_context():
    period_options: list[str] = []
    selected_period: str | None = None
    metrics_summary: dict[str, float | int] = {}
    inspector_metrics: dict[str, float | int] = {}

    if METRICS_PATH.exists():
        df = pd.read_csv(METRICS_PATH)
        if "period" in df.columns:
            period_options = df["period"].dropna().astype(str).tolist()
            if period_options:
                requested_period = request.args.get("period")
                if requested_period:
                    requested_period = requested_period.strip()
                if requested_period in period_options:
                    selected_period = requested_period
                else:
                    selected_period = period_options[-1]

                row = df.loc[df["period"] == selected_period]
                if not row.empty:
                    row = row.iloc[0]
                    inspector_metrics = {
                        "nodes": _safe_int(row.get("nodes")),
                        "edges": _safe_int(row.get("edges")),
                        "density": _safe_float(row.get("density_unique")),
                        "clustering": _safe_float(row.get("avg_clustering")),
                        "degree": _safe_float(row.get("max_degree")),
                        "betweenness": _safe_float(row.get("max_betweenness")),
                    }
                    metrics_summary = {
                        "density": inspector_metrics["density"],
                        "clusters": inspector_metrics["clustering"],
                        "nodes": inspector_metrics["nodes"],
                        "edges": inspector_metrics["edges"],
                    }

    return period_options, selected_period, metrics_summary, inspector_metrics


def load_period_report(selected_period: str | None):
    alerts: list[dict[str, str]] = []
    bottlenecks_preview: list[dict[str, str]] = []
    bottlenecks_all: list[dict[str, str]] = []
    sentiment_counts: list[dict[str, str | int]] = []
    bottleneck_error: str | None = None
    report_html: str | None = None

    if not selected_period:
        return (
            alerts,
            bottlenecks_preview,
            bottleneck_error,
            report_html,
            bottlenecks_all,
            sentiment_counts,
        )

    period_slug = selected_period.replace(" ", "_")
    report_path = REPORTS_DIR / f"interactive_report_{period_slug}.html"
    if not report_path.exists():
        return (
            alerts,
            bottlenecks_preview,
            bottleneck_error,
            report_html,
            bottlenecks_all,
            sentiment_counts,
        )

    report_html = report_path.read_text(encoding="utf-8")

    alert_match = re.search(
        r"<h2[^>]*>\s*Alerts\s*</h2>(.*?)(?:<h2[^>]*>|$)",
        report_html,
        re.IGNORECASE | re.DOTALL,
    )
    if alert_match:
        alert_section = alert_match.group(1)
        # Preferred markup path: individual alert divs.
        alert_blocks = re.findall(r"(<div\s+class=\"alert\".*?</div>)", alert_section, re.IGNORECASE | re.DOTALL)
        # Fallbacks: paragraph lists or italicised messages.
        if not alert_blocks:
            alert_blocks = re.findall(r"(<p[^>]*>.*?</p>)", alert_section, re.IGNORECASE | re.DOTALL)
        if not alert_blocks:
            alert_blocks = re.findall(r"(<i[^>]*>.*?</i>)", alert_section, re.IGNORECASE | re.DOTALL)

        def _normalise(text) -> str:
            if text is None:
                text = ""
            text = str(text)
            text = re.sub(r"\s+", " ", text or "")
            cleaned = unescape(text.strip(" —\n\t"))
            if cleaned.lower() in {"", "nan", "none", "null"}:
                return ""
            return cleaned

        for block in alert_blocks:
            text_only = re.sub(r"<[^>]+>", " ", block)
            if not text_only or not text_only.strip():
                continue

            title_match = re.search(r"<b>(.*?)</b>", block, re.IGNORECASE | re.DOTALL)

            if not title_match:
                message = _normalise(text_only)
                if message:
                    alerts.append({"title": message, "description": "", "node": ""})
                continue

            title_text = unescape(title_match.group(1).strip())

            body_match = re.search(
                r"</b>(.*?)(?:<div[^>]*class=\"muted[^>]*\"|</div>|$)",
                block,
                re.IGNORECASE | re.DOTALL,
            )
            body_raw = body_match.group(1) if body_match else ""
            body_clean = re.sub(r"<[^>]+>", " ", body_raw)
            body_text = _normalise(body_clean)

            node_match = re.search(r"Node:\s*([^<]+)", block, re.IGNORECASE)
            node_text = unescape(node_match.group(1).strip()) if node_match else ""

            if node_text and body_text:
                body_text = re.sub(
                    rf"Node:\s*{re.escape(node_text)}",
                    "",
                    body_text,
                    flags=re.IGNORECASE,
                ).strip(" —\n\t")

            alerts.append(
                {
                    "title": title_text,
                    "description": body_text,
                    "node": node_text,
                }
            )

        if not alerts:
            try:
                table_candidates = pd.read_html(StringIO(alert_section))
            except ValueError:
                table_candidates = []
            for table in table_candidates:
                lowered = {str(col).strip().lower(): col for col in table.columns}
                title_col = None
                detail_col = None
                node_col = None
                for key, original in lowered.items():
                    if title_col is None and any(word in key for word in ("type", "alert", "title")):
                        title_col = original
                    if detail_col is None and any(word in key for word in ("detail", "message", "description")):
                        detail_col = original
                    if node_col is None and "node" in key:
                        node_col = original

                if not title_col and table.columns.size == 1:
                    title_col = table.columns[0]

                if not title_col:
                    continue

                for _, row_data in table.iterrows():
                    title = _normalise(row_data.get(title_col, ""))
                    description = _normalise(row_data.get(detail_col, "")) if detail_col else ""
                    node_val = row_data.get(node_col) if node_col else ""
                    node = _normalise(node_val) if isinstance(node_val, str) else (_normalise(str(node_val)) if node_val and not pd.isna(node_val) else "")

                    if not title and not description:
                        continue

                    alerts.append(
                        {
                            "title": title or description,
                            "description": description if description != title else "",
                            "node": node,
                        }
                    )

    try:
        tables = pd.read_html(report_path)
    except ValueError:
        tables = []
    except ImportError as exc:
        bottleneck_error = (
            "Missing HTML parser dependency. Install 'lxml' (pip install lxml) "
            "and reload to view bottleneck details."
        )
        app.logger.warning("Unable to parse bottlenecks table: %s", exc)
        tables = []

    for table in tables:
        def find_column(*keywords: str):
            for col in table.columns:
                label = str(col).strip().lower()
                for keyword in keywords:
                    keyword = keyword.lower()
                    if keyword in label:
                        return col
            return None

        node_col = find_column("node")
        betweenness_col = find_column("betweenness")
        degree_col = find_column("degree")
        community_col = find_column("community")

        if node_col and betweenness_col and degree_col and community_col:
            for _, row_data in table.iterrows():
                def _clean(value):
                    if pd.isna(value):
                        return ""
                    return str(value).strip()

                bottlenecks_all.append(
                    {
                        "node": _clean(row_data.get(node_col)),
                        "betweenness": _clean(row_data.get(betweenness_col)),
                        "degree": _clean(row_data.get(degree_col)),
                        "community": _clean(row_data.get(community_col)),
                    }
                )
            continue

        signal_col = find_column("signal")
        count_col = find_column("count")
        if signal_col and count_col:
            for _, row_data in table.iterrows():
                signal_raw = row_data.get(signal_col)
                count_raw = row_data.get(count_col)
                if pd.isna(signal_raw):
                    continue
                sentiment_counts.append(
                    {
                        "signal": str(signal_raw).strip(),
                        "count": _safe_int(count_raw),
                    }
                )

    bottlenecks_preview = bottlenecks_all[:3]

    return (
        alerts,
        bottlenecks_preview,
        bottleneck_error,
        report_html,
        bottlenecks_all,
        sentiment_counts,
    )


def load_edge_visual(selected_period: str | None) -> str | None:
    if not selected_period:
        return None

    period_code = re.sub(r"[^0-9A-Za-z]", "", selected_period)
    if not period_code:
        return None

    visual_path = EDGE_VIS_DIR / f"edge_list_{period_code}_plotly.html"
    if not visual_path.exists():
        return None

    try:
        raw_html = visual_path.read_text(encoding="utf-8")
    except OSError as exc:
        app.logger.warning("Unable to read edge visual '%s': %s", visual_path, exc)
        return None

    body_match = re.search(r"<body[^>]*>(.*)</body>", raw_html, re.IGNORECASE | re.DOTALL)
    if body_match:
        content = body_match.group(1)
    else:
        content = raw_html

    return content.strip()


def load_node_metrics(selected_period: str | None):
    preview: list[dict[str, str]] = []
    rows: list[dict[str, str]] = []
    error: str | None = None
    period_used = selected_period

    source_path: Path | None = None
    for candidate in NODE_METRICS_PATHS:
        if candidate.exists():
            source_path = candidate
            break

    if not source_path:
        return preview, rows, "Node metrics file not found.", period_used

    try:
        df = pd.read_csv(source_path)
    except Exception as exc:  # pragma: no cover - defensive path
        return preview, rows, f"Unable to read node metrics: {exc}", period_used

    if "period" in df.columns:
        df["period"] = df["period"].astype(str)
    else:
        df["period"] = None

    period_column = "period"
    node_column = "node_id" if "node_id" in df.columns else "node"

    if period_used:
        df_period = df[df[period_column] == period_used]
    else:
        available_periods = [
            p for p in df[period_column].dropna().astype(str).unique().tolist()
        ]
        if available_periods:
            available_periods.sort(key=_period_sort_key)
            period_used = available_periods[-1]
            df_period = df[df[period_column] == period_used]
        else:
            df_period = df

    if df_period.empty and df[period_column].notna().any():
        available_periods = [
            p for p in df[period_column].dropna().astype(str).unique().tolist()
        ]
        if available_periods:
            available_periods.sort(key=_period_sort_key)
            period_used = available_periods[-1]
            df_period = df[df[period_column] == period_used]

    if df_period.empty:
        label = period_used or "the selected period"
        return preview, rows, f"Node metrics not available for {label}.", period_used

    sort_col = next(
        (col for col in ("betweenness", "degree", "eigenvector") if col in df_period.columns),
        None,
    )
    if sort_col:
        df_period = df_period.sort_values(by=sort_col, ascending=False)

    for _, row_data in df_period.iterrows():
        node_value = row_data.get(node_column)
        node_label = str(node_value).strip() if pd.notna(node_value) else ""
        if not node_label:
            continue

        entry = {
            "node": node_label,
            "degree": _format_metric(row_data.get("degree")) if "degree" in df_period.columns else "—",
            "in_degree": _format_metric(row_data.get("in_degree")) if "in_degree" in df_period.columns else "—",
            "out_degree": _format_metric(row_data.get("out_degree")) if "out_degree" in df_period.columns else "—",
            "betweenness": _format_metric(row_data.get("betweenness")) if "betweenness" in df_period.columns else "—",
            "eigenvector": _format_metric(row_data.get("eigenvector")) if "eigenvector" in df_period.columns else "—",
            "clustering": _format_metric(row_data.get("clustering")) if "clustering" in df_period.columns else "—",
            "community": _format_metric(row_data.get("community_id"), digits=0)
            if "community_id" in df_period.columns
            else _format_metric(row_data.get("community"), digits=0)
            if "community" in df_period.columns
            else "—",
            "msgs_sent": _format_metric(row_data.get("msgs_sent"), digits=0)
            if "msgs_sent" in df_period.columns
            else "—",
            "msgs_recv": _format_metric(row_data.get("msgs_recv"), digits=0)
            if "msgs_recv" in df_period.columns
            else "—",
        }
        rows.append(entry)

    preview = rows[:3]

    if not rows:
        label = period_used or "the selected period"
        error = f"Node metrics not available for {label}."

    return preview, rows, error, period_used


def parse_report_details(report_html: str | None):
    metrics: dict[str, int | float] = {}
    clusters: list[dict[str, object]] = []
    cluster_graph_html: str | None = None
    cluster_composition_html: str | None = None

    if not report_html:
        return metrics, clusters, cluster_graph_html, cluster_composition_html

    glance_section = re.search(
        r"<h2[^>]*>\s*At\s+a\s+glance\s*</h2>(.*?)(?:<h2[^>]*>|</body>|$)",
        report_html,
        re.IGNORECASE | re.DOTALL,
    )
    if glance_section:
        glance_html = glance_section.group(1)

        def assign_metric(label: str, value: str):
            if not label:
                return
            label_lc = label.strip().lower()
            cleaned_value = re.sub(r"[,%]", "", value).strip()
            if not cleaned_value:
                return
            if "node" in label_lc:
                metrics["nodes"] = _safe_int(cleaned_value)
            elif "edge" in label_lc:
                metrics["edges"] = _safe_int(cleaned_value)
            elif "cluster" in label_lc:
                metrics["clusters"] = _safe_int(cleaned_value)
            elif "betweenness" in label_lc and "gini" in label_lc:
                metrics["betweenness_gini"] = _safe_float(cleaned_value)

        card_pattern = re.compile(
            r"<div\s+class=\"card\"[^>]*>\s*"
            r"<div[^>]*class=\"[^\"]*muted[^\"]*\"[^>]*>\s*([^<]+?)\s*</div>\s*"
            r"<div[^>]*>\s*([^<]+?)\s*</div>",
            re.IGNORECASE | re.DOTALL,
        )
        for label, value in card_pattern.findall(glance_html):
            assign_metric(label, value)

        span_pattern = re.compile(
            r"<span[^>]*class=\"[^\"]*kpi[^\"]*\"[^>]*>\s*([^:<]+?)\s*:?\s*<b>([^<]+)</b>",
            re.IGNORECASE | re.DOTALL,
        )
        for label, value in span_pattern.findall(glance_html):
            assign_metric(label, value)

    section_match = re.search(
        r"<h2[^>]*>\s*Behavioural\s+Clusters\s*</h2>(.*?)(?:<h2[^>]*>|</body>|$)",
        report_html,
        re.IGNORECASE | re.DOTALL,
    )
    if section_match:
        section_html = section_match.group(1)

        plotly_block_pattern = re.compile(
            r"((?:<script[^>]*>.*?</script>\s*){0,5}<div[^>]+class=\"[^\"]*(?:plotly|chart|graph|viz)[^\"]*\"[^>]*>.*?</div>(?:\s*<script[^>]*>.*?</script>){0,5})",
            re.IGNORECASE | re.DOTALL,
        )
        embed_matches = plotly_block_pattern.findall(section_html)
        if embed_matches:
            graph_embed = None
            pie_embed = None

            def _embed_height(value: str):
                match = re.search(r"height\s*:\s*(\d+)px", value, re.IGNORECASE)
                if match:
                    try:
                        return int(match.group(1))
                    except ValueError:
                        return None
                return None

            for embed in embed_matches:
                lower = embed.lower()
                if pie_embed is None and (
                    "\"type\":\"pie\"" in lower
                    or ("plotly.newplot" in lower and "\"hole\"" in lower)
                ):
                    pie_embed = embed
                if graph_embed is None and (
                    "knn sna" in lower
                    or "\"mode\":\"lines\"" in lower
                    or "\"type\":\"scatter\"" in lower
                ):
                    graph_embed = embed

            if graph_embed is not None and pie_embed is not None and graph_embed == pie_embed:
                pie_embed = None

            if graph_embed is None:
                graph_embed = max(embed_matches, key=lambda item: (_embed_height(item) == 360, _embed_height(item) or 0))

            if pie_embed is None and len(embed_matches) > 1:
                # Prefer a taller embed (pie charts tend to reserve extra height)
                candidates = sorted(
                    embed_matches,
                    key=lambda item: (_embed_height(item) or 0),
                )
                for candidate in reversed(candidates):
                    if candidate != graph_embed:
                        pie_embed = candidate
                        break

            if pie_embed is None and len(embed_matches) > 1:
                for embed in embed_matches:
                    if embed != graph_embed:
                        pie_embed = embed
                        break

            cluster_graph_html = graph_embed or (embed_matches[0] if embed_matches else None)
            cluster_composition_html = pie_embed or (embed_matches[1] if len(embed_matches) > 1 else None)
        cluster_pattern = re.compile(
            r"(<div\s+class=\"card\">\s*<div>\s*<span\s+class=\"pill\">\s*(?P<cluster>[^<]+)\s*</span>\s*·\s*(?P<label>.*?)\s*</div>\s*"
            r"(?:<div\s+class=\"muted\">\s*(?P<muted>.*?)\s*</div>)?\s*"
            r"(?:<p>\s*(?P<desc>.*?)\s*</p>)?\s*</div>)",
            re.IGNORECASE | re.DOTALL,
        )
        node_pattern = re.compile(r"u_[a-z0-9]+@d_[a-z0-9]+\.example", re.IGNORECASE)
        for match in cluster_pattern.finditer(section_html):
            card_html = match.group(1)
            cluster_id = unescape((match.group("cluster") or "").strip())
            label_text = unescape((match.group("label") or "").strip())
            muted_text = unescape((match.group("muted") or "").strip())
            desc_text = unescape((match.group("desc") or "").strip())

            size_match = re.search(r"Size:\s*(\d+)", muted_text)
            size = int(size_match.group(1)) if size_match else None

            discovered_nodes = [
                unescape(node.strip())
                for node in node_pattern.findall(card_html or "")
            ]
            # Preserve order while deduplicating extracted nodes.
            seen = set()
            sample_nodes = []
            for node in discovered_nodes:
                key = node.lower()
                if key in seen:
                    continue
                seen.add(key)
                sample_nodes.append(node)

            if size and not sample_nodes:
                # When no explicit node identifiers are embedded, synthesise
                # placeholders so the drill-down interaction still works.
                sample_count = max(1, min(size, 6))
                slug = re.sub(r"[^a-z0-9]+", "_", cluster_id.lower()).strip("_") or "cluster"
                sample_nodes = [f"{slug}_node_{idx + 1}" for idx in range(sample_count)]

            clusters.append(
                {
                    "cluster": cluster_id,
                    "label": label_text,
                    "size": size,
                    "muted": muted_text,
                    "description": desc_text,
                    "sample_nodes": sample_nodes,
                }
            )

    return metrics, clusters, cluster_graph_html, cluster_composition_html


def table_preview(csv_path: Path, n: int = 10):
    if not csv_path.exists():
        return f"<div class='msg error'>File not found: {csv_path}</div>"
    try:
        df = pd.read_csv(csv_path)
        return df.head(n).to_html(classes="table table-sm table-striped", index=False, border=0)
    except Exception as e:
        return f"<div class='msg error'>Error reading CSV: {e}</div>"

def run_script(py_path: Path, timeout_sec=900):
    if not py_path.exists():
        return False, f"Script not found: {py_path}"
    try:
        cp = subprocess.run(
            ["python", str(py_path)],
            cwd=str(BASE),
            capture_output=True, text=True, timeout=timeout_sec
        )
        if cp.returncode == 0:
            return True, (cp.stdout or "Completed.")
        return False, (cp.stderr or cp.stdout or "Script failed.")
    except subprocess.TimeoutExpired:
        return False, "Timed out."

# --- Routes: Pages -------------------------------------------
@app.route("/")
def home():
    period_options, selected_period, metrics, _ = build_period_context()
    alerts, bottlenecks, bottleneck_error, _, _, _ = load_period_report(selected_period)
    network_snapshot_html = load_edge_visual(selected_period)

    return render_template(
        "home.html",
        metrics=metrics,
        period_options=period_options,
        selected_period=selected_period,
        alerts=alerts,
        bottlenecks=bottlenecks,
        bottleneck_error=bottleneck_error,
        network_snapshot_html=network_snapshot_html,
    )

@app.route("/preprocessing")
def preprocessing():
    modules = []
    for key in MODULE_ORDER:
        config = MODULE_REGISTRY.get(key)
        if not config:
            continue
        modules.append(
            {
                "key": key,
                "title": config["title"],
                "subtitle": config["subtitle"],
                "cta": config.get("cta", "Run"),
                "helper": config.get("helper"),
                "disabled": config.get("disabled", False),
            }
        )
    return render_template("preprocessing.html", admin_modules=modules, hide_filters=True)

@app.route("/network")
def network():
    period_options, selected_period, _, inspector_metrics = build_period_context()
    alerts, _, _, _, _, _ = load_period_report(selected_period)
    graph_canvas_html = load_edge_visual(selected_period)
    (
        node_metrics_preview,
        node_metrics_all,
        node_metrics_error,
        node_metrics_period,
    ) = load_node_metrics(selected_period)
    return render_template(
        "network.html",
        period_options=period_options,
        selected_period=selected_period,
        alerts=alerts,
        inspector_metrics=inspector_metrics,
        graph_canvas_html=graph_canvas_html,
        node_metrics_preview=node_metrics_preview,
        node_metrics_all=node_metrics_all,
        node_metrics_error=node_metrics_error,
        node_metrics_period=node_metrics_period,
    )

@app.route("/org_insights")
def org_insights():
    period_options, selected_period, _, _ = build_period_context()
    (
        alerts,
        bottlenecks,
        bottleneck_error,
        report_html,
        bottlenecks_all,
        sentiment_counts,
    ) = load_period_report(selected_period)
    (
        report_metrics,
        behaviour_clusters,
        cluster_graph_html,
        cluster_composition_html,
    ) = parse_report_details(report_html)

    sentiment_preview = sentiment_counts[:3]

    return render_template(
        "org_insights.html",
        title="Organizational Insights",
        period_options=period_options,
        selected_period=selected_period,
        alerts=alerts,
        bottlenecks=bottlenecks,
        bottleneck_error=bottleneck_error,
        report_metrics=report_metrics,
        behaviour_clusters=behaviour_clusters,
        cluster_graph_html=cluster_graph_html,
        cluster_composition_html=cluster_composition_html,
        bottlenecks_all=bottlenecks_all,
        sentiment_preview=sentiment_preview,
        sentiment_counts=sentiment_counts,
    )

@app.route("/api/org_insight_view/<filename>")
def api_org_insight_view(filename):
    """Serve a selected report HTML file from /reports/period_reports."""
    file_path = BASE / "reports" / "period_reports" / filename
    if not file_path.exists() or not file_path.suffix.lower().endswith(".html"):
        return f"<p class='error'>File not found: {filename}</p>", 404
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

@app.route("/ai")
def ai():
    return render_template("placeholder.html", title="AI / Machine Learning", note="AI/ML plots & results coming soon.")

# --- Routes: AJAX actions ------------------------------------
@app.route("/api/run_preprocessing", methods=["POST"])
def api_run_preprocessing():
    # Run modules/preprocessing/Preprocessing_Notebook.py
    ok, msg = run_script(BASE / "modules" / "preprocessing" / "Preprocessing_Notebook.py")
    # Then preview output-data/messages_preprocessed_raw_ids.csv
    preview = table_preview(BASE / "output-data" / "messages_preprocessed_raw_ids.csv", 10)
    return jsonify({"ok": ok, "log": msg, "preview_html": preview})

@app.route("/api/run_privacy", methods=["POST"])
def api_run_privacy():
    # Run modules/preprocessing/Privacy_Notebook.py
    ok, msg = run_script(BASE / "modules" / "preprocessing" / "Privacy_Notebook.py")
    # Then preview output-data/messages_preprocessed_public.csv
    preview = table_preview(BASE / "output-data" / "messages_preprocessed_public.csv", 10)
    return jsonify({"ok": ok, "log": msg, "preview_html": preview})


@app.route("/api/run_module", methods=["POST"])
def api_run_module():
    payload = request.get_json(silent=True) or {}
    module_key = (payload.get("module") or "").strip().lower()
    config = MODULE_REGISTRY.get(module_key)
    if not config:
        return jsonify({"ok": False, "log": f"Unknown module '{module_key}'"}), 400

    script_path = config.get("script")
    preview_path = config.get("preview")
    placeholder_message = config.get("message")
    preview_placeholder = config.get("preview_placeholder")

    ok = False
    log = ""

    if script_path:
        ok, log = run_script(script_path)
    else:
        log = placeholder_message or "Module wiring pending integration."

    preview_html = ""
    if ok and preview_path:
        preview_html = table_preview(preview_path, 10)
    elif preview_placeholder:
        preview_html = f"<div class='muted'>{preview_placeholder}</div>"

    return jsonify(
        {
            "ok": ok,
            "log": log,
            "preview_html": preview_html,
            "label": config.get("title"),
        }
    )

# --- Error handlers (nice UX) --------------------------------
@app.errorhandler(404)
def not_found(_):
    return render_template("placeholder.html", title="Not Found", note="That route does not exist."), 404
