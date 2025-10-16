import re
import html
import os
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from reporting import generate_reports_from_enriched

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


# ---------- CONFIG ----------
MODEL_PATH   = "./models/goemotions_model.joblib"
MESSAGES_CSV = "./messages_nlp_corpus_priv.csv"
METRICS_CSV  = "./node_metrics.csv"

OUT_SCORED   = "./messages_scored.csv"
OUT_SIGNALS  = "./signals_node_period.csv"
OUT_ENRICHED = "./enriched_with_clusters.csv"
OUT_ENRICHED_JOINT = "./enriched_with_joint_clusters.csv"
OUT_PNG_EMO  = "./emotion_counts.png"
OUT_PNG_SIG  = "./org_signal_counts.png"

# KMeans clustering per period
CLUSTER_K    = 4
MIN_NODES    = 8  # skip clustering for very tiny periods

# Minimum messages per (period,node) to keep signal rates (others zeroed)
MIN_MSGS_PER_NODE_PERIOD = 5

# ---- GoEmotions -> organisational buckets ----
EMOTION_TO_ORGSIGNAL = {
    "boredom":"disengagement","indifference":"disengagement","neutral":"disengagement",
    "anxiety":"stress_burnout","fear":"stress_burnout","nervousness":"stress_burnout",
    "sadness":"stress_burnout","disappointment":"stress_burnout","remorse":"stress_burnout","grief":"stress_burnout",
    "anger":"conflict","annoyance":"conflict","disapproval":"conflict","disgust":"conflict","embarrassment":"conflict",
    "admiration":"positive_engagement","amusement":"positive_engagement","approval":"positive_engagement",
    "caring":"positive_engagement","curiosity":"positive_engagement","desire":"positive_engagement",
    "excitement":"positive_engagement","gratitude":"positive_engagement","joy":"positive_engagement",
    "love":"positive_engagement","optimism":"positive_engagement","pride":"positive_engagement",
    "relief":"positive_engagement","realization":"positive_engagement",
}

# ---------- small utils ----------
def to_period_q(dt) -> str:
    return f"{dt.year} Q{((dt.month - 1)//3)+1}"

def period_sort_key(p: str):
    y, q = p.split()
    return int(y), int(q[1])

def plot_bar(counts_dict, title, outfile):
    if not counts_dict:
        print(f"⚠️ No counts to plot for {title}")
        return
    items = sorted(counts_dict.items(), key=lambda x: (-x[1], x[0]))
    labels, vals = zip(*items)
    plt.figure(figsize=(max(8, len(labels)*0.45), 5))
    plt.bar(labels, vals)
    plt.title(title)
    plt.ylabel("Count")
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.close()
    print(f"🖼️ Saved chart → {outfile}")

# ---------- safe denoiser (keeps training/inference aligned) ----------
RE_URL      = re.compile(r"https?://\S+|www\.\S+", re.I)
RE_EMAIL    = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
RE_HTMLTAG  = re.compile(r"<[^>]+>")
RE_MULTISPC = re.compile(r"\s+")
RE_REPLYHDR = re.compile(r"^\s*(on .*wrote:|from:|sent:|to:|subject:)\s*$", re.I)
RE_DISCLAIM = re.compile(r"(confidential|privileged|disclaimer|unsubscribe|do not print)", re.I)
RE_SIGLINE  = re.compile(r"^--\s*$|^__+\s*$|^cheers,|^regards,|^thanks,", re.I)

def clean_emailish(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)
    t = RE_HTMLTAG.sub(" ", t)
    t = RE_URL.sub(" ", t)
    t = RE_EMAIL.sub(" ", t)
    lines = []
    for line in t.splitlines():
        l = line.strip()
        if not l: continue
        if l.startswith(">"): continue
        if RE_REPLYHDR.match(l): continue
        if RE_SIGLINE.match(l): continue
        if RE_DISCLAIM.search(l): continue
        lines.append(l)
    t = " ".join(lines)
    t = RE_MULTISPC.sub(" ", t).strip()
    return t

def load_bundle(path):
    b = joblib.load(path)
    clf = b.get("classifier", b.get("clf"))
    vec = b.get("vectorizer")
    labels = list(b.get("label_names", []))
    thr = np.asarray(b.get("thresholds", np.full(len(labels), 0.5)), dtype=float)
    if clf is None or vec is None or not labels:
        raise ValueError("Model bundle missing classifier/vectorizer/label_names.")
    print(f"📦 Loaded model bundle ({len(labels)} labels)")
    return clf, vec, labels, thr

# ---------- 1) Clean + score messages ----------
def step_clean_and_score():
    df_raw = pd.read_csv(MESSAGES_CSV, low_memory=False)
    print(f"📄 Raw shape: {df_raw.shape}")

    # keep only MID_* messages
    if "message_id" not in df_raw.columns:
        raise KeyError("messages CSV must contain 'message_id'.")
    df_mid = df_raw[df_raw["message_id"].astype(str).str.startswith("MID_")].copy()

    # build text from subject + body_text (fallback to body_raw), then denoise
    subj = df_mid.get("subject", "").astype(str).fillna("")
    body_text = df_mid.get("body_text", "").astype(str)
    body_raw  = df_mid.get("body_raw", "").astype(str)
    body = body_text.where(body_text.str.strip().ne(""), body_raw)
    merged_text = (subj.str.strip() + " — " + body.str.strip()).str.strip(" —")
    df_mid["analysed_text"] = merged_text.apply(clean_emailish)

    # keep id + text + (we’ll also need sender & timestamp for signals)
    need_cols = ["message_id", "analysed_text"]
    optional = []
    if "sender" in df_mid.columns: optional.append("sender")
    if "timestamp_utc" in df_mid.columns: optional.append("timestamp_utc")
    df_clean = df_mid[need_cols + optional].copy()

    # drop empties
    before = len(df_clean)
    df_clean = df_clean[df_clean["analysed_text"].str.strip().ne("")]
    dropped_empty = before - len(df_clean)
    dropped_nonmid = len(df_raw) - len(df_mid)
    print(f"🧹 Cleaned shape: {df_clean.shape} (dropped {dropped_empty} empty-text rows; "
          f"dropped {dropped_nonmid} non-MID_ rows)")

    if df_clean.empty:
        print("⚠️ No rows left after cleaning; skipping scoring.")
        return pd.DataFrame(), []

    # score with bundle
    clf, vec, label_names, thresholds = load_bundle(MODEL_PATH)
    thresholds = np.clip(thresholds * 0.90, 0.05, 0.95)  # slight soften

    X = vec.transform(df_clean["analysed_text"].values)
    P = clf.predict_proba(X)
    Y = (P >= thresholds).astype(int)

    # ensure at least one label per message
    none_mask = (Y.sum(axis=1) == 0)
    if np.any(none_mask):
        Y[none_mask, np.argmax(P[none_mask], axis=1)] = 1

    emo_df = pd.DataFrame(Y, columns=label_names, index=df_clean.index)

    # map to org_signal(s)
    signals_list = []
    for i in emo_df.index:
        pos = [lbl for lbl in label_names if emo_df.at[i, lbl] == 1]
        sigs = sorted({EMOTION_TO_ORGSIGNAL.get(lbl) for lbl in pos if EMOTION_TO_ORGSIGNAL.get(lbl)})
        signals_list.append(", ".join(sigs) if sigs else "none")

    scored = pd.concat([df_clean, emo_df], axis=1)
    scored["org_signal"] = signals_list
    scored.to_csv(OUT_SCORED, index=False, encoding="utf-8")
    print(f"💾 Saved scored messages → {OUT_SCORED} (rows={len(scored)})")

    # sanity charts
    emo_counts = {lbl: int(scored[lbl].sum()) for lbl in label_names if lbl in scored.columns}
    plot_bar(emo_counts, "GoEmotions label counts", OUT_PNG_EMO)

    sig_counter = Counter()
    for s in scored["org_signal"]:
        if not isinstance(s, str) or not s:
            continue
        for part in [p.strip() for p in s.split(",") if p.strip()]:
            sig_counter[part] += 1
    plot_bar(dict(sig_counter), "Organisational signal counts", OUT_PNG_SIG)

    return scored, label_names

# ---------- 2) Build node-period signals & merge with metrics ----------
def build_signals_and_merge(scored: pd.DataFrame, label_names):
    # we need sender + timestamp_utc to compute (period, node_id)
    if "sender" not in scored.columns or "timestamp_utc" not in scored.columns:
        # re-read original to fetch these columns for the filtered message_ids
        df_src = pd.read_csv(MESSAGES_CSV, usecols=["message_id","sender","timestamp_utc"], low_memory=False)
        df_src["message_id"] = df_src["message_id"].astype(str)
        scored = scored.merge(df_src, on="message_id", how="left")

    # hygiene
    scored = scored.copy()  # ensure we own the slice
    scored.loc[:, "sender"] = scored["sender"].astype(str).str.strip().str.lower()
    scored.loc[:, "timestamp_utc"] = pd.to_datetime(scored["timestamp_utc"], utc=True, errors="coerce")
    scored = scored.dropna(subset=["sender","timestamp_utc"])
    scored.loc[:, "period"] = scored["timestamp_utc"].apply(to_period_q)
    scored.loc[:, "node_id"] = scored["sender"]

    # collapse emotion -> 4 signals per message (indicator)
    for sig in ["positive_engagement","conflict","stress_burnout","disengagement"]:
        members = [e for e, s in EMOTION_TO_ORGSIGNAL.items() if s == sig and e in scored.columns]
        if members:
            scored.loc[:, sig] = (scored[members].sum(axis=1) > 0).astype(int)
        else:
            scored.loc[:, sig] = 0

    # aggregate to (period,node)
    grp_cols = ["period","node_id"]
    agg = scored.groupby(grp_cols).agg(
        positive_engagement=("positive_engagement","sum"),
        conflict=("conflict","sum"),
        stress_burnout=("stress_burnout","sum"),
        disengagement=("disengagement","sum"),
        total_msgs=("message_id","count")
    ).reset_index()

    # rates; zero out sparse cells
    for c in ["positive_engagement","conflict","stress_burnout","disengagement"]:
        agg[f"{c}_rate"] = np.where(agg["total_msgs"]>0, agg[c]/agg["total_msgs"], 0.0)
    mask_sparse = agg["total_msgs"] < MIN_MSGS_PER_NODE_PERIOD
    zero_cols = [c for c in agg.columns if c.endswith("_rate")] + ["positive_engagement","conflict","stress_burnout","disengagement"]
    agg.loc[mask_sparse, zero_cols] = 0.0

    # nice order
    agg["__p"] = agg["period"].apply(period_sort_key)
    agg = agg.sort_values(["__p","node_id"]).drop(columns="__p").reset_index(drop=True)
    agg.to_csv(OUT_SIGNALS, index=False)
    print(f"💾 Saved node-period signals → {OUT_SIGNALS} (rows={len(agg)})")

    # load node metrics and merge
    metrics = pd.read_csv(METRICS_CSV)
    metrics["node_id"] = metrics["node_id"].astype(str).str.strip().str.lower()
    metrics["__p"] = metrics["period"].apply(period_sort_key)
    metrics = metrics.sort_values(["__p","node_id"]).drop(columns="__p").reset_index(drop=True)

    required = {"period","node_id","degree","betweenness","eigenvector","clustering"}
    miss = required - set(metrics.columns)
    if miss:
        raise KeyError(f"node_metrics missing columns: {sorted(miss)}")

    merged = metrics.merge(agg, on=["period","node_id"], how="left").fillna(0.0)
    return merged

# ---------- 3) Cluster behavioural states per period ----------
def cluster_period_states(enriched: pd.DataFrame, k=CLUSTER_K, min_nodes=MIN_NODES):
    df = enriched.copy()

    # z-scores for core structural features to balance scales over time
    def rolling_z(series, window=4, min_periods=3):
        m = series.rolling(window, min_periods=min_periods).mean()
        s = series.rolling(window, min_periods=min_periods).std(ddof=0)
        return (series - m) / (s.replace(0, np.nan))

    df["__po"] = df["period"].apply(period_sort_key)
    df = df.sort_values(["node_id","__po"]).reset_index(drop=True)

    for col in ["degree","betweenness","eigenvector","clustering"]:
        df[f"{col}_z"] = df.groupby("node_id")[col].transform(lambda s: rolling_z(s))

    # feature set = z-scores + emotion rates
    candidates = [
        "degree_z","betweenness_z","eigenvector_z","clustering",  # clustering itself (bounded 0..1)
        "positive_engagement_rate","conflict_rate","stress_burnout_rate","disengagement_rate"
    ]
    features = [c for c in candidates if c in df.columns]
    print("🧭 Clustering features:", features)

    df["state_label"] = -1
    df["state_silhouette"] = np.nan

    for period, g in df.groupby("period"):
        if len(g) < min_nodes:
            continue
        X = g[features].replace([np.inf,-np.inf], np.nan).fillna(0.0).values
        if X.std() == 0:
            continue
        Xs = StandardScaler().fit_transform(X)
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(Xs)

        sil = float("nan")
        if len(set(labels)) > 1 and (labels >= 0).sum() > 1:
            try:
                sil = silhouette_score(Xs, labels)
            except Exception:
                pass

        df.loc[g.index, "state_label"] = labels
        df.loc[g.index, "state_silhouette"] = sil
        print(f"  • {period}: clusters={len(set(labels))} sil≈{sil if not np.isnan(sil) else 'NA'}")

    df = df.drop(columns="__po")
    return df
    
# ---------- CONTENT / SEMANTIC BEHAVIOUR ----------
def _clean_and_aggregate_messages_for_semantics(
    messages_csv: str = MESSAGES_CSV,
    sender_col: str = "sender",
    ts_col: str = "timestamp_utc",
    body_text_col: str = "body_text",
    body_raw_col: str = "body_raw",
    subject_col: str = "subject",
    min_chars: int = 15,
    max_chars_per_node_period: int = 120_000,
) -> pd.DataFrame:
    """
    Returns one row per (period, node_id) with an aggregated text blob:
      period, node_id, agg_text
    Uses subject + (body_text or body_raw), cleans minimally (you already denoise earlier).
    """
    print(f"🧾 [semantic] reading: {messages_csv}")
    usecols = [c for c in [sender_col, ts_col, body_text_col, body_raw_col, subject_col, "message_id"] if c]
    df = pd.read_csv(messages_csv, usecols=lambda c: c in usecols, low_memory=False)

    # Limit to valid message ids
    if "message_id" in df.columns:
        df = df[df["message_id"].astype(str).str.startswith("MID_", na=False)]

    # Hygiene
    df[sender_col] = df[sender_col].astype(str).str.strip().str.lower()
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")

    # Compose text = subject + (body_text or body_raw)
    subject = df.get(subject_col, "").fillna("").astype(str)
    btxt = df.get(body_text_col, "").fillna("").astype(str)
    braw = df.get(body_raw_col, "").fillna("").astype(str)
    body = btxt.where(btxt.str.strip().ne(""), braw)
    text = (subject.str.strip() + " " + body.str.strip()).str.strip()

    # Filter short/empty
    df = df.loc[text.str.len().fillna(0) >= min_chars, [sender_col, ts_col]].copy()
    df["text"] = text[text.str.len().fillna(0) >= min_chars]
    df["node_id"] = df[sender_col]
    df["period"]  = df[ts_col].apply(to_period_q)
    df = df.dropna(subset=["node_id","period","text"])

    # Cap overly chatty blobs per node-period
    def _cap_blob(series: pd.Series) -> str:
        blob = " ".join(series.astype(str).tolist())
        return blob[:max_chars_per_node_period]

    agg = (df.groupby(["period","node_id"])["text"]
             .apply(_cap_blob).reset_index(name="agg_text"))

    print(f"✅ [semantic] aggregated: {len(agg)} node-period rows, "
          f"nodes={agg['node_id'].nunique()}, periods={agg['period'].nunique()}")
    return agg


def build_semantic_components_per_period(
    agg_df: pd.DataFrame,
    svd_components: int = 20,
    tfidf_max_features: int = 30000,
    tfidf_min_df: int = 3,
    ngram_range=(1,2)
) -> pd.DataFrame:
    """
    Fit TF-IDF and SVD per period with dynamic min_df/max_df so small periods don't break.
    Returns: period,node_id,sem_1..sem_K (K=svd_components; padded with zeros if fewer).
    """
    rows = []
    for period, g in agg_df.groupby("period"):
        docs = g["agg_text"].astype(str).values
        n_docs = len(docs)
        if n_docs == 0:
            continue

        # Dynamic df thresholds per period
        # - tiny periods: min_df=1, max_df=1.0
        # - small/moderate: relax a bit
        if n_docs < 5:
            min_df_eff = 1
            max_df_eff = 1.0
        elif n_docs < 20:
            min_df_eff = min(2, n_docs)  # 1 or 2
            max_df_eff = 1.0
        else:
            min_df_eff = min(tfidf_min_df, max(1, int(0.01 * n_docs)))  # ~1% or ≤ default
            max_df_eff = 0.95

        vec = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=tfidf_max_features,
            min_df=min_df_eff,
            max_df=max_df_eff,
            ngram_range=ngram_range
        )

        try:
            X = vec.fit_transform(docs)
        except ValueError:
            # Fallback for edge cases (e.g., still too few tokens): force min_df=1
            vec = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                max_features=tfidf_max_features,
                min_df=1,
                max_df=1.0,
                ngram_range=ngram_range
            )
            X = vec.fit_transform(docs)

        # Safe SVD size
        k_max = min(svd_components, max(1, min(X.shape[0]-1, X.shape[1]-1)))
        if k_max <= 0:
            comp = np.zeros((len(g), svd_components), dtype=float)
        else:
            svd = TruncatedSVD(n_components=k_max, random_state=42)
            Z = svd.fit_transform(X)
            comp = np.zeros((Z.shape[0], svd_components), dtype=float)
            comp[:, :k_max] = Z

        for node_id, vec_row in zip(g["node_id"].tolist(), comp):
            rows.append({
                "period": period,
                "node_id": node_id,
                **{f"sem_{i+1}": float(v) for i, v in enumerate(vec_row)}
            })

    out = pd.DataFrame(rows)
    print(f"✅ [semantic] components built: shape={out.shape}")
    return out


def cluster_period_states_joint(
    enriched_df: pd.DataFrame,
    semantic_df: pd.DataFrame,
    k: int = CLUSTER_K,
    min_nodes: int = MIN_NODES
) -> pd.DataFrame:
    """
    Joint clustering on SNA/emotion features (your existing z-scores + rates)
    + semantic components (sem_*). Adds: state_label_joint, state_silhouette_joint.
    """
    df = (enriched_df.merge(semantic_df, on=["period","node_id"], how="left")
                    .replace([np.inf,-np.inf], np.nan).fillna(0.0))

    # SNA z-scores (already computed) + emotion rates + semantics
    sna_z  = [c for c in df.columns if c.endswith("_z")]
    rates  = [c for c in ["positive_engagement_rate","conflict_rate","stress_burnout_rate","disengagement_rate"] if c in df.columns]
    sems   = [c for c in df.columns if c.startswith("sem_")]
    feats  = sna_z + rates + sems
    print("🧭 [joint] features:", feats)

    df["state_label_joint"] = -1
    df["state_silhouette_joint"] = np.nan

    for period, g in df.groupby("period"):
        if len(g) < min_nodes:
            continue
        X = g[feats].values
        Xs = StandardScaler().fit_transform(X)
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(Xs)

        sil = float("nan")
        if len(set(labels)) > 1 and (labels >= 0).sum() > 1:
            try:
                sil = silhouette_score(Xs, labels)
            except Exception:
                pass

        df.loc[g.index, "state_label_joint"] = labels
        df.loc[g.index, "state_silhouette_joint"] = sil
        print(f"  • {period} [joint]: clusters={len(set(labels))} sil≈{sil if not np.isnan(sil) else 'NA'}")

    return df

# ---------- main ----------
def main():
    scored, label_names = step_clean_and_score()
    if scored.empty:
        print("⏭️ Skipping downstream steps (no scored messages).")
        return

    enriched = build_signals_and_merge(scored, label_names)
    clustered = cluster_period_states(enriched)
    clustered.to_csv(OUT_ENRICHED, index=False)
    print(f"💾 Saved enriched+clusters → {OUT_ENRICHED} (rows={len(clustered)})")

    # === NEW: semantic aggregation + components + joint clustering ===
    agg_sem = _clean_and_aggregate_messages_for_semantics(MESSAGES_CSV)   # uses subject + body_text/body_raw
    sem_df  = build_semantic_components_per_period(agg_sem, svd_components=20, tfidf_max_features=30000, tfidf_min_df=3, ngram_range=(1,2))
    joint   = cluster_period_states_joint(clustered, sem_df, k=CLUSTER_K, min_nodes=MIN_NODES)
    joint.to_csv(OUT_ENRICHED_JOINT, index=False)
    print(f"💾 Saved enriched+JOINT-clusters → {OUT_ENRICHED_JOINT} (rows={len(joint)})")

    # --- reports ---
    if generate_reports_from_enriched:
        enriched_for_reports = OUT_ENRICHED_JOINT if os.path.exists(OUT_ENRICHED_JOINT) else OUT_ENRICHED
        print(f"🗂️ Building reports from: {enriched_for_reports}")
        generate_reports_from_enriched(
            enriched_csv=enriched_for_reports,
            report_dir="./reports",
            title_prefix="Organisational Insights — Executive Report",
            make_index_html=True,
            overrides=None,  # or pass your CLUSTER_INTERPRET overrides dict here
        )
    else:
        print("ℹ️ reporting.py not available — skipping report generation.")
        
    print("🎉 Done.")

if __name__ == "__main__":
    main()
