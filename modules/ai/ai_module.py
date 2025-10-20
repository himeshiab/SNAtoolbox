import re
import html
import os
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


# ---------- CONFIG ----------
BASE_DIR      = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH    = os.path.join(BASE_DIR, "models", "goemotions_model.joblib")
MESSAGES_CSV  = os.path.join(BASE_DIR, "output-data", "messages_nlp_corpus_priv.csv")
METRICS_CSV   = os.path.join(BASE_DIR, "reports", "node_metrics.csv")

# Ensure output directory exists
OUTPUT_DIR = os.path.join(BASE_DIR, "output-data", "ai-outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUT_SCORED           = os.path.join(OUTPUT_DIR, "messages_scored.csv")
OUT_SIGNALS          = os.path.join(OUTPUT_DIR, "signals_node_period.csv")
OUT_ENRICHED         = os.path.join(OUTPUT_DIR, "enriched_with_clusters.csv")
OUT_ENRICHED_JOINT   = os.path.join(OUTPUT_DIR, "enriched_with_joint_clusters.csv")
OUT_PNG_EMO          = os.path.join(OUTPUT_DIR, "emotion_counts.png")
OUT_PNG_SIG          = os.path.join(OUTPUT_DIR, "org_signal_counts.png")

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


# ---------- safe denoiser ----------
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

    if "message_id" not in df_raw.columns:
        raise KeyError("messages CSV must contain 'message_id'.")
    df_mid = df_raw[df_raw["message_id"].astype(str).str.startswith("MID_")].copy()

    subj = df_mid.get("subject", "").astype(str).fillna("")
    body_text = df_mid.get("body_text", "").astype(str)
    body_raw  = df_mid.get("body_raw", "").astype(str)
    body = body_text.where(body_text.str.strip().ne(""), body_raw)
    merged_text = (subj.str.strip() + " — " + body.str.strip()).str.strip(" —")
    df_mid["analysed_text"] = merged_text.apply(clean_emailish)

    need_cols = ["message_id", "analysed_text"]
    optional = []
    if "sender" in df_mid.columns: optional.append("sender")
    if "timestamp_utc" in df_mid.columns: optional.append("timestamp_utc")
    df_clean = df_mid[need_cols + optional].copy()

    before = len(df_clean)
    df_clean = df_clean[df_clean["analysed_text"].str.strip().ne("")]
    dropped_empty = before - len(df_clean)
    dropped_nonmid = len(df_raw) - len(df_mid)
    print(f"🧹 Cleaned shape: {df_clean.shape} (dropped {dropped_empty} empty-text rows; dropped {dropped_nonmid} non-MID_ rows)")

    if df_clean.empty:
        print("⚠️ No rows left after cleaning; skipping scoring.")
        return pd.DataFrame(), []

    clf, vec, label_names, thresholds = load_bundle(MODEL_PATH)
    thresholds = np.clip(thresholds * 0.90, 0.05, 0.95)

    X = vec.transform(df_clean["analysed_text"].values)
    P = clf.predict_proba(X)
    Y = (P >= thresholds).astype(int)

    none_mask = (Y.sum(axis=1) == 0)
    if np.any(none_mask):
        Y[none_mask, np.argmax(P[none_mask], axis=1)] = 1

    emo_df = pd.DataFrame(Y, columns=label_names, index=df_clean.index)

    signals_list = []
    for i in emo_df.index:
        pos = [lbl for lbl in label_names if emo_df.at[i, lbl] == 1]
        sigs = sorted({EMOTION_TO_ORGSIGNAL.get(lbl) for lbl in pos if EMOTION_TO_ORGSIGNAL.get(lbl)})
        signals_list.append(", ".join(sigs) if sigs else "none")

    scored = pd.concat([df_clean, emo_df], axis=1)
    scored["org_signal"] = signals_list
    scored.to_csv(OUT_SCORED, index=False, encoding="utf-8")
    print(f"💾 Saved scored messages → {OUT_SCORED} (rows={len(scored)})")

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
    if "sender" not in scored.columns or "timestamp_utc" not in scored.columns:
        df_src = pd.read_csv(MESSAGES_CSV, usecols=["message_id","sender","timestamp_utc"], low_memory=False)
        df_src["message_id"] = df_src["message_id"].astype(str)
        scored = scored.merge(df_src, on="message_id", how="left")

    scored = scored.copy()
    scored["sender"] = scored["sender"].astype(str).str.strip().str.lower()
    scored["timestamp_utc"] = pd.to_datetime(scored["timestamp_utc"], utc=True, errors="coerce")
    scored = scored.dropna(subset=["sender","timestamp_utc"])
    scored["period"] = scored["timestamp_utc"].apply(to_period_q)
    scored["node_id"] = scored["sender"]

    for sig in ["positive_engagement","conflict","stress_burnout","disengagement"]:
        members = [e for e, s in EMOTION_TO_ORGSIGNAL.items() if s == sig and e in scored.columns]
        scored[sig] = (scored[members].sum(axis=1) > 0).astype(int) if members else 0

    grp_cols = ["period","node_id"]
    agg = scored.groupby(grp_cols).agg(
        positive_engagement=("positive_engagement","sum"),
        conflict=("conflict","sum"),
        stress_burnout=("stress_burnout","sum"),
        disengagement=("disengagement","sum"),
        total_msgs=("message_id","count")
    ).reset_index()

    for c in ["positive_engagement","conflict","stress_burnout","disengagement"]:
        agg[f"{c}_rate"] = np.where(agg["total_msgs"]>0, agg[c]/agg["total_msgs"], 0.0)
    mask_sparse = agg["total_msgs"] < MIN_MSGS_PER_NODE_PERIOD
    zero_cols = [c for c in agg.columns if c.endswith("_rate")] + ["positive_engagement","conflict","stress_burnout","disengagement"]
    agg.loc[mask_sparse, zero_cols] = 0.0

    agg["__p"] = agg["period"].apply(period_sort_key)
    agg = agg.sort_values(["__p","node_id"]).drop(columns="__p").reset_index(drop=True)
    agg.to_csv(OUT_SIGNALS, index=False)
    print(f"💾 Saved node-period signals → {OUT_SIGNALS} (rows={len(agg)})")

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


# ---------- main ----------
def main():
    scored, label_names = step_clean_and_score()
    if scored.empty:
        print("⏭️ Skipping downstream steps (no scored messages).")
        return

    enriched = build_signals_and_merge(scored, label_names)
    enriched.to_csv(OUT_ENRICHED, index=False)
    print(f"💾 Saved enriched+clusters → {OUT_ENRICHED} (rows={len(enriched)})")
    print("🎉 Done.")


if __name__ == "__main__":
    main()
