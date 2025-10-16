#!/usr/bin/env python3
"""
Train a multilabel GoEmotions sentiment model (one-time run).

- Loads all CSVs matching goemotions_*.csv from --data_dir
- Drops rows with example_very_unclear == True
- Uses MultilabelStratifiedKFold CV with TF-IDF + OneVsRest(SGDClassifier(loss="log_loss"))
- Tunes global per-label thresholds once on a small subsample for speed
- Saves model bundle (vectorizer, classifier, thresholds, label names, metrics) to ./models

Usage:
    python train_goemotions.py --data_dir /path/to/data --models_dir ./models

Defaults:
    data_dir: ./data
    models_dir: ./models
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, f1_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier


# -----------------------------
# Data loading / preparation
# -----------------------------
def load_goemotions(data_dir: Path) -> pd.DataFrame:
    """
    Load and combine GoEmotions CSVs from data_dir (files like 'goemotions_*.csv'),
    drop very-unclear examples, and return a DataFrame with 'text' and label columns.
    """
    pattern = str(data_dir / "goemotions_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched {pattern}")

    print(f"📥 Loading {len(files)} GoEmotions CSV file(s) from: {data_dir}")
    df_list = [pd.read_csv(fp) for fp in files]
    df_raw = pd.concat(df_list, ignore_index=True)
    print(f"✅ Combined shape: {df_raw.shape}")

    if "example_very_unclear" in df_raw.columns:
        df = df_raw[df_raw["example_very_unclear"] == False].copy()
    else:
        df = df_raw.copy()

    # Heuristic: labels start from column index 9 (as in your original code).
    # If your schema differs, adjust this slice or compute label cols by name.
    label_cols = list(df.columns[9:])
    required = ["text"] + label_cols
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Expected column missing: {col}")

    data = df[required].reset_index(drop=True)
    # Ensure integer labels (0/1)
    data[label_cols] = data[label_cols].fillna(0).astype(int)
    print(f"🧹 After cleaning: {data.shape[0]} rows, {len(label_cols)} labels.")
    return data


# -----------------------------
# Training (multilabel CV)
# -----------------------------
@dataclass
class CVResult:
    clf: OneVsRestClassifier
    vectorizer: TfidfVectorizer
    thresholds: np.ndarray
    label_names: List[str]
    metrics: Dict[str, float]
    report: str


def train_multilabel_cv(
    data: pd.DataFrame,
    *,
    n_splits: int = 3,
    tfidf_max_features: int = 20000,
    tfidf_min_df: int = 10,
    ngram_range: Tuple[int, int] = (1, 1),
    max_iter: int = 400,
    random_state: int = 42,
    global_threshold_sample: int = 25000,
) -> CVResult:
    """
    Fast multilabel training with stratified CV.
    - TF-IDF (1-gram, capped features) + OneVsRest(SGDClassifier loss='log_loss')
    - One global per-label threshold vector tuned once on a small subsample
    - Selects the best fold by micro-F1
    """
    X_text = data["text"].astype(str).values
    label_names = list(data.columns[1:])
    y = data.drop(columns=["text"]).astype(int).values

    def make_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            max_features=tfidf_max_features,
            min_df=tfidf_min_df,
            ngram_range=ngram_range,
            stop_words="english",
            lowercase=True,
        )

    def make_clf() -> OneVsRestClassifier:
        return OneVsRestClassifier(
            SGDClassifier(loss="log_loss", max_iter=max_iter, tol=1e-3, random_state=random_state)
        )

    # ---- Global per-label threshold tuning on a subsample (fast & robust) ----
    print("⚙️  Computing global thresholds on a small subsample...")
    rng = np.random.default_rng(random_state)
    idx = np.arange(len(X_text))
    if len(idx) > global_threshold_sample:
        idx = rng.choice(idx, size=global_threshold_sample, replace=False)
    Xs, ys = X_text[idx], y[idx]

    X_tr_s, X_val_s, y_tr_s, y_val_s = train_test_split(
        Xs, ys, test_size=0.2, random_state=random_state, stratify=(ys.sum(axis=1) > 0)
    )
    vec_s = make_vectorizer()
    X_tr_s_vec = vec_s.fit_transform(X_tr_s)
    X_val_s_vec = vec_s.transform(X_val_s)
    clf_s = make_clf()
    clf_s.fit(X_tr_s_vec, y_tr_s)
    proba_val = clf_s.predict_proba(X_val_s_vec)

    thresholds = np.full(y.shape[1], 0.5, dtype=float)
    for i in range(y.shape[1]):
        try:
            p, r, thr = precision_recall_curve(y_val_s[:, i], proba_val[:, i])
            f1s = (2 * p * r) / (p + r + 1e-12)
            j = np.nanargmax(f1s)
            if len(thr) > 0:
                thresholds[i] = float(thr[max(min(j, len(thr) - 1), 0)])
        except Exception:
            thresholds[i] = 0.5
    print("✅ Global thresholds computed.")

    # ---- Cross-validation with fixed thresholds ----
    cv = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    best = {"micro_f1": -1.0}
    fold_scores: List[Tuple[float, float]] = []

    print(f"🚀 Starting {n_splits}-fold CV training (fast mode)...")
    for fold, (tr_idx, te_idx) in enumerate(cv.split(X_text, y), 1):
        print(f"\n===== Fold {fold} =====")
        X_tr_text, X_te_text = X_text[tr_idx], X_text[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        vectorizer = make_vectorizer()
        X_tr = vectorizer.fit_transform(X_tr_text)
        X_te = vectorizer.transform(X_te_text)
        print(f"🧠 TF-IDF built: {X_tr.shape[1]} features")

        clf = make_clf()
        clf.fit(X_tr, y_tr)

        P_te = clf.predict_proba(X_te)
        y_pred = (P_te >= thresholds).astype(int)

        # Ensure at least one label (assign top-1 by prob if none)
        none_mask = (y_pred.sum(axis=1) == 0)
        if np.any(none_mask):
            y_pred[none_mask, np.argmax(P_te[none_mask], axis=1)] = 1

        micro = f1_score(y_te, y_pred, average="micro", zero_division=0)
        macro = f1_score(y_te, y_pred, average="macro", zero_division=0)
        fold_scores.append((micro, macro))
        print(f"📏 Fold {fold} micro-F1: {micro:.4f} | macro-F1: {macro:.4f}")

        if micro > best["micro_f1"]:
            best = {
                "micro_f1": micro,
                "macro_f1": macro,
                "clf": clf,
                "vectorizer": vectorizer,
                "thresholds": thresholds.copy(),
                "report": classification_report(y_te, y_pred, target_names=label_names, zero_division=0),
            }

    metrics = {
        "cv_micro_f1_mean": float(np.mean([m for m, _ in fold_scores])),
        "cv_macro_f1_mean": float(np.mean([M for _, M in fold_scores])),
        "best_micro_f1": float(best["micro_f1"]),
        "best_macro_f1": float(best["macro_f1"]),
    }
    print(
        f"\n✅ CV done. Avg micro-F1={metrics['cv_micro_f1_mean']:.4f} | "
        f"Avg macro-F1={metrics['cv_macro_f1_mean']:.4f}"
    )

    return CVResult(
        clf=best["clf"],
        vectorizer=best["vectorizer"],
        thresholds=best["thresholds"],
        label_names=label_names,
        metrics=metrics,
        report=best["report"],
    )


# -----------------------------
# Saving
# -----------------------------
def save_model_bundle(
    out_dir: Path,
    *,
    vectorizer: TfidfVectorizer,
    clf: OneVsRestClassifier,
    thresholds: np.ndarray,
    label_names: List[str],
    metrics: Dict[str, float],
    report: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "goemotions_model.joblib"
    meta_path = out_dir / "goemotions_model_meta.json"
    report_path = out_dir / "goemotions_classification_report.txt"

    bundle = {
        "vectorizer": vectorizer,
        "classifier": clf,
        "thresholds": thresholds,
        "label_names": label_names,
        "fitted_at": datetime.utcnow().isoformat() + "Z",
    }
    joblib.dump(bundle, bundle_path)
    print(f"💾 Saved model bundle → {bundle_path}")

    meta = {
        "label_names": label_names,
        "thresholds": thresholds.tolist(),
        "metrics": metrics,
        "fitted_at": bundle["fitted_at"],
        "artifact": str(bundle_path.name),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"📄 Saved metrics/meta → {meta_path}")

    report_path.write_text(report)
    print(f"🧾 Saved classification report → {report_path}")


# -----------------------------
# CLI / Main
# -----------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GoEmotions multilabel sentiment model.")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory containing goemotions_*.csv")
    parser.add_argument("--models_dir", type=str, default="./models", help="Output directory for saved model")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)

    data = load_goemotions(data_dir)

    cv_res = train_multilabel_cv(
        data,
        n_splits=3,
        tfidf_max_features=20000,
        tfidf_min_df=10,
        ngram_range=(1, 1),
        max_iter=400,
        random_state=args.seed,
        global_threshold_sample=25000,
    )

    save_model_bundle(
        models_dir,
        vectorizer=cv_res.vectorizer,
        clf=cv_res.clf,
        thresholds=cv_res.thresholds,
        label_names=cv_res.label_names,
        metrics=cv_res.metrics,
        report=cv_res.report,
    )

    print("\n🎉 Done.")


if __name__ == "__main__":
    main()
