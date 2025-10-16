#!/usr/bin/env python3
"""
Train a multilabel GoEmotions sentiment model (production-ready, one-time run).

Pipeline:
1) Load all CSVs matching goemotions_*.csv from --data_dir
2) Drop rows with example_very_unclear == True
3) Build OOF (out-of-fold) probabilities via MultilabelStratifiedKFold
   using TF-IDF + OneVsRest(SGDClassifier(loss="log_loss")) with your chosen params
4) Tune per-label thresholds from OOF probabilities to maximize F1
5) Compute honest OOF metrics and a classification report
6) Refit on 100% of the data with the same vectorizer/classifier
7) Save model bundle (vectorizer, classifier, thresholds, label names, metrics) to ./models

Usage:
    python train_goemotions.py --data_dir /path/to/data --models_dir ./models

Key flags:
    --n_splits 5              # folds for OOF CV
    --tfidf_max_features 100000
    --tfidf_min_df 5
    --ngram_max 2             # word n-grams: (1, ngram_max)
    --alpha 1e-4              # SGD l2 strength
    --force_one_label         # optional: guarantee at least one label per sample at predict-time metrics (OOF only)
    --seed 42

Defaults:
    data_dir:   ./data
    models_dir: ./models
"""

from __future__ import annotations

import argparse
import glob
import json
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
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split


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

    # Expect 'text' and label columns (label cols typically start after metadata cols)
    # If your schema differs, adjust this slice accordingly:
    # Here we assume label columns start at index 9 as in your previous script.
    label_cols = list(df.columns[9:])
    required = ["text"] + label_cols
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Expected column missing: {col}")

    data = df[required].reset_index(drop=True)
    data[label_cols] = data[label_cols].fillna(0).astype(int)
    print(f"🧹 After cleaning: {data.shape[0]} rows, {len(label_cols)} labels.")
    return data


# -----------------------------
# Threshold tuning / CV helpers
# -----------------------------
def tune_thresholds_from_scores(y_true: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """
    Tune a per-label threshold vector that maximizes F1 on OOF predictions.
    y_true: (n_samples, n_labels), ints {0,1}
    proba:  (n_samples, n_labels), floats in [0,1]
    """
    L = y_true.shape[1]
    thresholds = np.full(L, 0.5, dtype=float)

    for i in range(L):
        try:
            p, r, thr = precision_recall_curve(y_true[:, i], proba[:, i])
            # precision_recall_curve returns len(thr)+1 pairs for P/R.
            # Let j be the argmax F1 over the P/R points, then map to a threshold index j-1 (clamped).
            f1 = (2 * p * r) / (p + r + 1e-12)
            j = int(np.nanargmax(f1))
            if len(thr) > 0:
                thresholds[i] = float(thr[max(min(j - 1, len(thr) - 1), 0)])
        except Exception:
            thresholds[i] = 0.5
    return thresholds


def crossval_oof_probs(
    X_text: np.ndarray,
    Y: np.ndarray,
    *,
    make_vectorizer,
    make_clf,
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    Produce out-of-fold probabilities for the entire dataset using MultilabelStratifiedKFold.
    Returns:
      - oof_proba: (n_samples, n_labels)
      - fold_metrics: list of (micro_f1 at 0.5, macro_f1 at 0.5) for quick diagnostic
    """
    cv = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_proba = np.zeros_like(Y, dtype=float)
    covered = np.zeros(Y.shape[0], dtype=bool)
    fold_metrics: List[Tuple[float, float]] = []

    print(f"🚀 Starting {n_splits}-fold OOF generation...")
    for fold, (tr, te) in enumerate(cv.split(X_text, Y), 1):
        print(f"\n===== Fold {fold}/{n_splits} =====")
        vec = make_vectorizer()
        X_tr = vec.fit_transform(X_text[tr])
        X_te = vec.transform(X_text[te])
        print(f"🧠 TF-IDF built: {X_tr.shape[1]} features")

        clf = make_clf()
        clf.fit(X_tr, Y[tr])
        Pte = clf.predict_proba(X_te)
        oof_proba[te] = Pte
        covered[te] = True

        # Quick diagnostic at 0.5 threshold
        y_pred_tmp = (Pte >= 0.5).astype(int)
        micro = f1_score(Y[te], y_pred_tmp, average="micro", zero_division=0)
        macro = f1_score(Y[te], y_pred_tmp, average="macro", zero_division=0)
        print(f"📏 Fold {fold} micro-F1@0.5: {micro:.4f} | macro-F1@0.5: {macro:.4f}")
        fold_metrics.append((micro, macro))

    assert covered.all(), "OOF coverage incomplete"
    print("✅ OOF probability matrix complete.")
    return oof_proba, fold_metrics


def ensure_at_least_one_label(y_pred: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """If a row has zero positives, set the argmax label to 1."""
    none_mask = (y_pred.sum(axis=1) == 0)
    if np.any(none_mask):
        y_pred[none_mask, np.argmax(proba[none_mask], axis=1)] = 1
    return y_pred


def final_refit_full(
    X_text: np.ndarray,
    Y: np.ndarray,
    *,
    make_vectorizer,
    make_clf,
):
    """Refit the vectorizer and classifier on 100% of the data."""
    vec = make_vectorizer()
    X_full = vec.fit_transform(X_text)
    clf = make_clf()
    clf.fit(X_full, Y)
    return vec, clf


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
    print(f"🧾 Saved classification report (OOF, tuned thresholds) → {report_path}")


# -----------------------------
# CLI / Main
# -----------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GoEmotions multilabel sentiment model (prod-ready).")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory containing goemotions_*.csv")
    parser.add_argument("--models_dir", type=str, default="./models", help="Output directory for saved model")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # Vectorizer / model knobs
    parser.add_argument("--n_splits", type=int, default=5, help="Number of CV folds for OOF")
    parser.add_argument("--tfidf_max_features", type=int, default=100_000, help="Max TF-IDF features")
    parser.add_argument("--tfidf_min_df", type=int, default=5, help="Min document frequency for TF-IDF")
    parser.add_argument("--ngram_max", type=int, default=2, help="Use word n-grams (1, ngram_max)")
    parser.add_argument("--alpha", type=float, default=1e-4, help="SGDClassifier alpha (L2 strength)")

    # Behavior toggles
    parser.add_argument("--force_one_label", action="store_true",
                        help="Ensure at least one label per sample when computing OOF metrics/preds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)

    # 1) Load data
    data = load_goemotions(data_dir)
    X_text = data["text"].astype(str).values
    Y = data.drop(columns=["text"]).astype(int).values
    label_names = list(data.columns[1:])

    # Builders use args so OOF and final refit are fully aligned
    def make_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            max_features=args.tfidf_max_features,
            min_df=args.tfidf_min_df,
            ngram_range=(1, args.ngram_max),
            stop_words="english",
            lowercase=True,
        )

    def make_clf() -> OneVsRestClassifier:
        # log_loss gives predict_proba; balanced often helps multilabel skew
        base = SGDClassifier(
            loss="log_loss",
            alpha=args.alpha,
            penalty="l2",
            class_weight="balanced",
            max_iter=1000,
            tol=1e-4,
            random_state=args.seed,
        )
        return OneVsRestClassifier(base, n_jobs=None)

    # 2) OOF probabilities via CV
    oof_proba, fold_scores = crossval_oof_probs(
        X_text,
        Y,
        make_vectorizer=make_vectorizer,
        make_clf=make_clf,
        n_splits=args.n_splits,
        seed=args.seed,
    )

    # 3) Tune thresholds from OOF
    print("\n⚙️  Tuning per-label thresholds from OOF probabilities...")
    thresholds = tune_thresholds_from_scores(Y, oof_proba)
    print("✅ Thresholds tuned.")

    # 4) Compute honest OOF metrics & report with tuned thresholds
    y_pred_oof = (oof_proba >= thresholds).astype(int)
    if args.force_one_label:
        y_pred_oof = ensure_at_least_one_label(y_pred_oof, oof_proba)

    oof_micro = f1_score(Y, y_pred_oof, average="micro", zero_division=0)
    oof_macro = f1_score(Y, y_pred_oof, average="macro", zero_division=0)
    report = classification_report(Y, y_pred_oof, target_names=label_names, zero_division=0)

    cv_micro_mean = float(np.mean([m for m, _ in fold_scores]))
    cv_macro_mean = float(np.mean([M for _, M in fold_scores]))
    print(
        f"\n📊 OOF metrics with tuned thresholds → micro-F1: {oof_micro:.4f} | macro-F1: {oof_macro:.4f}"
    )
    print(
        f"🧪 (Diagnostic) Mean fold F1@0.5 → micro: {cv_micro_mean:.4f} | macro: {cv_macro_mean:.4f}"
    )

    # 5) Final refit on 100% data
    print("\n🔁 Re-fitting on 100% of the data with chosen params...")
    vectorizer, clf = final_refit_full(
        X_text,
        Y,
        make_vectorizer=make_vectorizer,
        make_clf=make_clf,
    )
    print("✅ Final refit complete.")

    # 6) Save bundle + meta + OOF report
    save_model_bundle(
        models_dir,
        vectorizer=vectorizer,
        clf=clf,
        thresholds=thresholds,
        label_names=label_names,
        metrics={
            "cv_micro_f1_mean_at_0.5": cv_micro_mean,
            "cv_macro_f1_mean_at_0.5": cv_macro_mean,
            "oof_micro_f1_tuned": float(oof_micro),
            "oof_macro_f1_tuned": float(oof_macro),
            "n_splits": args.n_splits,
            "tfidf_max_features": args.tfidf_max_features,
            "tfidf_min_df": args.tfidf_min_df,
            "ngram_max": args.ngram_max,
            "alpha": args.alpha,
            "force_one_label": bool(args.force_one_label),
        },
        report=report,
    )

    print("\n🎉 Done. Model bundle + meta + OOF report saved.")


if __name__ == "__main__":
    main()
