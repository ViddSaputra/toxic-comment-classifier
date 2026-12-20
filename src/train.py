"""Reproducible training and evaluation script for the Toxic Comment Classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import load_slang_dict, preprocess_text

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "data.csv"
DEFAULT_CLEAN_PATH = ROOT_DIR / "data" / "data_clean.csv"
DEFAULT_KAMUS_PATH = ROOT_DIR / "data" / "new_kamusalay.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "model" / "pipeline_final.joblib"
DEFAULT_METRICS_PATH = ROOT_DIR / "model" / "metrics.json"


def build_candidates() -> dict[str, Pipeline]:
    """Return candidate classification pipelines to benchmark via cross-validation."""
    word_tfidf = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )

    word_char_tfidf = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    max_features=8000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=12000,
                    sublinear_tf=True,
                    min_df=3,
                ),
            ),
        ]
    )

    return {
        "logreg_word": Pipeline(
            [
                ("features", word_tfidf),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "logreg_word_char": Pipeline(
            [
                ("features", word_char_tfidf),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "linear_svc_word_char": Pipeline(
            [
                ("features", word_char_tfidf),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, class_weight="balanced", random_state=42),
                        cv=3,
                    ),
                ),
            ]
        ),
        "multinomial_nb_word": Pipeline(
            [
                ("features", word_tfidf),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
    }


def prepare_dataset(
    data_path: Path = DEFAULT_DATA_PATH,
    kamus_path: Path = DEFAULT_KAMUS_PATH,
    clean_output_path: Path | None = DEFAULT_CLEAN_PATH,
) -> pd.DataFrame:
    """Load raw data, deduplicate, define toxic = (HS | Abusive), and preprocess text."""
    df = pd.read_csv(data_path, encoding="latin-1")
    df = df.drop_duplicates().copy()

    # Combined target: Hate Speech OR Abusive language -> Toxic (1)
    df["toxic"] = ((df["HS"] == 1) | (df["Abusive"] == 1)).astype(int)

    slang_dict = load_slang_dict(kamus_path)
    df["clean_tweet"] = df["Tweet"].apply(lambda t: preprocess_text(t, slang_dict))
    df = df[df["clean_tweet"].str.strip() != ""].reset_index(drop=True)

    if clean_output_path is not None:
        clean_output_path.parent.mkdir(parents=True, exist_ok=True)
        df[["clean_tweet", "toxic", "HS", "Abusive"]].to_csv(clean_output_path, index=False)

    return df


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    kamus_path: Path = DEFAULT_KAMUS_PATH,
    clean_output_path: Path = DEFAULT_CLEAN_PATH,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    metrics_output_path: Path = DEFAULT_METRICS_PATH,
) -> dict:
    """Benchmark candidates, train the best pipeline, evaluate on test set, and persist artifacts."""
    df = prepare_dataset(data_path=data_path, kamus_path=kamus_path, clean_output_path=clean_output_path)
    X = df["clean_tweet"]
    y = df["toxic"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidates()
    cv_results: dict[str, dict[str, float]] = {}

    best_name = ""
    best_cv_f1 = -1.0

    for name, pipe in candidates.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        mean_f1 = float(scores.mean())
        std_f1 = float(scores.std())
        cv_results[name] = {"cv_f1_mean": round(mean_f1, 4), "cv_f1_std": round(std_f1, 4)}
        print(f"[CV] {name:<22} F1 = {mean_f1:.4f} ± {std_f1:.4f}")
        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_name = name

    best_pipeline = candidates[best_name]
    best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]

    report_dict = classification_report(y_test, y_pred, output_dict=True)
    metrics = {
        "target_definition": "toxic = (HS == 1) | (Abusive == 1)",
        "dataset_rows_after_cleaning": int(len(df)),
        "label_distribution": {
            "non_toxic": int((y == 0).sum()),
            "toxic": int((y == 1).sum()),
        },
        "selected_model": best_name,
        "cv_results": cv_results,
        "test_metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_toxic": round(float(precision_score(y_test, y_pred)), 4),
            "recall_toxic": round(float(recall_score(y_test, y_pred)), 4),
            "f1_toxic": round(float(f1_score(y_test, y_pred)), 4),
            "f1_non_toxic": round(float(report_dict["0"]["f1-score"]), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        },
    }

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_output_path)

    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nSelected model: {best_name}")
    print(classification_report(y_test, y_pred, target_names=["Non-Toxic", "Toxic"]))
    print(f"Saved pipeline to {model_output_path}")
    print(f"Saved metrics  to {metrics_output_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Indonesian Toxic Comment Classifier")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--kamus", type=Path, default=DEFAULT_KAMUS_PATH)
    parser.add_argument("--clean-out", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_PATH)
    args = parser.parse_args()

    train_and_evaluate(
        data_path=args.data,
        kamus_path=args.kamus,
        clean_output_path=args.clean_out,
        model_output_path=args.model_out,
        metrics_output_path=args.metrics_out,
    )


if __name__ == "__main__":
    main()
