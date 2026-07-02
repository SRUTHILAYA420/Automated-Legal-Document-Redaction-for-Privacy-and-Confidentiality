"""
train_models.py
----------------
DAY 3 - Machine Learning baseline for legal entity classification.

Uses data/entity_dataset.csv (Text, Entity, Label) to train and compare
five classical ML models that predict the coarse entity Label of a given
text span (PERSON, CONTACT, GOVT_ID, LEGAL_ENTITY, LEGAL_REF, LOCATION,
FINANCIAL, ORG, DATE). This acts as an ML-based complement to the Day 2
rule-based redaction engine — useful for catching entities that don't
follow a strict regex pattern.

Pipeline
--------
    1. Load entity_dataset.csv
    2. Preprocess text (lowercase, trim)
    3. TF-IDF vectorization (character + word n-grams work well for short,
       identifier-like strings such as PAN numbers or phone numbers)
    4. Train/test split (stratified)
    5. Train 5 models: Logistic Regression, Decision Tree, Random Forest,
       Naive Bayes, Linear SVM
    6. Evaluate: Accuracy, Precision, Recall, F1, ROC-AUC (macro, OVR),
       Confusion Matrix, Classification Report
    7. Select the best model (highest macro F1) and persist it
    8. Save charts + evaluation_report.txt

Outputs
-------
models/redaction_classifier.pkl   -> best-performing trained model
models/tfidf_vectorizer.pkl       -> fitted TF-IDF vectorizer
models/label_encoder.pkl          -> fitted LabelEncoder
outputs/evaluation_report.txt     -> full text evaluation report
outputs/model_comparison.csv      -> metrics table for all 5 models
charts/accuracy_comparison.png
charts/roc_curve.png
charts/confusion_matrix.png
charts/precision_recall.png
charts/feature_importance.png

Run
---
    python src/train_models.py
"""

from __future__ import annotations

import warnings
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.calibration import CalibratedClassifierCV

from config import (
    CHARTS_DIR,
    ENTITY_DATASET_CSV,
    EVALUATION_REPORT_TXT,
    LABEL_ENCODER_PKL,
    MODEL_COMPARISON_CSV,
    MODELS_DIR,
    RANDOM_SEED,
    REDACTION_CLASSIFIER_PKL,
    TFIDF_VECTORIZER_PKL,
    ensure_directories,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
plt.style.use("seaborn-v0_8-darkgrid")


# ---------------------------------------------------------------------------
# Data loading & preprocessing
# ---------------------------------------------------------------------------
def load_and_preprocess() -> pd.DataFrame:
    print(f"Loading entity dataset from: {ENTITY_DATASET_CSV}")
    df = pd.read_csv(ENTITY_DATASET_CSV, encoding="utf-8-sig")
    df = df.dropna(subset=["Text", "Label"])
    df["Text"] = df["Text"].astype(str).str.strip().str.lower()
    df = df[df["Text"].str.len() > 0].reset_index(drop=True)
    print(f"Loaded {len(df)} labeled entity examples across {df['Label'].nunique()} classes.")
    print("Class distribution:")
    print(df["Label"].value_counts().to_string())
    return df


def vectorize_and_split(df: pd.DataFrame):
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        max_features=5000,
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(df["Text"])

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Label"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")
    print(f"TF-IDF feature count: {X_train.shape[1]}")
    return X_train, X_test, y_train, y_test, vectorizer, label_encoder


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------
def build_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_SEED, max_depth=30),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(random_state=RANDOM_SEED, max_iter=5000),
    }


def get_probability_scores(model, X_test):
    """
    Return per-class probability-like scores for ROC-AUC computation.
    LinearSVC has no predict_proba, so it is wrapped with
    CalibratedClassifierCV (Platt scaling) purely for scoring purposes.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        if scores.ndim == 1:
            scores = np.vstack([-scores, scores]).T
        # min-max normalize per row so scores behave like probabilities
        scores = (scores - scores.min(axis=1, keepdims=True)) / (
            scores.max(axis=1, keepdims=True) - scores.min(axis=1, keepdims=True) + 1e-9
        )
        return scores
    return None


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------
def train_and_evaluate_all(X_train, X_test, y_train, y_test, label_encoder):
    models = build_models()
    results = {}
    trained_models = {}

    n_classes = len(label_encoder.classes_)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

    for name, model in models.items():
        print(f"\nTraining: {name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        # ROC-AUC (macro, one-vs-rest)
        try:
            if name == "Linear SVM":
                calibrated = CalibratedClassifierCV(model, cv=3)
                calibrated.fit(X_train, y_train)
                y_scores = calibrated.predict_proba(X_test)
            else:
                y_scores = get_probability_scores(model, X_test)
            roc_auc = roc_auc_score(
                y_test_bin, y_scores, average="macro", multi_class="ovr"
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            print(f"  ROC-AUC could not be computed for {name}: {exc}")
            roc_auc = np.nan
            y_scores = None

        report = classification_report(
            y_test, y_pred, target_names=label_encoder.classes_, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1_Score": f1,
            "ROC_AUC": roc_auc,
            "Classification_Report": report,
            "Confusion_Matrix": cm,
            "y_scores": y_scores,
        }
        trained_models[name] = model

        print(
            f"  Accuracy={acc:.4f}  Precision={prec:.4f}  "
            f"Recall={rec:.4f}  F1={f1:.4f}  ROC-AUC={roc_auc:.4f}"
        )

    return results, trained_models, y_test_bin


def select_best_model(results: dict) -> str:
    best_name = max(results, key=lambda name: results[name]["F1_Score"])
    print(f"\nBest model selected (highest macro F1): {best_name}")
    return best_name


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def write_evaluation_report(results: dict, best_model_name: str, label_encoder) -> None:
    lines = []
    lines.append("=" * 80)
    lines.append("AUTOMATED LEGAL DOCUMENT REDACTION - DAY 3 MODEL EVALUATION REPORT")
    lines.append("=" * 80)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Classes: {', '.join(label_encoder.classes_)}")
    lines.append("")

    for name, res in results.items():
        lines.append("-" * 80)
        lines.append(f"MODEL: {name}")
        lines.append("-" * 80)
        lines.append(f"Accuracy   : {res['Accuracy']:.4f}")
        lines.append(f"Precision  : {res['Precision']:.4f}  (macro-averaged)")
        lines.append(f"Recall     : {res['Recall']:.4f}  (macro-averaged)")
        lines.append(f"F1 Score   : {res['F1_Score']:.4f}  (macro-averaged)")
        lines.append(f"ROC AUC    : {res['ROC_AUC']:.4f}  (macro, one-vs-rest)")
        lines.append("")
        lines.append("Classification Report:")
        lines.append(res["Classification_Report"])
        lines.append("")
        lines.append("Confusion Matrix:")
        lines.append(np.array2string(res["Confusion_Matrix"]))
        lines.append("")

    lines.append("=" * 80)
    lines.append(f"BEST MODEL (highest macro F1-score): {best_model_name}")
    lines.append(f"Saved to: {REDACTION_CLASSIFIER_PKL.name}")
    lines.append("=" * 80)

    EVALUATION_REPORT_TXT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {EVALUATION_REPORT_TXT}")


def write_comparison_csv(results: dict) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": res["Accuracy"],
                "Precision": res["Precision"],
                "Recall": res["Recall"],
                "F1_Score": res["F1_Score"],
                "ROC_AUC": res["ROC_AUC"],
            }
        )
    comparison_df = pd.DataFrame(rows).sort_values("F1_Score", ascending=False)
    comparison_df.to_csv(MODEL_COMPARISON_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved: {MODEL_COMPARISON_CSV}")
    return comparison_df


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def chart_accuracy_comparison(comparison_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]
    x = np.arange(len(comparison_df))
    width = 0.2

    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, comparison_df[metric], width, label=metric)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(comparison_df["Model"], rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — Accuracy / Precision / Recall / F1", fontsize=14)
    ax.legend()
    plt.tight_layout()

    out_path = CHARTS_DIR / "accuracy_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def chart_roc_curve(results: dict, y_test_bin, label_encoder, best_model_name: str) -> None:
    y_scores = results[best_model_name]["y_scores"]
    if y_scores is None:
        print("Skipping ROC curve chart (no scores available for best model).")
        return

    n_classes = len(label_encoder.classes_)
    fig, ax = plt.subplots(figsize=(9, 8))

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_scores[:, i])
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{label_encoder.classes_[i]} (AUC={roc_auc_val:.2f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve (One-vs-Rest) — Best Model: {best_model_name}", fontsize=13)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()

    out_path = CHARTS_DIR / "roc_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def chart_confusion_matrix(results: dict, label_encoder, best_model_name: str) -> None:
    cm = results[best_model_name]["Confusion_Matrix"]
    fig, ax = plt.subplots(figsize=(9, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=75, colorbar=True)
    ax.set_title(f"Confusion Matrix — Best Model: {best_model_name}", fontsize=13)
    plt.tight_layout()

    out_path = CHARTS_DIR / "confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def chart_precision_recall(comparison_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(comparison_df["Recall"], comparison_df["Precision"], s=120, color="#c0392b")

    for _, row in comparison_df.iterrows():
        ax.annotate(
            row["Model"],
            (row["Recall"], row["Precision"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
        )

    ax.set_xlabel("Recall (macro)")
    ax.set_ylabel("Precision (macro)")
    ax.set_title("Precision vs Recall — All Models", fontsize=14)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()

    out_path = CHARTS_DIR / "precision_recall.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def chart_feature_importance(trained_models: dict, vectorizer, best_model_name: str) -> None:
    model = trained_models[best_model_name]
    feature_names = np.array(vectorizer.get_feature_names_out())

    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        # Multi-class linear model: average absolute coefficient across classes
        importances = np.abs(model.coef_).mean(axis=0)
        importances = np.asarray(importances).ravel()

    if importances is None:
        print(f"Skipping feature importance chart ({best_model_name} has no importances/coef_).")
        return

    top_n = 20
    top_indices = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(feature_names[top_indices], importances[top_indices], color="#2c3e50")
    ax.set_title(f"Top {top_n} Feature Importances — {best_model_name}", fontsize=13)
    ax.set_xlabel("Importance")
    plt.tight_layout()

    out_path = CHARTS_DIR / "feature_importance.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_directories()

    df = load_and_preprocess()
    X_train, X_test, y_train, y_test, vectorizer, label_encoder = vectorize_and_split(df)

    results, trained_models, y_test_bin = train_and_evaluate_all(
        X_train, X_test, y_train, y_test, label_encoder
    )

    best_model_name = select_best_model(results)
    best_model = trained_models[best_model_name]

    write_evaluation_report(results, best_model_name, label_encoder)
    comparison_df = write_comparison_csv(results)

    chart_accuracy_comparison(comparison_df)
    chart_roc_curve(results, y_test_bin, label_encoder, best_model_name)
    chart_confusion_matrix(results, label_encoder, best_model_name)
    chart_precision_recall(comparison_df)
    chart_feature_importance(trained_models, vectorizer, best_model_name)

    # Persist the best model + preprocessing artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, REDACTION_CLASSIFIER_PKL)
    joblib.dump(vectorizer, TFIDF_VECTORIZER_PKL)
    joblib.dump(label_encoder, LABEL_ENCODER_PKL)
    print(f"\nSaved best model ({best_model_name}) to: {REDACTION_CLASSIFIER_PKL}")
    print(f"Saved TF-IDF vectorizer to: {TFIDF_VECTORIZER_PKL}")
    print(f"Saved label encoder to: {LABEL_ENCODER_PKL}")

    print("\nDay 3 ML pipeline complete.")


if __name__ == "__main__":
    main()
