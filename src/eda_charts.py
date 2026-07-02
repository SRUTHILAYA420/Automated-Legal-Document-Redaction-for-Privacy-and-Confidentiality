"""
eda_charts.py
-------------
DAY 1 - Exploratory Data Analysis charts.

Generates:
    charts/missing_values.png     -> missing values per column (pre-cleaning)
    charts/entity_distribution.png-> count of each entity type in entity_dataset.csv
    charts/document_length.png    -> distribution of document text length

Run
---
    python src/eda_charts.py
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless backend, safe for scripts / CI / servers

import matplotlib.pyplot as plt
import pandas as pd

from config import (
    CHARTS_DIR,
    ENTITY_DATASET_CSV,
    LEGAL_DOCUMENTS_CSV,
    ensure_directories,
)

plt.style.use("seaborn-v0_8-darkgrid")


def chart_missing_values(df: pd.DataFrame) -> None:
    missing_counts = df.isna().sum()
    missing_counts = missing_counts[missing_counts >= 0].sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(missing_counts.index, missing_counts.values, color="#c0392b")
    ax.set_title("Missing Values per Column (Raw legal_documents.csv)", fontsize=14)
    ax.set_ylabel("Missing Value Count")
    ax.set_xlabel("Column")
    plt.xticks(rotation=75, ha="right")
    plt.tight_layout()

    out_path = CHARTS_DIR / "missing_values.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def chart_entity_distribution(entity_df: pd.DataFrame) -> None:
    counts = entity_df["Entity"].value_counts()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(counts.index, counts.values, color="#2980b9")
    ax.set_title("Entity Type Distribution (entity_dataset.csv)", fontsize=14)
    ax.set_ylabel("Count")
    ax.set_xlabel("Entity Type")
    plt.xticks(rotation=75, ha="right")
    plt.tight_layout()

    out_path = CHARTS_DIR / "entity_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def chart_document_length(df: pd.DataFrame) -> None:
    lengths = df["Full_Document_Text"].dropna().astype(str).str.len()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(lengths, bins=40, color="#27ae60", edgecolor="black", alpha=0.8)
    ax.set_title("Distribution of Legal Document Length (characters)", fontsize=14)
    ax.set_xlabel("Document Length (characters)")
    ax.set_ylabel("Frequency")
    plt.tight_layout()

    out_path = CHARTS_DIR / "document_length.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def main() -> None:
    ensure_directories()

    legal_df = pd.read_csv(LEGAL_DOCUMENTS_CSV, encoding="utf-8-sig")
    entity_df = pd.read_csv(ENTITY_DATASET_CSV, encoding="utf-8-sig")

    chart_missing_values(legal_df)
    chart_entity_distribution(entity_df)
    chart_document_length(legal_df)

    print("\nDay 1 EDA charts complete.")


if __name__ == "__main__":
    main()
