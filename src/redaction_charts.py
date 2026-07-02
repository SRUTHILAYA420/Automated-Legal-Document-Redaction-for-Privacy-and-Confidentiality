"""
redaction_charts.py
--------------------
DAY 2 - Redaction statistics charts.

Generates:
    charts/regex_matches.png            -> total matches per rule used
    charts/sensitive_entity_frequency.png-> total matches per entity type
    charts/top_redacted_entities.png     -> top 10 most frequently redacted
                                             entity values (value counts)

Run
---
    python src/redaction_charts.py
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from config import AUDIT_LOG_CSV, CHARTS_DIR, ensure_directories

plt.style.use("seaborn-v0_8-darkgrid")


def chart_regex_matches(audit_df: pd.DataFrame) -> None:
    counts = audit_df["Rule_Used"].value_counts()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(counts.index, counts.values, color="#8e44ad")
    ax.set_title("Regex Rule Matches (Day 2 Redaction)", fontsize=14)
    ax.set_ylabel("Number of Matches")
    ax.set_xlabel("Rule Used")
    plt.xticks(rotation=75, ha="right")
    plt.tight_layout()

    out_path = CHARTS_DIR / "regex_matches.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def chart_sensitive_entity_frequency(audit_df: pd.DataFrame) -> None:
    counts = audit_df["Detected_Entity"].value_counts()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(counts.index, counts.values, color="#d35400")
    ax.set_title("Sensitive Entity Frequency (Detected & Redacted)", fontsize=14)
    ax.set_ylabel("Frequency")
    ax.set_xlabel("Entity Type")
    plt.xticks(rotation=75, ha="right")
    plt.tight_layout()

    out_path = CHARTS_DIR / "sensitive_entity_frequency.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def chart_top_redacted_entities(audit_df: pd.DataFrame, top_n: int = 10) -> None:
    counts = audit_df["Detected_Entity"].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(counts.index[::-1], counts.values[::-1], color="#16a085")
    ax.set_title(f"Top {top_n} Redacted Entity Types", fontsize=14)
    ax.set_xlabel("Redaction Count")
    plt.tight_layout()

    out_path = CHARTS_DIR / "top_redacted_entities.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def main() -> None:
    ensure_directories()

    audit_df = pd.read_csv(AUDIT_LOG_CSV, encoding="utf-8-sig")
    if audit_df.empty:
        print("Audit log is empty — run redaction_engine.py first.")
        return

    chart_regex_matches(audit_df)
    chart_sensitive_entity_frequency(audit_df)
    chart_top_redacted_entities(audit_df)

    print("\nDay 2 redaction charts complete.")


if __name__ == "__main__":
    main()
