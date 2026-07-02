"""
etl.py
------
DAY 1 - ETL (Extract, Transform, Load) pipeline for the legal documents
dataset.

Steps performed:
    1. Load data/legal_documents.csv
    2. Remove exact duplicate rows
    3. Handle null / missing values
    4. Normalize text (trim whitespace, consistent internal spacing)
    5. Lowercase a normalized copy of text columns (kept in separate
       '*_normalized' columns so the original, human-readable casing used
       for redaction in Day 2 is preserved)
    6. Save the cleaned dataset

Run
---
    python src/etl.py
"""

from __future__ import annotations

import re

import pandas as pd

from config import LEGAL_DOCUMENTS_CLEANED_CSV, LEGAL_DOCUMENTS_CSV, ensure_directories

TEXT_COLUMNS = [
    "Person_Name", "Phone_Number", "Email", "Aadhaar", "PAN", "Passport",
    "Court_Name", "Judge_Name", "Lawyer_Name", "Case_Number", "FIR_Number",
    "Address", "PIN_Code", "IFSC", "Bank_Account", "Organization", "Date",
    "Legal_Paragraph", "Confidential_Keyword", "Full_Document_Text",
]


def load_data(path) -> pd.DataFrame:
    print(f"Loading data from: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    print(f"Loaded shape: {df.shape}")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "Document_ID"])
    df = df.drop_duplicates(subset="Document_ID", keep="first")
    after = len(df)
    print(f"Removed {before - after} duplicate rows ({before} -> {after})")
    return df.reset_index(drop=True)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    missing_before = df.isna().sum().sum()

    # Categorical / identifier columns -> fill with an explicit placeholder
    # so downstream redaction / ML steps never see NaN as a Python float.
    fill_value = "UNKNOWN"
    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna(fill_value)

    missing_after = df.isna().sum().sum()
    print(f"Filled missing values: {missing_before} -> {missing_after} remaining NaNs")
    return df


def normalize_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Trim leading/trailing whitespace, collapse internal multi-spaces, and
    create lowercase '*_normalized' helper columns for a subset of key
    identity columns (useful for fuzzy matching / grouping later).
    """

    def _clean(value: str) -> str:
        if not isinstance(value, str):
            return value
        value = value.strip()
        # Collapse repeated spaces/tabs but deliberately KEEP newline
        # characters intact — several Day 2 regex rules (e.g. COURT_NAME,
        # ORGANIZATION) rely on "\n" as a field boundary inside
        # Full_Document_Text, so collapsing all whitespace (including
        # newlines) into single spaces would make those rules over-match.
        value = re.sub(r"[ \t]+", " ", value)
        value = re.sub(r"\n{2,}", "\n", value)
        value = "\n".join(line.strip() for line in value.split("\n"))
        return value

    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(_clean)

    normalize_targets = ["Person_Name", "Organization", "Court_Name"]
    for col in normalize_targets:
        if col in df.columns:
            df[f"{col}_normalized"] = df[col].str.lower()

    print("Text normalization complete (trimmed + collapsed whitespace).")
    print(f"Added lowercase helper columns for: {normalize_targets}")
    return df


def save_cleaned_data(df: pd.DataFrame, path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved cleaned dataset: {path}  (rows={len(df)}, cols={df.shape[1]})")


def main() -> None:
    ensure_directories()
    df = load_data(LEGAL_DOCUMENTS_CSV)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = normalize_text(df)
    save_cleaned_data(df, LEGAL_DOCUMENTS_CLEANED_CSV)
    print("\nDay 1 ETL pipeline complete.")


if __name__ == "__main__":
    main()
