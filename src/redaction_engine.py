"""
redaction_engine.py
--------------------
DAY 2 - Rule-Based Legal Document Redaction Engine.

Uses a library of Regex patterns (plus keyword lookups for organizations,
courts, judges, and lawyers) to detect sensitive entities inside each
document's Full_Document_Text and mask them with [REDACTED].

Detects:
    Email, Phone, PAN, Aadhaar, Passport, PIN Code, Date, Bank Account,
    IFSC, Credit Card, Case Number, FIR Number, Organization, Court,
    Judge, Lawyer

Outputs
-------
outputs/redacted_output.csv     -> Document_ID, Original_Text, Redacted_Text
audit_logs/audit_log.csv        -> Original_Text, Detected_Entity,
                                    Masked_Value, Timestamp, Rule_Used

Run
---
    python src/redaction_engine.py
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from config import (
    AUDIT_LOG_CSV,
    LEGAL_DOCUMENTS_CLEANED_CSV,
    REDACTED_OUTPUT_CSV,
    ensure_directories,
)

MASK = "[REDACTED]"

# ---------------------------------------------------------------------------
# Regex rule library
# ---------------------------------------------------------------------------
# Order matters: more specific / longer patterns are matched before more
# generic ones so that, e.g., a full bank account number is not partially
# consumed by a looser digit pattern first.
REGEX_RULES: list[tuple[str, str, re.Pattern]] = [
    (
        "EMAIL",
        "RULE_EMAIL_STANDARD",
        re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    ),
    (
        "PAN",
        "RULE_PAN_INDIA_FORMAT",
        re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    ),
    (
        "AADHAAR",
        "RULE_AADHAAR_12_DIGIT",
        re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b"),
    ),
    (
        "PASSPORT",
        "RULE_PASSPORT_INDIA_FORMAT",
        re.compile(r"\b[A-PR-WY][0-9]{7}\b"),
    ),
    (
        "IFSC",
        "RULE_IFSC_11_CHAR",
        re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    ),
    (
        "CREDIT_CARD",
        "RULE_CREDIT_CARD_16_DIGIT",
        re.compile(r"\b(?:\d[ -]?){13,16}\d\b(?<!\d{4}\s\d{4}\s\d{4})"),
    ),
    (
        "CASE_NUMBER",
        "RULE_CASE_NUMBER_FORMAT",
        # Handles formats such as CRL.A.7528/2023, W.P.(C).7063/2020,
        # CRL.M.C.123/2020, O.S.45/2019 — a case-type prefix built from
        # uppercase letters, dots, and optional parenthesised segments
        # like "(C)", followed by a dot-separated serial number and year.
        re.compile(r"\b[A-Z]{1,6}(?:\.[A-Z]{1,6}|\.\([A-Z]{1,4}\))*\.?\d{1,6}/\d{4}\b"),
    ),
    (
        "FIR_NUMBER",
        "RULE_FIR_NUMBER_FORMAT",
        re.compile(r"FIR No\.\s?\d{1,6}/\d{4}", re.IGNORECASE),
    ),
    (
        "PIN_CODE",
        "RULE_PIN_CODE_6_DIGIT",
        re.compile(r"\bPIN\s*-?\s*(\d{6})\b", re.IGNORECASE),
    ),
    (
        "BANK_ACCOUNT",
        "RULE_BANK_ACCOUNT_11_16_DIGIT",
        re.compile(r"\b\d{11,16}\b"),
    ),
    (
        "PHONE",
        "RULE_PHONE_INDIA_FORMAT",
        re.compile(r"(?:\+?91[-\s]?)?\d{5}[-\s]?\d{5}\b"),
    ),
    (
        "DATE",
        "RULE_DATE_DD_MM_YYYY",
        re.compile(r"\b\d{2}-\d{2}-\d{4}\b"),
    ),
]

# Keyword-based rules for named entities that don't follow a strict numeric
# pattern (court names, judge/lawyer honorifics, organization suffixes).
KEYWORD_RULES: list[tuple[str, str, re.Pattern]] = [
    (
        "JUDGE_NAME",
        "RULE_JUDGE_HONORIFIC",
        # Note: uses a literal space (not \s) between name tokens so the
        # match never crosses a newline into the next field's label.
        re.compile(r"\bJustice [A-Z][a-zA-Z.]+(?: [A-Z][a-zA-Z.]+)*"),
    ),
    (
        "LAWYER_NAME",
        "RULE_LAWYER_HONORIFIC",
        re.compile(r"\bAdv\. [A-Z][a-zA-Z.]+(?: [A-Z][a-zA-Z.]+)*"),
    ),
    (
        "COURT_NAME",
        "RULE_COURT_KEYWORD",
        re.compile(
            r"\b(?:High Court|Supreme Court|District Court|Sessions Court|"
            r"Family Court|Metropolitan Magistrate Court|"
            r"Consumer Disputes Redressal Commission)[^\n|]*"
        ),
    ),
    (
        "ORGANIZATION",
        "RULE_ORG_SUFFIX_KEYWORD",
        re.compile(
            r"\b[A-Z][A-Za-z&,. ]*\b(?:Ltd|Pvt Ltd|LLP|Inc|Group|Enterprises|"
            r"Associates|Corporation|Corp|Technologies|Traders|Exports|"
            r"Constructions|Logistics)\b"
        ),
    ),
]

ALL_RULES = REGEX_RULES + KEYWORD_RULES


# ---------------------------------------------------------------------------
# Core redaction logic
# ---------------------------------------------------------------------------
def redact_text(text: str, audit_rows: list[dict], document_id: str) -> str:
    """
    Apply every rule in ALL_RULES to `text`, replacing every match with
    [REDACTED] and appending one audit-log row per match found.

    Returns the fully redacted text.
    """
    if not isinstance(text, str) or not text:
        return text

    redacted = text
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for entity_name, rule_name, pattern in ALL_RULES:
        matches = list(pattern.finditer(redacted))
        if not matches:
            continue

        for match in reversed(matches):  # reverse -> index-safe replacement
            matched_value = match.group(0)
            start, end = match.span()
            redacted = redacted[:start] + MASK + redacted[end:]

            audit_rows.append(
                {
                    "Document_ID": document_id,
                    "Original_Text": matched_value,
                    "Detected_Entity": entity_name,
                    "Masked_Value": MASK,
                    "Timestamp": timestamp,
                    "Rule_Used": rule_name,
                }
            )

    return redacted


def redact_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Redact the Full_Document_Text column of every row.

    Returns:
        redacted_df -> Document_ID, Original_Text, Redacted_Text
        audit_df    -> full audit log across all documents
    """
    redacted_records = []
    audit_rows: list[dict] = []

    for _, row in df.iterrows():
        doc_id = row["Document_ID"]
        original_text = row["Full_Document_Text"]
        redacted_text = redact_text(original_text, audit_rows, doc_id)

        redacted_records.append(
            {
                "Document_ID": doc_id,
                "Original_Text": original_text,
                "Redacted_Text": redacted_text,
            }
        )

    redacted_df = pd.DataFrame(redacted_records)
    audit_df = pd.DataFrame(audit_rows)
    return redacted_df, audit_df


def main() -> None:
    ensure_directories()

    print(f"Loading cleaned documents from: {LEGAL_DOCUMENTS_CLEANED_CSV}")
    df = pd.read_csv(LEGAL_DOCUMENTS_CLEANED_CSV, encoding="utf-8-sig")
    print(f"Loaded {len(df)} documents.")

    print("Running rule-based redaction (this may take a moment)...")
    redacted_df, audit_df = redact_dataframe(df)

    redacted_df.to_csv(REDACTED_OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved: {REDACTED_OUTPUT_CSV}  (rows={len(redacted_df)})")

    audit_df.to_csv(AUDIT_LOG_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved: {AUDIT_LOG_CSV}  (rows={len(audit_df)})")

    print(f"\nTotal entities redacted across all documents: {len(audit_df)}")
    print("\nDay 2 rule-based redaction complete.")


if __name__ == "__main__":
    main()
