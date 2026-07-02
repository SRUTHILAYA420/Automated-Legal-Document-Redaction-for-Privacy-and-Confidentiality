"""
generate_dataset.py
--------------------
DAY 1 - Synthetic Legal Document Dataset Generator.

Generates ~2000 realistic (but 100% synthetic / fake) legal documents that
contain a wide range of sensitive entities commonly found in Indian legal
paperwork:

    Person Name, Phone Number, Email, Aadhaar, PAN, Passport,
    Court Name, Judge Name, Lawyer Name, Case Number, FIR Number,
    Address, PIN Code, IFSC Code, Bank Account, Organization,
    Date, Legal Paragraph, Confidential Keywords

Outputs
-------
data/legal_documents.csv   -> one row per synthetic legal document
data/entity_dataset.csv    -> one row per (Text, Entity, Label) example,
                               used later for the Day 3 ML classifier

Run
---
    python src/generate_dataset.py
"""

from __future__ import annotations

import random
import string
from datetime import datetime, timedelta

import pandas as pd
from faker import Faker

from config import (
    ENTITY_DATASET_CSV,
    LEGAL_DOCUMENTS_CSV,
    NUM_DOCUMENTS,
    RANDOM_SEED,
    ensure_directories,
)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
random.seed(RANDOM_SEED)
fake = Faker("en_IN")
Faker.seed(RANDOM_SEED)

# ---------------------------------------------------------------------------
# Reference data used to build realistic Indian legal documents
# ---------------------------------------------------------------------------
COURT_TYPES = [
    "High Court of Delhi", "High Court of Bombay", "High Court of Madras",
    "High Court of Calcutta", "High Court of Karnataka", "Supreme Court of India",
    "District Court of Chennai", "District Court of Pune", "District Court of Lucknow",
    "Sessions Court of Bengaluru", "Family Court of Hyderabad",
    "Consumer Disputes Redressal Commission, Mumbai",
    "Metropolitan Magistrate Court, Delhi",
]

CASE_TYPES = ["CRL.A", "W.P.(C)", "C.S", "CIV.A", "CC", "FIR", "O.S", "M.A", "CRL.M.C"]

CONFIDENTIAL_KEYWORDS = [
    "CONFIDENTIAL", "PRIVILEGED AND CONFIDENTIAL", "FOR COURT USE ONLY",
    "NOT FOR DISCLOSURE", "SEALED RECORD", "RESTRICTED ACCESS",
    "IN-CAMERA PROCEEDING", "SUB-JUDICE", "PROTECTED WITNESS INFORMATION",
    "STRICTLY PRIVATE",
]

BANK_NAMES = ["SBIN", "HDFC", "ICIC", "PUNB", "UTIB", "BARB", "CNRB", "IDIB"]

LEGAL_PARAGRAPH_TEMPLATES = [
    "This agreement is entered into between the parties in accordance with "
    "the provisions of the Indian Contract Act, 1872, and shall be governed "
    "by the laws of India. Any dispute arising out of this agreement shall "
    "be subject to the exclusive jurisdiction of the courts at {city}.",

    "The petitioner herein respectfully submits that the respondent has "
    "failed to comply with the terms stipulated under Section {section} of "
    "the applicable statute, thereby causing wrongful loss to the "
    "petitioner, who now seeks appropriate relief before this Hon'ble Court.",

    "Whereas the accused was produced before the Hon'ble {court} on "
    "{date} in connection with FIR No. {fir}, the investigating officer "
    "has filed the chargesheet under the relevant sections of the Indian "
    "Penal Code for further proceedings.",

    "In witness whereof, the parties have set their hands on this deed on "
    "{date}, at {city}, in the presence of the undersigned witnesses, "
    "thereby affirming their free consent to all the clauses enumerated "
    "herein above.",

    "The Hon'ble Court, having heard the learned counsel for both parties "
    "and having perused the documents on record, is of the considered "
    "opinion that the matter requires further examination and accordingly "
    "lists the matter for the next hearing on {date}.",
]

ENTITY_LABEL_MAP = {
    "PERSON_NAME": "PERSON",
    "JUDGE_NAME": "PERSON",
    "LAWYER_NAME": "PERSON",
    "PHONE_NUMBER": "CONTACT",
    "EMAIL": "CONTACT",
    "AADHAAR": "GOVT_ID",
    "PAN": "GOVT_ID",
    "PASSPORT": "GOVT_ID",
    "COURT_NAME": "LEGAL_ENTITY",
    "CASE_NUMBER": "LEGAL_REF",
    "FIR_NUMBER": "LEGAL_REF",
    "ADDRESS": "LOCATION",
    "PIN_CODE": "LOCATION",
    "IFSC": "FINANCIAL",
    "BANK_ACCOUNT": "FINANCIAL",
    "ORGANIZATION": "ORG",
    "DATE": "DATE",
}


# ---------------------------------------------------------------------------
# Custom generators for entities that Faker does not provide out of the box
# ---------------------------------------------------------------------------
def generate_aadhaar() -> str:
    """Generate a fake 12-digit Aadhaar number formatted as XXXX XXXX XXXX."""
    digits = [str(random.randint(0, 9)) for _ in range(12)]
    return f"{''.join(digits[0:4])} {''.join(digits[4:8])} {''.join(digits[8:12])}"


def generate_pan() -> str:
    """Generate a fake PAN number in the real-world format AAAAA9999A."""
    letters1 = "".join(random.choices(string.ascii_uppercase, k=5))
    digits = "".join(random.choices(string.digits, k=4))
    letter2 = random.choice(string.ascii_uppercase)
    return f"{letters1}{digits}{letter2}"


def generate_passport() -> str:
    """Generate a fake Indian passport number: 1 letter + 7 digits."""
    letter = random.choice(string.ascii_uppercase)
    digits = "".join(random.choices(string.digits, k=7))
    return f"{letter}{digits}"


def generate_ifsc() -> str:
    """Generate a fake IFSC code: 4 letters + 0 + 6 alphanumeric."""
    bank = random.choice(BANK_NAMES)
    branch_code = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
    return f"{bank}0{branch_code}"


def generate_bank_account() -> str:
    """Generate a fake bank account number (11-16 digits)."""
    length = random.randint(11, 16)
    return "".join(random.choices(string.digits, k=length))


def generate_pin_code() -> str:
    """Generate a fake Indian PIN code (6 digits, does not start with 0)."""
    return str(random.randint(1, 8)) + "".join(random.choices(string.digits, k=5))


def generate_case_number() -> str:
    case_type = random.choice(CASE_TYPES)
    number = random.randint(1, 9999)
    year = random.randint(2015, 2026)
    return f"{case_type}.{number}/{year}"


def generate_fir_number() -> str:
    number = random.randint(1, 999)
    year = random.randint(2015, 2026)
    return f"FIR No. {number}/{year}"


def generate_confidential_keyword() -> str:
    return random.choice(CONFIDENTIAL_KEYWORDS)


def generate_legal_paragraph(city: str, date_str: str, court: str, fir: str) -> str:
    template = random.choice(LEGAL_PARAGRAPH_TEMPLATES)
    return template.format(
        city=city,
        section=random.randint(100, 500),
        court=court,
        date=date_str,
        fir=fir,
    )


def random_date(start_year: int = 2015, end_year: int = 2026) -> str:
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta_days = (end - start).days
    random_day = start + timedelta(days=random.randint(0, delta_days))
    return random_day.strftime("%d-%m-%Y")


# ---------------------------------------------------------------------------
# Document generation
# ---------------------------------------------------------------------------
def generate_single_document(doc_id: int) -> dict:
    """Generate one synthetic legal document as a dict of fields."""
    person_name = fake.name()
    judge_name = "Justice " + fake.name()
    lawyer_name = "Adv. " + fake.name()
    phone_number = fake.phone_number()
    email = fake.email()
    aadhaar = generate_aadhaar()
    pan = generate_pan()
    passport = generate_passport()
    court_name = random.choice(COURT_TYPES)
    case_number = generate_case_number()
    fir_number = generate_fir_number()
    address = fake.address().replace("\n", ", ")
    pin_code = generate_pin_code()
    ifsc = generate_ifsc()
    bank_account = generate_bank_account()
    organization = fake.company()
    city = fake.city()
    date_str = random_date()
    confidential_keyword = generate_confidential_keyword()
    legal_paragraph = generate_legal_paragraph(city, date_str, court_name, fir_number)

    full_text = (
        f"{confidential_keyword}\n"
        f"Case No.: {case_number} | {fir_number}\n"
        f"Court: {court_name}\n"
        f"Presiding Judge: {judge_name}\n"
        f"Counsel for the Petitioner: {lawyer_name}\n\n"
        f"Party Name: {person_name}\n"
        f"Contact Number: {phone_number}\n"
        f"Email Address: {email}\n"
        f"Aadhaar Number: {aadhaar}\n"
        f"PAN Number: {pan}\n"
        f"Passport Number: {passport}\n"
        f"Residential Address: {address}, PIN - {pin_code}\n"
        f"Bank Account Number: {bank_account}\n"
        f"IFSC Code: {ifsc}\n"
        f"Associated Organization: {organization}\n"
        f"Date of Filing: {date_str}\n\n"
        f"{legal_paragraph}"
    )

    return {
        "Document_ID": f"DOC{doc_id:05d}",
        "Person_Name": person_name,
        "Phone_Number": phone_number,
        "Email": email,
        "Aadhaar": aadhaar,
        "PAN": pan,
        "Passport": passport,
        "Court_Name": court_name,
        "Judge_Name": judge_name,
        "Lawyer_Name": lawyer_name,
        "Case_Number": case_number,
        "FIR_Number": fir_number,
        "Address": address,
        "PIN_Code": pin_code,
        "IFSC": ifsc,
        "Bank_Account": bank_account,
        "Organization": organization,
        "Date": date_str,
        "Legal_Paragraph": legal_paragraph,
        "Confidential_Keyword": confidential_keyword,
        "Full_Document_Text": full_text,
    }


def build_legal_documents_dataframe(num_documents: int) -> pd.DataFrame:
    records = [generate_single_document(i + 1) for i in range(num_documents)]
    df = pd.DataFrame(records)

    # Inject a small, realistic amount of "messiness" for the ETL step to
    # clean later: a few nulls, a few exact duplicates, and some extra
    # whitespace / inconsistent casing.
    null_indices = random.sample(range(len(df)), k=max(1, len(df) // 200))
    for idx in null_indices:
        col = random.choice(["Organization", "Lawyer_Name", "Email"])
        df.loc[idx, col] = None

    duplicate_rows = df.sample(n=max(1, len(df) // 100), random_state=RANDOM_SEED)
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    whitespace_indices = random.sample(range(len(df)), k=max(1, len(df) // 150))
    for idx in whitespace_indices:
        df.loc[idx, "Person_Name"] = f"   {df.loc[idx, 'Person_Name'].upper()}   "

    return df


def build_entity_dataset(legal_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a flat (Text, Entity, Label) dataset for the Day 3 ML classifier.

    Each row is one sensitive entity value extracted from a document, along
    with the entity type name and a coarse label group.
    """
    entity_columns = {
        "Person_Name": "PERSON_NAME",
        "Judge_Name": "JUDGE_NAME",
        "Lawyer_Name": "LAWYER_NAME",
        "Phone_Number": "PHONE_NUMBER",
        "Email": "EMAIL",
        "Aadhaar": "AADHAAR",
        "PAN": "PAN",
        "Passport": "PASSPORT",
        "Court_Name": "COURT_NAME",
        "Case_Number": "CASE_NUMBER",
        "FIR_Number": "FIR_NUMBER",
        "Address": "ADDRESS",
        "PIN_Code": "PIN_CODE",
        "IFSC": "IFSC",
        "Bank_Account": "BANK_ACCOUNT",
        "Organization": "ORGANIZATION",
        "Date": "DATE",
    }

    rows = []
    for _, row in legal_df.iterrows():
        for column, entity_name in entity_columns.items():
            value = row.get(column)
            if pd.isna(value):
                continue
            rows.append(
                {
                    "Text": str(value).strip(),
                    "Entity": entity_name,
                    "Label": ENTITY_LABEL_MAP.get(entity_name, "OTHER"),
                }
            )

    entity_df = pd.DataFrame(rows)
    return entity_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_directories()

    print(f"Generating {NUM_DOCUMENTS} synthetic legal documents...")
    legal_df = build_legal_documents_dataframe(NUM_DOCUMENTS)
    legal_df.to_csv(LEGAL_DOCUMENTS_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved: {LEGAL_DOCUMENTS_CSV}  (rows={len(legal_df)}, cols={legal_df.shape[1]})")

    print("Building entity-level dataset for ML training...")
    entity_df = build_entity_dataset(legal_df)
    entity_df.to_csv(ENTITY_DATASET_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved: {ENTITY_DATASET_CSV}  (rows={len(entity_df)}, cols={entity_df.shape[1]})")

    print("\nDay 1 dataset generation complete.")


if __name__ == "__main__":
    main()
