"""
run_day1.py
-----------
Convenience orchestrator that runs the full Day 1 pipeline in the correct
order:

    1. generate_dataset.py  -> data/legal_documents.csv, data/entity_dataset.csv
    2. etl.py                -> data/legal_documents_cleaned.csv
    3. eda_charts.py          -> charts/*.png

Run
---
    python src/run_day1.py
"""

from __future__ import annotations

import generate_dataset
import etl
import eda_charts


def main() -> None:
    print("=" * 70)
    print("DAY 1 PIPELINE START")
    print("=" * 70)

    print("\n[1/3] Generating dataset...")
    generate_dataset.main()

    print("\n[2/3] Running ETL...")
    etl.main()

    print("\n[3/3] Generating EDA charts...")
    eda_charts.main()

    print("\n" + "=" * 70)
    print("DAY 1 PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
