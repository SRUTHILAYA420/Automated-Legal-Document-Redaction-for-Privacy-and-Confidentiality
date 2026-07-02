"""
run_day2.py
-----------
Convenience orchestrator that runs the full Day 2 pipeline in order:

    1. redaction_engine.py  -> outputs/redacted_output.csv, audit_logs/audit_log.csv
    2. redaction_charts.py  -> charts/*.png

Requires Day 1 to have already been run (needs data/legal_documents_cleaned.csv).

Run
---
    python src/run_day2.py
"""

from __future__ import annotations

import redaction_engine
import redaction_charts


def main() -> None:
    print("=" * 70)
    print("DAY 2 PIPELINE START")
    print("=" * 70)

    print("\n[1/2] Running rule-based redaction engine...")
    redaction_engine.main()

    print("\n[2/2] Generating redaction charts...")
    redaction_charts.main()

    print("\n" + "=" * 70)
    print("DAY 2 PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
