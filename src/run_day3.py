"""
run_day3.py
-----------
Convenience orchestrator that runs the full Day 3 ML pipeline.

Requires Day 1 to have already been run (needs data/entity_dataset.csv).

Run
---
    python src/run_day3.py
"""

from __future__ import annotations

import train_models


def main() -> None:
    print("=" * 70)
    print("DAY 3 PIPELINE START")
    print("=" * 70)

    train_models.main()

    print("\n" + "=" * 70)
    print("DAY 3 PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
