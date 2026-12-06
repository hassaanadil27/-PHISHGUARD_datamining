"""Run the full PhishGuard experiment pipeline.

Examples
--------
Full run (recommended):
    python scripts/run_pipeline.py

Fast run without cross-validation / tuning / domain-grouped experiment:
    python scripts/run_pipeline.py --skip-cv --skip-domain-grouped

Custom sample sizes:
    python scripts/run_pipeline.py --cv-sample 20000 --rq1-sample 80000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.final_pipeline import run_all  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="PhishGuard experiment pipeline")
    parser.add_argument("--cv-sample", type=int, default=30000)
    parser.add_argument("--rq1-sample", type=int, default=80000)
    parser.add_argument("--ranking-sample", type=int, default=80000)
    parser.add_argument("--cluster-sample", type=int, default=15000)
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--skip-domain-grouped", action="store_true")
    args = parser.parse_args()

    run_all(
        cv_sample=args.cv_sample,
        rq1_sample=args.rq1_sample,
        ranking_sample=args.ranking_sample,
        cluster_sample=args.cluster_sample,
        skip_cv=args.skip_cv,
        skip_domain_grouped=args.skip_domain_grouped,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
