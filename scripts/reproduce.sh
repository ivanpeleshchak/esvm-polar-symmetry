#!/usr/bin/env bash
# Full reproduction: experiments -> tables -> figures -> checks (about 10 min on 2 CPU cores).
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/run_all.py --jobs "${JOBS:-2}"
python scripts/make_tables.py
python scripts/make_figures.py
python scripts/sanity_checks.py
