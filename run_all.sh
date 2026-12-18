#!/usr/bin/env bash
# Rebuild every result from the raw data.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
# Parallelism is across model fits, so each fit uses one thread.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$PYTHON" -m unittest discover tests
"$PYTHON" src/validate.py
"$PYTHON" src/paper_experiment.py
"$PYTHON" src/final_test.py
"$PYTHON" src/plots.py
