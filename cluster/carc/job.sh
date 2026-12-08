#!/bin/bash
set -euo pipefail

: "${SLURM_JOB_ID:?Submit this script with scripts/carc_jobs.py}"
: "${CARC_ENV_PREFIX:?Missing Python environment prefix}"
: "${CARC_OUTPUT_ROOT:?Missing run output root}"

module purge
module load conda
eval "$(conda shell.bash hook)"
conda activate "$CARC_ENV_PREFIX"

export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
exec "$CARC_ENV_PREFIX/bin/python" -u scripts/carc_jobs.py run "$@"
