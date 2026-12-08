#!/bin/bash
set -euo pipefail

: "${SLURM_JOB_ID:?Submit environment setup as a Slurm job}"
: "${CARC_ENV_PREFIX:?Set a separate environment prefix for this project}"

module purge
module load conda
eval "$(conda shell.bash hook)"
if [[ ! -x "$CARC_ENV_PREFIX/bin/python" ]]; then
    conda create --prefix "$CARC_ENV_PREFIX" python=3.11 pip -c conda-forge -y
fi
conda activate "$CARC_ENV_PREFIX"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
project_python="$CARC_ENV_PREFIX/bin/python"
"$project_python" -m pip --isolated install torch --index-url https://download.pytorch.org/whl/cpu
"$project_python" -m pip --isolated install -r requirements.txt -e './ramp_metering[dev]'
"$project_python" -m pip check
"$project_python" --version
"$project_python" -m pip freeze
