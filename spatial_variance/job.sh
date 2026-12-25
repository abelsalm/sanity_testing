#!/bin/bash
#SBATCH -p standard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=120
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/data-master/runs/2026-12-25-local-smoothness/logs/%x_%j.out
# usage: job.sh <script.py> args...   (single-threaded algebra, one process per CPU)
set -euo pipefail
export NUMBA_CACHE_DIR=/data-master/runs/2026-12-24-spatial-variance/.numba OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "commit ${COMMIT:-unknown} node $(hostname) cpus $SLURM_CPUS_PER_TASK : $*"; cd /data-master/code/sanity_testing/spatial_variance; exec /data-master/conda/envs/spatialvar/bin/python "$@"
