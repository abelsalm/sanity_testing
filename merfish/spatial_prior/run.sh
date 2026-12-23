#!/bin/bash
#SBATCH -p standard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=/data-master/runs/2026-12-23-spatial-prior-check/logs/%x_%j.out
# usage: run.sh <mouse folder of the Sanity run> <output folder> [number of slices, for a smoke test]
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "commit ${COMMIT:-unknown}"; time /data-master/conda/envs/sanity/bin/python /data-master/code/sanity_testing/merfish/spatial_prior/check_spatial.py "$@"
