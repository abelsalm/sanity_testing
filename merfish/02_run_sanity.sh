#!/bin/bash
#SBATCH -p standard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/data-master/runs/2026-12-23-sanity-merfish-luna/logs/%x_%j.out
# usage: 02_run_sanity.sh <csv> <output folder> [number of cells, for a smoke test]
set -euo pipefail
CSV=$1; OUT=$2; NCELLS=${3:-0}
RUN=/data-master/runs/2026-12-23-sanity-merfish-luna; REPO=/data-master/code/sanity_testing
export PATH=/data-master/conda/envs/sanity/bin:$PATH
T=${SLURM_CPUS_PER_TASK:-32}
echo "node $(hostname) cpu $(lscpu | grep 'Model name' | cut -d: -f2 | xargs) threads $T commit $(git -C $REPO rev-parse --short HEAD)"
mkdir -p "$OUT"
python $REPO/merfish/01_prepare.py "$CSV" "$OUT" --cells "$NCELLS"
[ -f "$OUT/timing.tsv" ] || printf "run\tcells\tthreads\tseconds\n" > "$OUT/timing.tsv"
for k in real half null; do   # one after the other, so that the times are not disturbed
  I=$OUT/input/$k; s=$(date +%s.%N)
  $RUN/build/bin/Sanity -f $I/counts.mtx -mtx_genes $I/genes.txt -mtx_cells $I/cells.txt -d $OUT/sanity_$k -n $T -npy --device cpu > $OUT/sanity_$k.log 2>&1
  e=$(date +%s.%N); printf "%s\t%s\t%s\t%.1f\n" $k $(wc -l < $I/cells.txt) $T $(echo "$e $s" | awk '{print $1-$2}') >> "$OUT/timing.tsv"
  rm -f $I/counts.mtx   # large text copy; can be rebuilt with 01_prepare.py
done
cat "$OUT/timing.tsv"
