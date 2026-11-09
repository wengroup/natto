#!/bin/bash -l
# Stage 2 TP strategy benchmark for one TP kind and weight: sbatch tp.sbatch edge 2
# Submit all groups in parallel with submit_tp.sh.

#SBATCH --job-name=natto-tp
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --qos=high
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1

set -u
TP=$1
L=$2
CODE=${CODE:-$HOME/Packages/natto}
OUT=${BENCH_SCRATCH:-$HOME/playground/scratch}/natto_ops/stage2/tp_${TP}_L${L}_${SLURM_JOB_ID}.jsonl

module purge
conda activate carnet  # read-only use

mkdir -p "$(dirname "$OUT")"
nvidia-smi
cd "$CODE/dev/ops"

status=0
if [ "$TP" = edge ]; then
    # edges of 1000 and 4096 NaCl atoms at 32 neighbors
    for Nz in 1 2; do
        for rows in 32000 131072; do
            python bench_tp.py --tp edge --L "$L" --Nz "$Nz" --rows "$rows" \
                --device cuda --out "$OUT" || status=1
        done
    done
else
    for Nz in 1 2; do
        for rows in 1000 4096; do
            for species in 0 4; do  # weight tables of 4 species
                python bench_tp.py --tp atom --L "$L" --Nz "$Nz" --rows "$rows" \
                    --table "$species" --device cuda --out "$OUT" || status=1
            done
        done
    done
fi
exit $status
