#!/bin/bash
# Submit the Stage 2 TP strategy benchmarks as parallel jobs, one per TP and weight.
# Run on the lab login node from this directory. Results go to
# ${BENCH_SCRATCH:-$HOME/playground/scratch}/natto_ops/stage2/; set CODE and BENCH_SCRATCH to override.
set -eu
for tp in edge atom; do
    for L in 2 3; do
        sbatch --job-name="natto-tp-$tp-L$L" tp.sbatch "$tp" "$L"
    done
done
