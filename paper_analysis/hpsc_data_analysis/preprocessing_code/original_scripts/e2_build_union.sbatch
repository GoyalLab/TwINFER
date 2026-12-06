#!/bin/bash
#SBATCH -A b1042
#SBATCH -p genomics
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=13G
#SBATCH -t 0:12:00
#SBATCH -J e2_build_union
#SBATCH --output=/gpfs/projects/b1255/yscher/slurm_logs/%x_%j.out
# The endo recipe on the 2-way run with singletCode on the pooled sheet of both samples and the across-sample criterion (ENDO_UNION=1); thresholds
# unchanged (clone_c5 = 5, 0, 30, 0; clone_id = singletCode defaults). Written to a new folder; the shipped files are not touched by this job.
# Sized from job 5202860 (the same build one sample at a time: 3 min 19, 9.4 GB, 2 min 43 CPU on 2 cores).
set -uo pipefail
cd "/gpfs/projects/b1255/yscher/Transcriptomic Distance"; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
mkdir -p datasets/twinfer_2way_endo/union_build
ENDO_UNION=1 ENDO_CR="datasets/twinfer_2way_endo/cellranger_out" ENDO_S3="datasets/twinfer_2way_endo/sidereaction/stepThree" ENDO_OUT="datasets/twinfer_2way_endo/union_build" \
ENDO_KB="/gpfs/projects/b1255/yscher/TranscriptomicDistance/datasets/twinfer_2way_endo/kb_nac" ENDO_SAMPLES="TwINFER_endoT0:T0,TwINFER_endoT15:T15" \
ENDO_CRDIR="TwINFER_endoT0:TwINFER_endoT0,TwINFER_endoT15:TwINFER_endoT15" ENDO_PREFIX="endo2" /hpc/software/mamba/24.3.0/bin/python3 helpers/build_endo_dataset.py
rc=$?; ls -la datasets/twinfer_2way_endo/union_build/; echo "BUILD_UNION_DONE rc=$rc $(date)"; exit $rc
