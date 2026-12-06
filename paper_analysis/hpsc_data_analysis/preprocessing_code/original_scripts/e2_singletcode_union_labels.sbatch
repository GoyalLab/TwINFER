#!/bin/bash
#SBATCH -A b1042
#SBATCH -p genomics
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 0:20:00
#SBATCH -J e2_singletcode_union_labels
#SBATCH --output=/gpfs/projects/b1255/yscher/slurm_logs/%x_%j.out
# singletCode on the union of both samples of the 2-way endoderm dataset with the across-sample step (helpers/endo2_cross_sample_singletcode.py,
# the collaborator's sequence executed verbatim); writes $OUT/clone_labels_union_reads.csv with the top-barcode label and the label of all
# barcodes of the cell joined. Env from the submission: OUT, ENDO_S3, ENDO_BCCOL, ENDO_OTHER_TABLES, ENDO_KW.
# Sized from job 8327079 (2 min 56, 5.0 GB, 1 core).
set -uo pipefail
cd "/gpfs/projects/b1255/yscher/Transcriptomic Distance"; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
/hpc/software/mamba/24.3.0/bin/python3 helpers/endo2_cross_sample_singletcode.py; rc=$?; echo "UNION_LABELS_DONE rc=$rc $(date)"; exit $rc
