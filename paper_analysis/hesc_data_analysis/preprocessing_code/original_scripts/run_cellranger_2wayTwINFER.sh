#!/bin/bash
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --job-name=cellranger
#SBATCH --array=0-1

: "${TWINFER_PROJECT_ROOT:?export TWINFER_PROJECT_ROOT (or source env.sh) first}"
: "${HPSC_FASTQ_DIR:?export HPSC_FASTQ_DIR: the folder with the FASTQ files of the run (not stored in the project)}"
: "${CELLRANGER_REFERENCE:?export CELLRANGER_REFERENCE: path of refdata-gex-GRCh38-2024-A}"
# --- log file in the project folder (made here, so a missing folder cannot make the job fail)
if [ -n "${SLURM_JOB_ID:-}" ]; then
    LOG_DIR="$TWINFER_PROJECT_ROOT/final_figure_data/hesc_data_analysis/logs"; mkdir -p "$LOG_DIR"
    exec > "$LOG_DIR/cellranger_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}.out" 2>&1
fi

module purge
module load cellranger

mkdir -p "$TWINFER_PROJECT_ROOT/final_figure_data/hesc_data_analysis/raw_data/Transcriptomic_Distance"/datasets/twinfer_2way_endo/cellranger_out
cd "$TWINFER_PROJECT_ROOT/final_figure_data/hesc_data_analysis/raw_data/Transcriptomic_Distance"/datasets/twinfer_2way_endo/cellranger_out

samples=(TwINFER_endoT0 TwINFER_endoT15)
s=${samples[$SLURM_ARRAY_TASK_ID]}

cellranger count --id=${s} \
  --fastqs="$HPSC_FASTQ_DIR" \
  --sample=${s} \
  --transcriptome="$CELLRANGER_REFERENCE" \
  --create-bam=true \
  --localcores=16 \
  --localmem=76