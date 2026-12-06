#!/bin/bash
#SBATCH --account=b1042
#SBATCH --partition=genomics
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --job-name=cellranger
#SBATCH --array=0-1
#SBATCH --output=/projects/b1042/GoyalLab/Hanxiao/20261021_2wayTwINFER/cellranger_out/logs/cellranger_%A_%a.out
#SBATCH --error=/projects/b1042/GoyalLab/Hanxiao/20261021_2wayTwINFER/cellranger_out/logs/cellranger_%A_%a.err

module purge
module load cellranger

cd /projects/b1042/GoyalLab/Hanxiao/20261021_2wayTwINFER/cellranger_out

samples=(TwINFER_endoT0 TwINFER_endoT15)
s=${samples[$SLURM_ARRAY_TASK_ID]}

cellranger count --id=${s} \
  --fastqs=/projects/b1042/GoyalLab/Hanxiao/20261021_2wayTwINFER/fastq/ \
  --sample=${s} \
  --transcriptome=/home/hsv2210/refdata-gex-GRCh38-2024-A/ \
  --create-bam=true \
  --localcores=16 \
  --localmem=76