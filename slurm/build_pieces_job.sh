#!/bin/bash
#SBATCH -J shm-pieces
#SBATCH -A ealloc_ati-1-tran        # MTAT.06.055 Transformers course allocation
#SBATCH --partition=main
#SBATCH -t 03:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/%j.out

module purge
module load python/3.14.5
source .venv/bin/activate

python -u scripts/build_pieces.py "$@"
