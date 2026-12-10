#!/bin/bash
#SBATCH -J shm-eval
#SBATCH -A ealloc_ati-1-tran        # MTAT.06.055 Transformers course allocation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH -t 01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%j.out

module purge
module load python/3.14.5
source .venv/bin/activate

python -u -m shm.eval "$@"
