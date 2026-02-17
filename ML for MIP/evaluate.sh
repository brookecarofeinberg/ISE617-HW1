#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=main
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --output=../slurm/%A-%a.out

module purge

# For bash shells:
eval "$(conda shell.bash hook)"
conda activate ENTER_YOUR_ENV_NAME
module load gurobi
module load gcc

python evaluate.py --instance data/instances/INDSET_BA5_6000/valid/IS_barabasi_albert_${SLURM_ARRAY_TASK_ID}.lp --expname INDSET_BA5_6000 --bce_model models/INDSET_BA5_6000_bce/model_best.pth --cl_model models/INDSET_BA5_6000_cl/model_best.pth
