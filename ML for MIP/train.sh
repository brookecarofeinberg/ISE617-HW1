#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=../slurm/%A-%a.out

module purge

# For bash shells:
eval "$(conda shell.bash hook)"
conda activate ENTER_YOUR_ENV_NAME
module load gurobi

# Run this first, after it, comment out first line and run second line
python train.py --taskName INDSET_BA5_6000_bce --instance_dir data/instances/INDSET_BA5_6000/train/ --result_dir data/datasets/INDSET_BA5_6000/ --loss bceloss

# python train.py --taskName INDSET_BA5_6000_cl --instance_dir data/instances/INDSET_BA5_6000/train/ --result_dir data/datasets/INDSET_BA5_6000/ --loss infoNCEloss