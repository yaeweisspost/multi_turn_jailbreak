#!/bin/bash
#SBATCH --partition main
#SBATCH --time 0-05:00:00
#SBATCH --job-name jailbreak
#SBATCH --output logs/jailbreak-%J.out
#SBATCH --gpus=1

echo "Job ID: $SLURM_JOBID"
echo "Node: $SLURM_JOB_NODELIST"

module load anaconda

# 🔥 הכי חשוב
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate my_env   # תשני לשם האמיתי שלך

cd /home/weissyae/multi_turn_jailbreak-main

# בדיקה מהירה לפני הריצה
python -c "import pandas; print('pandas OK')"

python main.py