#!/bin/bash
#SBATCH --job-name=GPT4oMini_ZeroShot
#SBATCH --output=GPT4oMini_Output%j.txt
#SBATCH --error=GPT4oMini_Error%j.txt
#SBATCH --partition=gpusmall
#SBATCH --account=your_project_id
#SBATCH --gres=gpu:a100:2,nvme:200
#SBATCH --cpus-per-task=10
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem-per-cpu=20000
#SBATCH --time=12:00:00

# Load environment
module load pytorch/2.6


# OpenAI API Key
export OPENAI_API_KEY= GPT_API_KEY

echo "Job started on $(hostname) at $(date)"

python3 classification/gpt4omini/gpt4omini_oneshot.py
echo "Job ended at $(date)"
