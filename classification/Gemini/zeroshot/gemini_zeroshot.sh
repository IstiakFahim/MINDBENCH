#!/bin/bash
#SBATCH --job-name=Gemini25Flash_ZeroShot
#SBATCH --output=Gemini25Flash_Output%j.txt
#SBATCH --error=Gemini25Flash_Error%j.txt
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


# Gemini API Key
export GEMINI_API_KEY=GEMINI_API_KEY

echo "Job started on $(hostname) at $(date)"

python3 classification/gemini/gemini_zeroshot.py
echo "Job ended at $(date)"
