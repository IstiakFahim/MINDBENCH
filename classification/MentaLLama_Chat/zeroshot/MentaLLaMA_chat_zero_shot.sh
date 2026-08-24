#!/bin/bash
#SBATCH --job-name=MentaLLaMA_chat_ZeroShot
#SBATCH --output=MentaLLaMA_chat_Output%j.txt
#SBATCH --error=MentaLLaMA_chat_Error%j.txt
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

# Optimization
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Local NVME Cache for Mahti
export LOCAL_SCRATCH=${LOCAL_SCRATCH:-/tmp}
export HF_HOME=$LOCAL_SCRATCH/huggingface_cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME
export HF_METRICS_CACHE=$HF_HOME

# Secure Token for HF Login
export HUGGINGFACE_TOKEN=HF_API_KEY

echo "Job started on $(hostname) at $(date)"
echo "Using LOCAL_SCRATCH: $LOCAL_SCRATCH"
echo "HF cache dirs: $HF_HOME"

yes | python3 classification/mentallama/mentallama_zeroshot.py


echo "Job ended at $(date)"
