#!/bin/bash
# Slurm job script for running the dual-agent pipeline on a HPC cluster (tested on CSC mahti)
# Fill in your project ID in the --account field before running

#SBATCH --job-name=dual_agent_pipeline
#SBATCH --output=dual_agent_pipeline_output_%j.txt
#SBATCH --error=dual_agent_pipeline_error_%j.txt
#SBATCH --account=your_project_id
#SBATCH --partition=interactive       
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4          
#SBATCH --mem=4G                   
#SBATCH --time=7-00:00:00           
module load python-data/3.10-23.11      
module load pytorch/2.6

export LOCAL_SCRATCH=${LOCAL_SCRATCH:-/tmp}
export HF_HOME=$LOCAL_SCRATCH/huggingface_cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME
export HF_METRICS_CACHE=$HF_HOME

echo "Job started on $(hostname) at $(date)"
echo "Using LOCAL_SCRATCH: $LOCAL_SCRATCH"
echo "HF cache dirs: $HF_HOME"

# Install required Python packages in user space
python3 -m pip install --user --upgrade pip
python3 -m pip install --user openai google-generativeai tiktoken

python3 dual_agent_pipeline.py

echo "Job ended at $(date)"
