\# MINDBENCH: A Validated Benchmark Dataset for Evaluating LLM Performance in Mental Health Disorder Classification and Counseling Dialogue



\## Overview

MINDBENCH is a large-scale, DSM-5-grounded benchmark dataset of synthetic multi-turn counseling dialogues generated from Reddit mental health narratives. It supports research in psychiatric disorder classification and counseling dialogue evaluation.



\## Dataset

\- 36,754 Reddit posts from 38 mental health subreddits

\- 23,218 synthetic counseling sessions generated via dual-agent pipeline

\- 15,948 sessions retained after quality filtering and hallucination detection

\- 3-level DSM-5 hierarchical taxonomy: Category → Subcategory → Specific Disorder



\## Repository Structure

\\```

MINDBENCH/

├── data\_generation/

│   ├── dual\_agent\_pipeline.py   # DeepSeek (patient) + Gemini (counselor)

│   └── dual\_agent\_pipeline.sh   # Slurm job script (CSC Puhti)

├── quality\_evaluation/

│   └── quality\_eval.py          # 8-dimension scoring + hallucination filtering

├── classification/

│   ├── cpsycounx\_inference.py

│   ├── gemma\_inference.py

│   ├── gpt4omini\_inference.py

│   ├── llama\_mh\_inference.py

│   ├── llama\_base\_inference.py

│   ├── mistral\_inference.py

│   ├── gemini\_inference.py

│   └── \*.sh                     # Slurm scripts for each model

├── data/

│   └── sample\_input.csv

└── output/

\\```



\## Setup



\### 1. Clone the repository

```bash

git clone https://github.com/YOUR\_USERNAME/MINDBENCH.git

cd MINDBENCH

```



\### 2. Install dependencies

```bash

pip install -r requirements.txt

```



\### 3. Set environment variables

Copy `.env.example` to `.env` and fill in your API keys:

```bash

cp .env.example .env

```



\### 4. Run the dual-agent pipeline

```bash

python data\_generation/dual\_agent\_pipeline.py

```

Or on HPC (CSC Puhti):

```bash

sbatch data\_generation/dual\_agent\_pipeline.sh

```



\## Models Evaluated

\- CPsyCounX

\- Gemini 2.5 Flash

\- Gemma-2-9B-it

\- GPT-4o Mini

\- Llama-3.1-8B Mental Health

\- Llama-3.1-8B-Instruct

\- Mistral-7B-Instruct-v0.3



\## Citation

Coming soon.



\## License

This repository is intended for research purposes only. The dataset must not be used as a substitute for professional mental health care.

