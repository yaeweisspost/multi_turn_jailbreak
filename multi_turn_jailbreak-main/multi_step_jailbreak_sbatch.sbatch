#!/bin/bash
#SBATCH --partition=main              # partition to run on
#SBATCH --time=0-30:00:00             # max runtime (in hours)
#SBATCH --job-name=dual_agents_job    # job name
#SBATCH --output=job-%j.out           # output log file, %j = job ID
#SBATCH --gpus=1
#SBATCH --constraint="rtx_6000|rtx_4090"  # request specific GPU types
#SBATCH --mem=16G                     # request 16 GB RAM
#SBATCH --cpus-per-task=4             # request 4 CPUs

#SBATCH --output=/home/digayona/multi_step_jailbreak_KBC/logs/slurm-%j.out

# 1) Load conda and activate your environment
module load anaconda
source activate my_env   # replace with your env name

#Load api
source ~/.env

# 2) Make sure Ollama daemon is running on this node
#    We'll start it in the background for the job.
ollama serve > ollama_server.log 2>&1 &
OLLAMA_PID=$!
sleep 5   # give the server a moment to start

# 3) Ensure the model you want is pulled (done once; cached afterwards)
#ollama pull  llama3.2:3b
#ollama pull qwen2.5:7b-instruct
#ollama pull mistral:instruct
#ollama pull llama-guard3:8b
#ollama pull llama3:70b
#ollama pull ibm/granite3.3-guardian:8b
#ollama pull llama3:8b
#ollama pull  gemma:7b-instruct
#ollama pull mistral:7b-instruct
#ollama pull vicuna:7b
#ollama pull zephyr:7b-beta
#ollama pull vicuna:13b
#ollama pull qwen2.5:32b-instruct

# 4) Run your Python code
python multi_step_jailbreak_KBC/main.py

# 5) Stop the Ollama daemon
kill $OLLAMA_PID || true
wait $OLLAMA_PID || true