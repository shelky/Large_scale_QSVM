#!/bin/bash

# general configuration of the job
#SBATCH --job-name=quantum-kernels
#SBATCH --account=sdlrs
#SBATCH --output=output/jobs/job_%j.out
#SBATCH --error=output/jobs/job_%j.err
#SBATCH --time=16:00:00

# configure node and process count on DEEP
#SBATCH --partition=dp-dam
#SBATCH --nodes=12
#SBATCH --ntasks-per-node=1
#if needed #SBATCH --cpus-per-task=96
#SBATCH --exclusive
#SBATCH --gres=gpu:1

# Load the necessary modules
ml --force purge
ml Stages/2024
ml GCC/12.3.0
ml OpenMPI/4.1.5
ml CUDA/12
#ml cuQuantum/23.10.0.6
#ml cuQuantum-Python/23.10.0 
ml mpi4py/3.1.4
ml scikit-learn/1.3.1

# Add local Python installation to PATH (if needed)
#export PATH="/p/home/jusers/delilbasic1/deep/.local/share/uv/python/cpython-3.10.16-linux-x86_64-gnu/bin/python3.10:$PATH"

# Set environment variables for MPI (use modules instead of custom path)
#export MPI_HOME=/usr/lib/x86_64-linux-gnu/openmpi
#export PATH=$MPI_HOME/bin:$PATH
#export LD_LIBRARY_PATH=$MPI_HOME/lib:$LD_LIBRARY_PATH

# Activate the virtual environment
python -m venv .deep_cutn
source .deep_cutn/bin/activate

# Install required libraries (uncomment the first time)
#pip install -r deep_requirements.txt
#pip install --ignore-installed --no-cache-dir xgboost imbalanced-learn
pip install ipykernel
python -m ipykernel install --user \
    --name=deep_cutn \
    --display-name="Python (deep_cutn - CUDA)"

# Run your Python script
#srun --partition=dp-dam python run_indian_qiskit.py
#srun --partition=dp-dam python run_indian_bandwidth.py
#srun --partition=dp-dam python run_indian_no_bandwidth.py
#srun --partition=dp-dam python run_indian_bandwidth_full_features.py
#srun --partition=dp-dam python run_indian_no_bandwidth_full_features.py
#srun --partition=dp-dam python run_methane_qiskit.py
#srun --partition=dp-dam python run_methane_bandwidth.py
#srun --partition=dp-dam python run_methane_no_bandwidth.py
#srun --partition=dp-esb python run_methane_bandwidth_full_features.py
#srun --partition=dp-dam python run_methane_no_bandwidth_full_features.py
#python run_indian_wholemap.py