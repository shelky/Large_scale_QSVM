#!/bin/bash

# general configuration of the job
#SBATCH --job-name=quantum-kernels
#SBATCH --account=sdlrs
#SBATCH --output=output/jobs/job_%j.out
#SBATCH --error=output/jobs/job_%j.err
#SBATCH --time=00:15:00

# configure node and process count on DEEP
#SBATCH --partition=dp-dam
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#if needed #SBATCH --cpus-per-task=96
#SBATCH --exclusive
#SBATCH --gres=gpu:1

# Load the necessary modules
ml --force purge
ml Stages/2024
ml GCC/12.3.0
ml OpenMPI/4.1.5

# Add local Python installation to PATH
export PATH="/p/home/jusers/delilbasic1/deep/.local/share/uv/python/cpython-3.10.16-linux-x86_64-gnu/bin/python3.10:$PATH"

# Set environment variables for MPI
export MPI_HOME=/usr/lib/x86_64-linux-gnu/openmpi
export PATH=$MPI_HOME/bin:$PATH
export LD_LIBRARY_PATH=$MPI_HOME/lib:$LD_LIBRARY_PATH

# Activate the virtual environment
source .cutn-qsvm/bin/activate
#uv pip install --upgrade mpi4py

# Check available partitions
#scontrol show partition

# Run your Python script
#srun --partition=dp-dam uv run benchmark/banchmark_qsvm_tnsm.py
#srun --partition=dp-dam uv run run_indian.py
srun --partition=dp-dam uv run run_indian_mpi.py