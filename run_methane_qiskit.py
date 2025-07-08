import time
import numpy as np
import pandas as pd
from itertools import combinations, chain, product
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.datasets import load_digits, fetch_openml
from qiskit.circuit.library import PauliFeatureMap, ZFeatureMap, ZZFeatureMap
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from cuquantum import *
import cupy as cp
from cupy.cuda import nccl
from cupy.cuda.runtime import getDeviceCount
from mpi4py import MPI
import matplotlib.pyplot as plt
import pdb

from prepare_methane import *
from classical_experiment import classical_experiment
from quantum_experiment import quantum_experiment, quantum_experiment_mpi
from tools import *
import os

# MPI setup
root = 0
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
device_id = rank % getDeviceCount()
cp.cuda.Device(device_id).use()
name = MPI.Get_processor_name()
print("MPI rank %d / %d on %s." % (rank, size, name))

random_state = 0
compare_serial = False

# Set the list of qubits which we analyze
n_range = np.array([2,3,5,10,20])#,30,50,75,100]) #smaller range for tests

# Set experiment parameters
dataset = 'methane'
class_1 = 0 # Classes numbers JUST for file names, it's only 2 classes anyway
class_2 = 1
selected_folds = 5
classical_kernel = 'rbf'
optimization_calls = 100

# Set paths
path_2_setup = 'qiskit/'
path_2_export_confusion_matrices = path_2_setup + 'results/'+dataset+'/confusion_matrices/'
path_2_export_kernel_matrices = path_2_setup + 'results/'+dataset+'/kernel_matrices/'
path_2_export_accuracies = path_2_setup + 'results/'+dataset+'/accuracies/'
path_2_export_parameters = path_2_setup + 'results/'+dataset+'/parameters/'
path_2_figures = path_2_setup + 'figures/'

# Ensure directories exist
os.makedirs(path_2_export_confusion_matrices, exist_ok=True)
os.makedirs(path_2_export_kernel_matrices, exist_ok=True)
os.makedirs(path_2_export_accuracies, exist_ok=True)
os.makedirs(path_2_export_parameters, exist_ok=True)
os.makedirs(path_2_figures, exist_ok=True)

# Prepare the dataset
n_train, n_val, n_test = 68, 34, 68 # These are JUST for file names, we take full splits anyway (real values are close to these)
methane = prepare_methane_with_splits(random_state=random_state)
methane.prepare_dataset()
data = methane.get_dataset()
data = data[:selected_folds]

for f in range(selected_folds):
    print(f"Fold {f}:")
    print(f"X_train shape: {data[f]['X_train'].shape}, Y_train shape: {data[f]['Y_train'].shape}")
    print(f"X_val shape: {data[f]['X_val'].shape}, Y_val shape: {data[f]['Y_val'].shape}")
    print(f"X_test shape: {data[f]['X_test'].shape}, Y_test shape: {data[f]['Y_test'].shape}")
    print(f"Number of features: {data[f]['X_train'].shape[1]}")
    print(f"{data[f]['X_train'], data[f]['Y_train']}")

is_validation = False # If true, test on validation data, to verify the correctness of the implementation
run_quantum = True # If true, run the quantum experiment at all
force_run_classical = True # If true, run the experiment even if the results are already present
force_run_quantum = True # If true, run the experiment even if the results are already present
data_filename = f'{dataset}_classes_{class_1}_{class_2}_dim_{n_train}_{n_val}_{n_test}_folds_{selected_folds}_randomstate_{random_state}'

path_2_import_parameters = 'bandwidth/results/'+dataset+'/parameters/' + get_parameters_filename('quantum', class_1, class_2, random_state, n_train, n_val, n_test)
parameters = np.load(path_2_import_parameters)
print("Parameters loaded from: ", path_2_import_parameters)
print("Parameters: ", parameters)

############ Quantum experiment ############

quantum_accuracy_filename = get_accuracy_filename('quantum', False, class_1, class_2, random_state, n_train, n_val, n_test)
if not os.path.exists(path_2_export_accuracies + quantum_accuracy_filename) or force_run:

    q_exp_mpi = quantum_experiment_mpi(
        comm=comm,
        rank=rank,
        size=size,
        dataset=dataset, 
        random_state=random_state, 
        train=n_train, 
        val=n_val, 
        test=n_test, 
        data=data, 
        class_1=class_1, 
        class_2=class_2, 
        ns=n_range,
        path_2_setup=path_2_setup
    )

    start = time.time()
    print('Using parameters obtained from bandwidth experiment')
    q_exp_mpi.set_parameters(parameters)
    start = time.time()
    if rank == root:
        print(f"Running parallel quantum kernel computation with {size} nodes.")
    q_exp_mpi.compute_partial_kernel_matrices(validation=is_validation, qiskit=True)
    partial_kernel_matrices = q_exp_mpi.get_kernel_matrices()
    partial_kernel_matrices_time = q_exp_mpi.get_kernel_matrices_time()
    all_partial_kernel_matrices = comm.gather(partial_kernel_matrices, root=root)
    all_partial_kernel_matrices_time = comm.gather(partial_kernel_matrices_time, root=root)
    #print("All partial kernel matrices: ", all_partial_kernel_matrices)

    if rank == root:
        print("Time for parallel quantum kernel computation: ", time.time() - start)
        for i in range(len(partial_kernel_matrices[0])):
            print(f"Fold {i}:")
            for n_index, n in enumerate(n_range):
                kernel_matrix_train = partial_kernel_matrices[0][i][n_index]
                kernel_matrix_test = partial_kernel_matrices[1][i][n_index]
                print(f"n: {n}, train shape: {kernel_matrix_train.shape}, test shape: {kernel_matrix_test.shape}")
        print("Merging kernel matrices")
        q_exp_mpi.merge_partial_kernel_matrices(all_partial_kernel_matrices)
        q_exp_mpi.merge_partial_kernel_matrices_time(all_partial_kernel_matrices_time)
        print("Merging completed")
        print("Merged matrices: ", q_exp_mpi.get_kernel_matrices())
        print("Merged parameters: ", q_exp_mpi.get_parameters())
        print("Total preparation time: ", time.time() - start)  

        q_exp_mpi.export_all_kernel_matrices(qiskit=True)
        q_exp_mpi.export_all_kernel_matrices_time(qiskit=True)
        
        # Print self.tnsm_kernel_matrices_train_time and all other times
        times = q_exp_mpi.get_kernel_matrices_time()
        print("Kernel matrix computation times for cutn:")
        print("Train times: ", times[0])
        print("Test times: ", times[1])
        print("Kernel matrix computation times for qiskit:")
        print("Train times: ", times[2])
        print("Test times: ", times[3])


        for fold in range(selected_folds):
            for n_index, n in enumerate(n_range):
                kernel_matrices = q_exp_mpi.get_kernel_matrices()
                kernel_matrix_train = kernel_matrices[0][fold][n_index]
                kernel_matrix_test = kernel_matrices[1][fold][n_index]
                qiskit_kernel_matrix_train = kernel_matrices[2][fold][n_index]
                qiskit_kernel_matrix_test = kernel_matrices[3][fold][n_index]
                diff_train = np.sum(np.abs(kernel_matrix_train - qiskit_kernel_matrix_train))
                diff_test = np.sum(np.abs(kernel_matrix_test - qiskit_kernel_matrix_test))
                print(f"Fold {fold}, n: {n}, train difference: {diff_train}, test difference: {diff_test}")
                # Print actual matrices too
                print(f"Fold {fold}, n: {n}, train matrix: {kernel_matrix_train}, test matrix: {kernel_matrix_test}")
                print(f"Fold {fold}, n: {n}, qiskit train matrix: {qiskit_kernel_matrix_train}, qiskit test matrix: {qiskit_kernel_matrix_test}")

        print("Plotting times")
        # Plot times[0] and times[2] for each fold and n, and separately a subfigure for times[1] and times[3]
        fig, axs = plt.subplots(2, 1, figsize=(10, 10))
        for fold in range(selected_folds):
            axs[0].plot(n_range, times[0][fold], label=f'Fold {fold} Train Cutn')
            axs[0].plot(n_range, times[2][fold], label=f'Fold {fold} Train Qiskit', linestyle='--')
            axs[1].plot(n_range, times[1][fold], label=f'Fold {fold} Test Cutn')
            axs[1].plot(n_range, times[3][fold], label=f'Fold {fold} Test Qiskit', linestyle='--')
        axs[0].set_title('Train Times')
        axs[0].set_xlabel('Number of Qubits')
        axs[0].set_ylabel('Time (s)')
        axs[0].legend()
        axs[1].set_title('Test Times')
        axs[1].set_xlabel('Number of Qubits')
        axs[1].set_ylabel('Time (s)')
        axs[1].legend()
        plt.tight_layout()
        plt.savefig(path_2_figures + 'quantum_kernel_times.png')

                
else:
    print("Results already present, skipping quantum experiment.")