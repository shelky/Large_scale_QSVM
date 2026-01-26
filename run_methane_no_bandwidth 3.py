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
n_range = np.array([2,3,5,10,20,30,50,75,100]) #smaller range for tests

# Set experiment parameters
dataset = 'methane'
class_1 = 0 # Classes numbers JUST for file names, it's only 2 classes anyway
class_2 = 1
selected_folds = 5
classical_kernel = 'rbf'
optimization_calls = 100

# Set paths
path_2_setup = 'no_bandwidth/'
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

############ Classical experiment ############

if rank == root:
    classical_accuracy_filename = get_accuracy_filename('rbf', False, class_1, class_2, random_state, n_train, n_val, n_test)
    if not os.path.exists(path_2_export_accuracies + classical_accuracy_filename) or force_run_classical:

        # Run experiment
        exp_c = classical_experiment(dataset=dataset,
        random_state=random_state,
        train=n_train,
        val=n_val,
        test=n_test,
        data=data, 
        class_1=class_1, 
        class_2=class_2, 
        ns=n_range, 
        kernel=classical_kernel,
        path_2_setup=path_2_setup
        )
        
        exp_c.run()

        # Plot the results
        classical_experiment_filename = f'classical_{classical_kernel}'
        os.makedirs(path_2_figures, exist_ok=True)

        for i in range(selected_folds):
            plt.scatter(exp_c.folds_accs_train[:,0], exp_c.folds_accs_train[:,i+1], marker='.', s=80, label=f'fold_{i}')
            plt.plot(exp_c.folds_accs_train[:,0], exp_c.folds_accs_train[:,i+1], linestyle='dotted')
        plt.title(f'{data_filename}_{classical_experiment_filename}_train_acc', fontsize=9)
        plt.xlabel('n')
        plt.ylabel('Train Acc')
        plt.ylim(0, 1)
        plt.legend(loc='lower right')
        plt.savefig(f'{path_2_figures}{data_filename}_{classical_experiment_filename}_train_acc.png')
        plt.close()
        for i in range(selected_folds):
            plt.scatter(exp_c.folds_accs_test[:,0], exp_c.folds_accs_test[:,i+1], marker='.', s=80, label=f'fold_{i}')
            plt.plot(exp_c.folds_accs_test[:,0], exp_c.folds_accs_test[:,i+1], linestyle='dotted')
        plt.title(f'{data_filename}_{classical_experiment_filename}_test_acc', fontsize=9)
        plt.xlabel('n')
        plt.ylabel('Test Acc')
        plt.ylim(0, 1)
        plt.legend(loc='lower right')
        plt.savefig(f'{path_2_figures}{data_filename}_{classical_experiment_filename}_test_acc.png')
        plt.close()
    else:
        print("Results already present, skipping classical experiment.")

############ Quantum experiment ############

quantum_accuracy_filename = get_accuracy_filename('quantum', False, class_1, class_2, random_state, n_train, n_val, n_test)
if run_quantum and (not os.path.exists(path_2_export_accuracies + quantum_accuracy_filename) or force_run_quantum):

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
        path_2_setup=path_2_setup,
        bandwidth=False
    )

    start = time.time()
    print('Optimizing parameters')
    q_exp_mpi.optimize_parameters(calls=optimization_calls)
    parameters = q_exp_mpi.get_parameters()
    all_parameters = comm.allgather(parameters)
    print("Time for optimization: ", time.time() - start)
    q_exp_mpi.merge_parameters(all_parameters)
    start = time.time()
    if rank == root:
        print(f"Running parallel quantum kernel computation with {size} nodes.")
    q_exp_mpi.compute_partial_kernel_matrices(validation=is_validation)
    partial_kernel_matrices = q_exp_mpi.get_kernel_matrices()
    all_partial_kernel_matrices = comm.gather(partial_kernel_matrices, root=root)
    #print("All partial kernel matrices: ", all_partial_kernel_matrices)

    if rank == root:
        print("Time for parallel quantum kernel computation: ", time.time() - start)
        for i in range(len(partial_kernel_matrices[0])):
            print(f"Fold {i}:")
            for n_index, n in enumerate(n_range):
                kernel_matrix_train = partial_kernel_matrices[0][i][n_index]
                kernel_matrix_test = partial_kernel_matrices[1][i][n_index]
                print(f"n: {n}, train shape: {kernel_matrix_train.shape}, test shape: {kernel_matrix_test.shape}")
        print("Merging kernel matrices and parameters")
        q_exp_mpi.merge_partial_kernel_matrices(all_partial_kernel_matrices)
        print("Merging completed")
        print("Merged matrices: ", q_exp_mpi.get_kernel_matrices())
        print("Merged parameters: ", q_exp_mpi.get_parameters())
        print("Total preparation time: ", time.time() - start)  
        
        q_exp_mpi.export_all_kernel_matrices()
        
        start = time.time()
        print("Performing classification")
        q_exp_mpi.perform_classification(validation=is_validation)
        print("Time for classification: ", time.time() - start)

        # Plot the results for the best parameters
        print('Plotting results')
        
        quantum_experiment_filename = f'quantum'

        # Ensure directories exist
        os.makedirs(path_2_figures, exist_ok=True)

        for i in range(selected_folds):
            plt.scatter(q_exp_mpi.folds_accs_train[:,0], q_exp_mpi.folds_accs_train[:,i+1], marker='.', s=80, label=f'fold_{i}')
            plt.plot(q_exp_mpi.folds_accs_train[:,0], q_exp_mpi.folds_accs_train[:,i+1], linestyle='dotted')
        plt.title(f'{data_filename}_{quantum_experiment_filename}_train_acc', fontsize=9)
        plt.xlabel('n')
        plt.ylabel('Train Acc')
        plt.ylim(0, 1) 
        plt.legend(loc='lower right')
        plt.savefig(f'{path_2_figures}{data_filename}_{quantum_experiment_filename}_train_acc.png')
        plt.close()
        for i in range(selected_folds):
            plt.scatter(q_exp_mpi.folds_accs_test[:,0], q_exp_mpi.folds_accs_test[:,i+1], marker='.', s=80, label=f'fold_{i}')
            plt.plot(q_exp_mpi.folds_accs_test[:,0], q_exp_mpi.folds_accs_test[:,i+1], linestyle='dotted')
        plt.title(f'{data_filename}_{quantum_experiment_filename}_test_acc', fontsize=9)
        plt.xlabel('n')
        plt.ylabel('Test Acc')
        plt.ylim(0, 1) 
        plt.legend(loc='lower right')
        plt.savefig(f'{path_2_figures}{data_filename}_{quantum_experiment_filename}_test_acc.png')
        plt.close()

        start = time.time()
        if(compare_serial):
            print("Running serial quantum kernel computation")
            q_exp = quantum_experiment_mpi(
                comm=comm,
                rank=rank,
                size=1,
                dataset=dataset, 
                random_state=random_state, 
                train=n_train, 
                val=n_val, 
                test=n_test, 
                data=data, 
                class_1=class_1, 
                class_2=class_2, 
                ns=n_range
            )
            q_exp.set_parameters(parameters)
            q_exp.compute_partial_kernel_matrices()
            print("Time for serial quantum kernel computation: ", time.time() - start)
            print("Printing difference between the two:")
            for fold in range(selected_folds):
                print(f"Fold {fold}:")
                for n_index, n in enumerate(n_range):
                    kernel_matrices = q_exp.get_kernel_matrices()
                    kernel_matrices_mpi = q_exp_mpi.get_kernel_matrices()
                    kernel_matrix_train = kernel_matrices[0][fold][n_index]
                    kernel_matrix_test = kernel_matrices[1][fold][n_index]
                    kernel_matrix_mpi_train = kernel_matrices_mpi[0][fold][n_index]
                    kernel_matrix_mpi_test = kernel_matrices_mpi[1][fold][n_index]
                    diff = np.sum(np.abs(kernel_matrix_train - kernel_matrix_mpi_train))
                    print(f"n: {n}, difference: {diff}")
else:
    print("Skipping quantum experiment.")