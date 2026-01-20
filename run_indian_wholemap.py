import time
import numpy as np
import pandas as pd
from itertools import combinations, chain, product
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.datasets import load_digits, fetch_openml
import matplotlib.pyplot as plt
import pdb
import os

# Check if we should use MPI (only when running with srun/mpirun or environment variable set)
#USE_MPI = os.environ.get('USE_MPI', 'false').lower() == 'true'
#USE_GPU = os.environ.get('USE_GPU', 'false').lower() == 'true'

USE_MPI = True
USE_GPU = True

# Try to import MPI and CUDA libraries - optional for local testing
if USE_MPI:
    try:
        from mpi4py import MPI
    except ImportError as e:
        print(f"Warning: Could not import mpi4py: {e}")
        USE_MPI = False

if USE_GPU:
    try:
        from cuquantum import *
        import cupy as cp
        from cupy.cuda import nccl
        from cupy.cuda.runtime import getDeviceCount
    except ImportError as e:
        print(f"Warning: Could not import GPU libraries: {e}")
        USE_GPU = False

from prepare_indian import *
from classical_experiment_multiclass import classical_experiment_multiclass
from quantum_experiment_multiclass import quantum_experiment_multiclass_mpi
from tools_multiclass import *

# MPI setup
root = 0
if USE_MPI:
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    if USE_GPU:
        device_id = rank % getDeviceCount()
        cp.cuda.Device(device_id).use()
    name = MPI.Get_processor_name()
    print("MPI rank %d / %d on %s." % (rank, size, name))
else:
    rank, size = 0, 1
    print("Running in single-process mode without MPI")

random_state = 0
compare_serial = False

# Set the list of qubits which we analyze
n_range = np.array([50])#,3,5,10,20,30,50,75,100]) 

# Set experiment parameters
dataset = 'indian'
class_1 = 3 # Corn mintill
class_2 = 10 # Soybean-notill
class_3 = 8 # Hay-windrowed
class_4 = 5 # Grass-pasture
classes = [class_1, class_2, class_3, class_4]
selected_folds = 1
classical_kernel = 'rbf'

# Set paths
path_2_setup = 'wholemap/'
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
n_train, n_val, n_test = 100, 100, 200 # Has to be same as previous experiments, anyway it's whole map for testing
pines = prepare_indian_pines_with_splits(random_state=random_state)
pines.prepare_dataset_wholemap(classes=classes, n_train=n_train, n_val=n_val, n_test=n_test)
data = pines.get_dataset()
print("Data prepared. Example fold:", data[0])
data = [data[1]] # Best split for SVM_Q
n_test = data[0]['X_test'].shape[0] # Override n_test to actual number of test samples in whole map

is_validation = False # If true, test on validation data, to verify the correctness of the implementation
run_quantum = False # If true, run the quantum experiment at all
force_run_classical = True # If true, run the experiment even if the results are already present
force_run_quantum = False # If true, run the experiment even if the results are already present

# Only used for figures
data_filename = f'{dataset}_classes_{classes}_dim_{n_train}_{n_val}_{n_test}_folds_{selected_folds}_randomstate_{random_state}'

############ Classical experiment ############

if rank == root:
    if force_run_classical:

        # Run experiment
        exp_c = classical_experiment_multiclass(dataset=dataset,
        random_state=random_state,
        train=n_train,
        val=n_val,
        test=n_test,
        data=data, 
        classes=classes,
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

quantum_accuracy_filename = get_accuracy_filename('quantum', False, classes, random_state, n_train, n_val, n_test)
if not os.path.exists(path_2_export_accuracies + quantum_accuracy_filename) or force_run_quantum:

    q_exp_mpi = quantum_experiment_multiclass_mpi(
        comm=comm,
        rank=rank,
        size=size,
        dataset=dataset, 
        random_state=random_state, 
        train=n_train, 
        val=n_val, 
        test=n_test, 
        data=data, 
        classes=classes,
        ns=n_range,
        path_2_setup=path_2_setup
    )

    start = time.time()
    print('Optimizing parameters')
    q_exp_mpi.optimize_parameters(calls=50)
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
            q_exp = quantum_experiment_multiclass_mpi(
                comm=comm,
                rank=rank,
                size=1,
                dataset=dataset, 
                random_state=random_state, 
                train=n_train, 
                val=n_val, 
                test=n_test, 
                data=data, 
                classes=classes, 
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
    print("Results already present, skipping quantum experiment.")