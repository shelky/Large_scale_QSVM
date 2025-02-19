import numpy as np
import cupy as cp
import pandas as pd
import time
import matplotlib.pyplot as plt
from itertools import combinations, product
from multiprocessing import Pool
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.datasets import load_digits, fetch_openml
from sklearn.model_selection import GridSearchCV
from qiskit.circuit.library import PauliFeatureMap, ZFeatureMap, ZZFeatureMap
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from cuquantum import *
from mpi4py import MPI
import copy

from prepare_indian import prepare_indian_pines
from classical_experiment import classical_experiment
from quantum_experiment import quantum_experiment
from tools import *

# Check CUDA environment
try:
    print('Checking CUDA environment...')
    num_gpus = cp.cuda.runtime.getDeviceCount()
    print('Available GPUs:', num_gpus)
except cp.cuda.runtime.CUDARuntimeError as e:
    print('CUDA error:', e)
    raise

# Initialize MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
print(f'Rank: {rank}, Size: {size}')

# Ensure the device ID is valid
device_id = rank % num_gpus 
print(f'Rank {rank} using device ID: {device_id}')
if device_id < num_gpus:
    cp.cuda.Device(device_id).use()
else:
    raise ValueError(f'Invalid device ID: {device_id}. Available GPUs: {num_gpus}')

# Set the list of qubits which we analyze
#n_range = np.arange(2,200+1,1)
n_range = np.array([2,3,5,10,20,30,50,75,100]) #smaller range for tests
bandwidth_a = [1]
bandwidth_alpha = [0]
class_1 = 3
class_2 = 10
folds=5
selected_folds = 1

# Set paths
path_2_export_confusion_matrices = 'results/indian/confusion_matrices/'
path_2_export_kernel_matrices = 'results/indian/kernel_matrices/'
path_2_export_accuracies = 'results/indian/accuracies/'

# Prepare the dataset
fraction = 0.03
pines = prepare_indian_pines()
pines.prepare_dataset(class_1=class_1, class_2=class_2, n_splits=folds, fraction=fraction)
data = pines.get_dataset()
# Print length of X_train, X_test, Y_train, Y_test
for i in range(folds):
    print(len(data[i]['X_train']), len(data[i]['X_test']), len(data[i]['Y_train']), len(data[i]['Y_test']))

data = data[:selected_folds]

#-------------------------------------------
# Run the classical experiment
exp_cl = classical_experiment(data=data, class_1=class_1, class_2=class_2, ns=n_range)
exp_cl.perform_classification()

# Plot the results, to be done in Jupyter later on
for i in range(selected_folds):
    plt.scatter(exp_cl.folds_accs_train[:,0], exp_cl.folds_accs_train[:,i+1], marker='.')
plt.title('RBF - train acc')
plt.xlabel('n')
plt.savefig(f'output/figures/rbf_train_acc_fraction_{fraction}.png')
plt.ylabel('Train Acc')
plt.close()
for i in range(selected_folds):
    plt.scatter(exp_cl.folds_accs_test[:,0], exp_cl.folds_accs_test[:,i+1], marker='.')
plt.title('RBF - test acc')
plt.xlabel('n')
plt.ylabel('Test Acc')
plt.savefig(f'output/figures/rbf_test_acc_fraction_{fraction}.png')
plt.close()

#-------------------------------------------
# Run the quantum experiment
if(True):
    for a, alpha in product(bandwidth_a, bandwidth_alpha):
        print('Running quantum experiment for a =', a, 'and alpha =', alpha)
        exp_q = quantum_experiment(data=data, class_1=class_1, class_2=class_2, ns=n_range)
        exp_q.perform_classification(a, alpha)

        # Plot the results
        for i in range(selected_folds):
            plt.scatter(exp_q.folds_accs_train[:,0], exp_q.folds_accs_train[:,i+1], marker='.')

        # Give a title for the scatter plot
        plt.title(f'Quantum - train acc, fraction_{fraction}_a_{a}_alpha_{alpha}')
        plt.xlabel('n')
        plt.ylabel('Train Acc')
        plt.savefig(f'output/figures/quantum_train_acc_fraction_{fraction}_a_{a}_alpha_{alpha}.png')
        plt.close()
        for i in range(selected_folds):
            plt.scatter(exp_q.folds_accs_test[:,0], exp_q.folds_accs_test[:,i+1], marker='.')
        plt.title(f'Quantum - test acc, fraction_{fraction}_a_{a}_alpha_{alpha}')
        plt.xlabel('n')
        plt.ylabel('Test Acc')
        plt.savefig(f'output/figures/quantum_test_acc_fraction_{fraction}_a_{a}_alpha_{alpha}.png')
        plt.close()