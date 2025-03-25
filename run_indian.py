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
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args
import pdb

from prepare_indian import *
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

random_state = 0

# Set the list of qubits which we analyze
n_range = np.array([2,3,5,10,20,30,50,75,100]) #smaller range for tests

# Set experiment parameters
dataset = 'indian'
class_1 = 3
class_2 = 10
selected_folds = 3
classical_kernel = 'rbf'

# Set paths
path_2_figures = 'figures/'

# Prepare the dataset
n_train, n_val, n_test = 50, 50, 100
pines = prepare_indian_pines_with_splits()
pines.prepare_dataset(class_1=class_1, class_2=class_2, n_train=n_train, n_val=n_val, n_test=n_test, random_state=random_state)
data = pines.get_dataset()

print('Data prepared: n_train=', n_train, ', n_val=', n_val, ', n_test=', n_test)

data = data[:selected_folds]

data_filename = f'indian_classes_{class_1}_{class_2}_dim_{n_train}_{n_val}_{n_test}_folds_{selected_folds}_randomstate_{random_state}'

############ Classical experiment ############

# Run experiment

exp_c = classical_experiment(dataset=dataset, random_state=random_state, train=n_train, val=n_val, test=n_test, data=data, class_1=class_1, class_2=class_2, ns=n_range, kernel=classical_kernel)
exp_c.run()

# Plot the results

classical_experiment_filename = f'classical_{classical_kernel}'

for i in range(selected_folds):
    plt.scatter(exp_c.folds_accs_train[:,0], exp_c.folds_accs_train[:,i+1], marker='.', s=80, label=f'fold_{i}')
plt.title(f'{data_filename}_{classical_experiment_filename}_train_acc', fontsize=9)
plt.xlabel('n')
plt.ylabel('Train Acc')
plt.legend()
plt.savefig(f'{path_2_figures}{data_filename}_{classical_experiment_filename}_train_acc.png')
plt.close()
for i in range(selected_folds):
    plt.scatter(exp_c.folds_accs_test[:,0], exp_c.folds_accs_test[:,i+1], marker='.', s=80, label=f'fold_{i}')
plt.title(f'{data_filename}_{classical_experiment_filename}_test_acc', fontsize=9)
plt.xlabel('n')
plt.ylabel('Test Acc')
plt.legend()
plt.savefig(f'{path_2_figures}{data_filename}_{classical_experiment_filename}_test_acc.png')
plt.close()

pdb.set_trace()

############ Quantum experiment ############

# Run experiment

quantum_experiment_filename = f'quantum'

exp_q = quantum_experiment(dataset=dataset, random_state=random_state, train=n_train, val=n_val, test=n_test, data=data, class_1=class_1, class_2=class_2, ns=n_range)
exp_q.run()

# Plot the results for the best parameters

for i in range(selected_folds):
    plt.scatter(exp_q.folds_accs_train[:,0], exp_q.folds_accs_train[:,i+1], marker='.', s=80, label=f'fold_{i}')
plt.title(f'{data_filename}_{quantum_experiment_filename}_train_acc', fontsize=9)
plt.xlabel('n')
plt.ylabel('Train Acc')
plt.legend()
plt.savefig(f'{path_2_figures}{data_filename}_{quantum_experiment_filename}_train_acc.png')
plt.close()
for i in range(selected_folds):
    plt.scatter(exp_q.folds_accs_test[:,0], exp_q.folds_accs_test[:,i+1], marker='.', s=80, label=f'fold_{i}')
plt.title(f'{data_filename}_{quantum_experiment_filename}_test_acc', fontsize=9)
plt.xlabel('n')
plt.ylabel('Test Acc')
plt.legend()
plt.savefig(f'{path_2_figures}{data_filename}_{quantum_experiment_filename}_test_acc.png')
plt.close()