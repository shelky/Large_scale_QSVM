import os
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
import numpy as np
import pdb
from tools import *
from mpi4py import MPI

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.circuit import ParameterVector
from cuquantum import *
from itertools import combinations,product
from multiprocessing import Pool
import cupy as cp
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args
import time


#------------------------------------------
class quantum_experiment:
    def __init__(self, dataset, random_state, train, val, test, data, class_1, class_2, ns, kernel='precomputed', method='quantum'):
        self.path_2_export_confusion_matrices = f'results/{dataset}/confusion_matrices/'
        self.path_2_export_kernel_matrices = f'results/{dataset}/kernel_matrices/'
        self.path_2_export_accuracies = f'results/{dataset}/accuracies/'

        self.class_1 = class_1
        self.class_2 = class_2
        self.n_range = ns

        self.dataset = dataset
        self.random_state = random_state
        self.train = train
        self.val = val
        self.test = test

        self.data = data
        self.n_folds = len(data)
        self.n_max = data[0]['X_train'].shape[1]
        self.m = data[0]['X_train'].shape[0]

        self.kernel = kernel
        self.method = method
        self.clf = self.initialize_classifier(kernel=kernel)

        self.C = np.zeros((self.n_folds, self.n_range.shape[0]))
        self.bandwidth_a = np.zeros((self.n_folds, self.n_range.shape[0]))
        self.bandwidth_alpha = np.zeros((self.n_folds, self.n_range.shape[0]))

    def create_directories(self):
        os.makedirs(self.path_2_export_confusion_matrices, exist_ok=True)
        os.makedirs(self.path_2_export_kernel_matrices, exist_ok=True)
        os.makedirs(self.path_2_export_accuracies, exist_ok=True)

    def initialize_classifier(self, kernel='precomputed', C=1):
        clf = SVC(kernel=kernel, C=C)
        return(clf)
        
    def make_bsp(self,n_dim):
        param = ParameterVector("p",n_dim)
        bsp_qc = QuantumCircuit(n_dim)
        bsp_qc.h(list(range(n_dim)))
        i = 0
        for q in range(n_dim):
            bsp_qc.rz(param.params[q],[q])
            bsp_qc.ry(param.params[q],[q])
        for q in range(n_dim-1):
            bsp_qc.cx(0+i, 1+i)
            i+=1
        for q in range(n_dim):
            bsp_qc.rz(param.params[q],[q])
        return bsp_qc
        
    def build_qsvm_qc(self,bsp_qc,n_dim,y_t,x_t):
        qc_1 = bsp_qc.assign_parameters(y_t).to_gate()
        qc_2 = bsp_qc.assign_parameters(x_t).inverse().to_gate()
        kernel_qc = QuantumCircuit(n_dim)
        kernel_qc.append(qc_1,list(range(n_dim)))
        kernel_qc.append(qc_2,list(range(n_dim)))
        return kernel_qc
    
    def renew_operand(self,n_dim,oper_tmp,y_t,x_t):
        oper = oper_tmp.copy()
        n_zg, n_zy_g = [], []
        for d1 in y_t:
            z_g  = np.array([[np.exp(-1j*0.5*d1),0],[0,np.exp(1j*0.5*d1)]])
            n_zg.append(z_g)
            y_g  = np.array([[np.cos(d1/2),-np.sin(d1/2)],[np.sin(d1/2),np.cos(d1/2)]])
            n_zy_g.append(z_g)
            n_zy_g.append(y_g)
        oper[n_dim*2:n_dim*4] = cp.array(n_zy_g)
        oper[n_dim*5-1:n_dim*6-1] = cp.array(n_zg)
        n_zgd, n_zy_gd = [], []
        for d2 in x_t[::-1]:       
            z_gd  = np.array([[np.exp(1j*0.5*d2),0],[0,np.exp(-1j*0.5*d2)]])
            n_zgd.append(z_gd)  
            y_gd  = np.array([[np.cos(d2/2),np.sin(d2/2)],[-np.sin(d2/2),np.cos(d2/2)]])
            n_zy_gd.append(y_gd)
            n_zy_gd.append(z_gd)
        oper[n_dim*6-1:n_dim*7-1] = cp.array(n_zgd)
        oper[n_dim*8-2:n_dim*10-2] = cp.array(n_zy_gd)
        return oper
    
    def data_to_operand(self, n_dim,operand_tmp,data1,data2,indices_list):
        operand_list = []
        for i1, i2 in indices_list:
            n_op = self.renew_operand(n_dim,operand_tmp,data1[i1-1],data2[i2-1])
            operand_list.append(n_op) 
        return operand_list

    def kernel_matrix_tnsm(self, y_t, x_t, exp, opers, indices_list, options, mode=None):
        """
        Calculate the kernel matrix using tensor network contraction accelerated by cuQuantum.

        Args:
            y_t (numpy.ndarray): The first set of input data.
            x_t (numpy.ndarray): The second set of input data.
            exp (str): The tensor network expression.
            opers (list): List of tensors.
            indices_list (list): List of index pairs for kernel matrix calculation.
            options (class): Options specified by cuquantum.NetworkOptions for the tensor network.
            mode (str, optional): If 'train', the function will make the kernel matrix symmetric and add a diagonal of ones.

        Returns:
            np.ndarray: The computed kernel matrix.
        """
        
        kernel_matrix = np.zeros((len(y_t),len(x_t)))
        i, oper = -1, opers[0]
        with Network(exp, *oper, options=options) as tn:
            tn.contract_path()
            for i1, i2 in indices_list:
                i += 1
                tn.reset_operands(*opers[i])
                amp_tn = abs(tn.contract()) ** 2
                kernel_matrix[i1-1][i2-1] = np.round(amp_tn,8)
            tn.free()
        if mode == 'train':
            kernel_matrix = kernel_matrix + kernel_matrix.T+np.diag(np.ones((len(x_t))))
            
        return kernel_matrix

    def compute_kernel_matrices(self, n_dim, data_train, data_test):
        bsp_qc = self.make_bsp(n_dim)

        indices_list_train = list(combinations(range(1, len(data_train) + 1), 2))  # Index pairs list of training data for kernel matrix calculation.
        indices_list_test  = list(product(range(1, len(data_test) + 1),range(1, len(data_train) + 1)))  # Index pairs list of testing data for kernel matrix calculation

        circuit = self.build_qsvm_qc(bsp_qc,n_dim, data_train[0], data_train[0])
        converter = CircuitToEinsum(circuit, dtype='complex128', backend='cupy')
        a = str(0).zfill(n_dim)
        exp, oper = converter.amplitude(a)

        operand_train = self.data_to_operand(n_dim,oper,data_train,data_train,indices_list_train)
        operand_test  = self.data_to_operand(n_dim,oper,data_test,data_train,indices_list_test)
        #print("The total number of the operands:", int(len(operand_train) + len(operand_test)))
        oper = operand_train[0]
        options = NetworkOptions(blocking="auto")
        network = Network(exp, *oper,options=options)
        path, info = network.contract_path()

        # Compute the kernel matrix for training and testing data
        self.tnsm_kernel_matrix_train = self.kernel_matrix_tnsm(data_train, data_train, exp, operand_train, indices_list_train, options, mode='train')
        self.tnsm_kernel_matrix_test  = self.kernel_matrix_tnsm(data_test, data_train, exp, operand_test, indices_list_test, options, mode=None)

    def optimize_parameters(self):
        """
        Optimize C, bandwidth_a, and bandwidth_alpha for every fold and every n in n_range using Bayesian optimization.
        """

        # Define the search space for Bayesian optimization
        space = [
            Real(1, 100.0, name='C'),               # Regularization parameter
            Real(0.1, 10.0, name='bandwidth_a'),      # Bandwidth scaling factor
            Real(0.0, 3.0, name='bandwidth_alpha')    # Bandwidth exponent
        ]

        # Iterate over each fold and each n in n_range
        for fold_id in range(self.n_folds):
            for n_idx, n in enumerate(self.n_range):
                X_train = self.data[fold_id]['X_train'][:, :n]
                y_train = self.data[fold_id]['Y_train']
                X_val = self.data[fold_id]['X_val'][:, :n]
                y_val = self.data[fold_id]['Y_val']

                # Define the objective function for Bayesian optimization
                @use_named_args(space)
                def objective(**params):
                    C = round(params['C'], 2)
                    bandwidth_a = round(params['bandwidth_a'], 2)
                    bandwidth_alpha = round(params['bandwidth_alpha'], 2)

                    # Rescale the data with the bandwidth parameters
                    c = bandwidth_a * np.power(float(n), -bandwidth_alpha)
                    X_train_scaled = c * X_train
                    X_val_scaled = c * X_val

                    # Compute kernel matrices
                    self.compute_kernel_matrices(n_dim=n, data_train=X_train_scaled, data_test=X_val_scaled)

                    # Train the classifier
                    clf = self.initialize_classifier(kernel=self.kernel, C=C)
                    clf.fit(self.tnsm_kernel_matrix_train, y_train)

                    # Evaluate on validation data
                    val_score = clf.score(self.tnsm_kernel_matrix_test, y_val)
                    print(f"For C={C}, bandwidth_a={bandwidth_a}, bandwidth_alpha={bandwidth_alpha} -> val_score={val_score}")
                    return -val_score  # Minimize the negative validation accuracy

                # Run Bayesian optimization
                res = gp_minimize(objective, space, n_calls=100, random_state=self.random_state)

                # Store the optimized parameters
                self.C[fold_id, n_idx] = round(res.x[0], 2)
                self.bandwidth_a[fold_id, n_idx] = round(res.x[1], 2)
                self.bandwidth_alpha[fold_id, n_idx] = round(res.x[2], 2)

                print(f"Fold {fold_id + 1}, n = {n}: Optimized C = {self.C[fold_id, n_idx]}, "
                      f"bandwidth_a = {self.bandwidth_a[fold_id, n_idx]}, "
                      f"bandwidth_alpha = {self.bandwidth_alpha[fold_id, n_idx]}")

    def perform_classification(self, info=True, validation=False, export=True):
        """
        Perform classification for each fold and each value of n in n_range.
        Dynamically use optimized C, bandwidth_a, and bandwidth_alpha.
        """
        folds_accs_train = np.zeros((self.n_range.shape[0], self.n_folds + 1))
        folds_accs_train[:, 0] = self.n_range
        folds_accs_test = np.zeros((self.n_range.shape[0], self.n_folds + 1))
        folds_accs_test[:, 0] = self.n_range

        for fold_id in range(self.n_folds):
            if info:
                print('FOLD: ', fold_id + 1, ' of ', self.n_folds)
            acc_train = []
            acc_test = []

            for n_idx, n in enumerate(self.n_range):
                X_train = self.data[fold_id]['X_train'][:, :n]
                y_train = self.data[fold_id]['Y_train']
                if validation:
                    X_test = self.data[fold_id]['X_val'][:, :n]
                    y_test = self.data[fold_id]['Y_val']
                else:
                    X_test = self.data[fold_id]['X_test'][:, :n]
                    y_test = self.data[fold_id]['Y_test']

                # Use optimized bandwidth parameters
                current_bandwidth_a = self.bandwidth_a[fold_id, n_idx]
                current_bandwidth_alpha = self.bandwidth_alpha[fold_id, n_idx]
                c = current_bandwidth_a * np.power(float(n), -current_bandwidth_alpha)
                X_train = c * X_train
                X_test = c * X_test

                # Compute kernel matrices
                self.compute_kernel_matrices(n_dim=n, data_train=X_train, data_test=X_test)

                # Use optimized C
                current_C = self.C[fold_id, n_idx]
                self.clf = self.initialize_classifier(kernel=self.kernel, C=current_C)

                # --------------Train--------------
                self.clf.fit(self.tnsm_kernel_matrix_train, y_train)
                y_train_pred = self.clf.predict(self.tnsm_kernel_matrix_train)
                acc_train.append(self.clf.score(self.tnsm_kernel_matrix_train, y_train))
                self.confusion_matrix_train = confusion_matrix(y_train, y_train_pred)

                # --------------Test--------------
                y_test_pred = self.clf.predict(self.tnsm_kernel_matrix_test)
                acc_test.append(self.clf.score(self.tnsm_kernel_matrix_test, y_test))
                self.confusion_matrix_test = confusion_matrix(y_test, y_test_pred)

                # -------------Export-------------
                if export:
                    self.export_confusion_matrix(method=self.method, fold_id=fold_id, n=n, is_train=True,
                                                    bandwidth_a=current_bandwidth_a, bandwidth_alpha=current_bandwidth_alpha)
                    self.export_confusion_matrix(method=self.method, fold_id=fold_id, n=n, is_train=False,
                                                    bandwidth_a=current_bandwidth_a, bandwidth_alpha=current_bandwidth_alpha)
                    self.export_kernel_matrices(method=self.method, fold_id=fold_id, n=n, is_train=True,
                                                    bandwidth_a=current_bandwidth_a, bandwidth_alpha=current_bandwidth_alpha)
                    self.export_kernel_matrices(method=self.method, fold_id=fold_id, n=n, is_train=False,
                                                    bandwidth_a=current_bandwidth_a, bandwidth_alpha=current_bandwidth_alpha)

            folds_accs_train[:, fold_id + 1] = np.array(acc_train)
            folds_accs_test[:, fold_id + 1] = np.array(acc_test)

        self.folds_accs_train = folds_accs_train
        self.folds_accs_test = folds_accs_test

        if export:
            self.export_accuracies(is_train=True, bandwidth_a=None, bandwidth_alpha=None)
            self.export_accuracies(is_train=False, bandwidth_a=None, bandwidth_alpha=None)
        
    def export_confusion_matrix(self, method, fold_id, n, bandwidth_a, bandwidth_alpha, is_train=True):
        self.create_directories()
        if(is_train):
            cm = self.confusion_matrix_train
        else:
            cm = self.confusion_matrix_train
        np.save(self.path_2_export_confusion_matrices+get_confusion_matrix_filename(method=self.method, fold_id=fold_id, n=n, is_train=is_train, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, bandwidth_a=bandwidth_a, bandwidth_alpha=bandwidth_alpha),cm)

    def export_accuracies(self, bandwidth_a, bandwidth_alpha, is_train=True):
        if(is_train):
            accs = self.folds_accs_train
        else:
            accs = self.folds_accs_test
        np.save(self.path_2_export_accuracies+get_accuracy_filename(method=self.method, is_train=is_train, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, bandwidth_a=bandwidth_a, bandwidth_alpha=bandwidth_alpha),accs)

    def export_kernel_matrices(self, bandwidth_a, bandwidth_alpha, method, fold_id, n, is_train):
        self.create_directories()
        if(is_train):
            km = self.tnsm_kernel_matrix_train
        else:
            km = self.tnsm_kernel_matrix_test
        np.save(self.path_2_export_kernel_matrices+get_kernel_matrix_filename(method=self.method, fold_id=fold_id, n=n, is_train=is_train, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, bandwidth_a=bandwidth_a, bandwidth_alpha=bandwidth_alpha),km)

    def run(self):
        self.optimize_parameters()
        self.perform_classification()   

#------------------------------------------

# Creating new class for not breaking the original code, will eventually merge TODO
class quantum_experiment_mpi:
    def __init__(self, comm, rank, size, dataset, random_state, train, val, test, data, class_1, class_2, ns, kernel='precomputed', method='quantum', bandwidth = True, path_2_setup = ''):
        self.path_2_setup = path_2_setup
        self.path_2_export_confusion_matrices = path_2_setup + f'results/{dataset}/confusion_matrices/'
        self.path_2_export_kernel_matrices = path_2_setup + f'results/{dataset}/kernel_matrices/'
        self.path_2_export_accuracies = path_2_setup + f'results/{dataset}/accuracies/'
        self.path_2_export_parameters = path_2_setup + f'results/{dataset}/parameters/'
        self.path_2_export_kernel_matrices_time = path_2_setup + f'results/{dataset}/kernel_matrices_time/'
        
        self.comm = comm
        self.rank = rank
        self.size = size

        self.class_1 = class_1
        self.class_2 = class_2
        self.n_range = ns

        self.dataset = dataset
        self.random_state = random_state
        self.train = train
        self.val = val
        self.test = test

        self.data = data
        self.n_folds = len(data)
        self.n_max = data[0]['X_train'].shape[1]
        self.m = data[0]['X_train'].shape[0]

        self.kernel = kernel
        self.method = method
        self.clf = self.initialize_classifier(kernel=kernel)

        self.C = np.zeros((self.n_folds, self.n_range.shape[0]))
        self.bandwidth_a = np.zeros((self.n_folds, self.n_range.shape[0]))
        self.bandwidth_alpha = np.zeros((self.n_folds, self.n_range.shape[0]))
        self.bandwidth = bandwidth
        
        self.current_kernel_matrix_train = None # used in optimize_parameters
        self.current_kernel_matrix_test = None
        self.tnsm_kernel_matrices_train = {} # [fold_id][n_idx] = kernel_matrix[x,x]
        self.tnsm_kernel_matrices_val = {} # [fold_id][n_idx] = kernel_matrix[y,x]
        self.tnsm_kernel_matrices_test = {} # [fold_id][n_idx] = kernel_matrix[y,x]
        self.qiskit_kernel_matrices_train = {} # [fold_id][n_idx] = kernel_matrix[x,x]
        self.qiskit_kernel_matrices_val = {} # [fold_id][n_idx] = kernel_matrix[y,x]
        self.qiskit_kernel_matrices_test = {} # [fold_id][n_idx] = kernel_matrix[y,x]
        self.tnsm_kernel_matrices_train_time = {} # [fold_id][n_idx] = kernel_matrix[x,x]
        self.tnsm_kernel_matrices_val_time = {} # [fold_id][n_idx] = kernel_matrix[y,x]
        self.tnsm_kernel_matrices_test_time = {} # [fold_id][n_idx] = kernel_matrix[y,x]
        self.qiskit_kernel_matrices_train_time = {} # [fold_id][n_idx] = kernel_matrix[x,x]
        self.qiskit_kernel_matrices_val_time = {} # [fold_id][n_idx] = kernel_matrix[y,x]
        self.qiskit_kernel_matrices_test_time = {} # [fold_id][n_idx] = kernel_matrix[y,x]


    def get_kernel_matrices(self, validation = False):
        """
        Returns kernel matrices, needed for comm.gather().
        """
        return [self.tnsm_kernel_matrices_train, self.tnsm_kernel_matrices_test, self.qiskit_kernel_matrices_train, self.qiskit_kernel_matrices_test]

    def get_kernel_matrices_time(self, validation = False):
        return [self.tnsm_kernel_matrices_train_time, self.tnsm_kernel_matrices_test_time, self.qiskit_kernel_matrices_train_time, self.qiskit_kernel_matrices_test_time]

    def get_parameters(self):
        """
        Returns parameters, needed for comm.gather().
        """
        return [self.C, self.bandwidth_a, self.bandwidth_alpha]

    def set_parameters(self, parameters):
        self.C = parameters[0]
        self.bandwidth_a = parameters[1]
        self.bandwidth_alpha = parameters[2]
        
    def merge_partial_kernel_matrices(self, all_partial_kernel_matrices, qiskit=False):
        """
        Merge kernel matrices from all folds+ranks and store them in self.tnsm_kernel_matrices_train/test.
        """
        for fold_id in range(self.n_folds):
            for n_idx, n in enumerate(self.n_range):
                # Find the first non-None partial matrix to get the correct shape
                shape_train = None
                shape_test = None
                for rank in range(self.size):
                    partial_train = all_partial_kernel_matrices[rank][0][fold_id][n_idx]
                    partial_test = all_partial_kernel_matrices[rank][1][fold_id][n_idx]
                    if shape_train is None and partial_train is not None:
                        shape_train = partial_train.shape
                    if shape_test is None and partial_test is not None:
                        shape_test = partial_test.shape
                    if shape_train and shape_test:
                        break

                # Initialize with correct shapes
                self.tnsm_kernel_matrices_train[fold_id][n_idx] = -(self.size-1)*np.eye(*shape_train)
                self.tnsm_kernel_matrices_test[fold_id][n_idx] = np.zeros(shape_test)
                if qiskit:
                    self.qiskit_kernel_matrices_train[fold_id][n_idx] = -(self.size-1)*np.eye(*shape_train)
                    self.qiskit_kernel_matrices_test[fold_id][n_idx] = np.zeros(shape_test)

                for rank in range(self.size):
                    self.tnsm_kernel_matrices_train[fold_id][n_idx] += all_partial_kernel_matrices[rank][0][fold_id][n_idx]
                    self.tnsm_kernel_matrices_test[fold_id][n_idx] += all_partial_kernel_matrices[rank][1][fold_id][n_idx]
                    if qiskit:
                        self.qiskit_kernel_matrices_train[fold_id][n_idx] += all_partial_kernel_matrices[rank][2][fold_id][n_idx]
                        self.qiskit_kernel_matrices_test[fold_id][n_idx] += all_partial_kernel_matrices[rank][3][fold_id][n_idx]

    def merge_partial_kernel_matrices_time(self, all_partial_kernel_matrices_time, qiskit=False):
        """
        Merge kernel matrices from all folds+ranks and store them in self.tnsm_kernel_matrices_train/test.
        """
        for fold_id in range(self.n_folds):
            for n_idx, n in enumerate(self.n_range):
                #if fold_id not in self.tnsm_kernel_matrices_train:
                #    self.tnsm_kernel_matrices_train[fold_id] = {}
                #if fold_id not in self.tnsm_kernel_matrices_test:
                #    self.tnsm_kernel_matrices_test[fold_id] = {}
                self.tnsm_kernel_matrices_train_time[fold_id][n_idx] = 0
                self.tnsm_kernel_matrices_test_time[fold_id][n_idx] = 0
                if qiskit:
                    self.qiskit_kernel_matrices_train_time[fold_id][n_idx] = 0
                    self.qiskit_kernel_matrices_test_time[fold_id][n_idx] = 0

                for rank in range(self.size):
                    self.tnsm_kernel_matrices_train_time[fold_id][n_idx] += all_partial_kernel_matrices_time[rank][0][fold_id][n_idx]
                    self.tnsm_kernel_matrices_test_time[fold_id][n_idx] += all_partial_kernel_matrices_time[rank][1][fold_id][n_idx]
                    if qiskit:
                        self.qiskit_kernel_matrices_train_time[fold_id][n_idx] += all_partial_kernel_matrices_time[rank][2][fold_id][n_idx]
                        self.qiskit_kernel_matrices_test_time[fold_id][n_idx] += all_partial_kernel_matrices_time[rank][3][fold_id][n_idx]

    def merge_parameters(self, all_parameters):
        """
        Merge parameters from all folds+ranks and store them in self.C, self.bandwidth_a, self.bandwidth_alpha.
        """
        for fold_id in range(self.n_folds):
            for n_idx, n in enumerate(self.n_range):
                self.C[fold_id, n_idx] = 0
                self.bandwidth_a[fold_id, n_idx] = 0 if self.bandwidth else 1
                self.bandwidth_alpha[fold_id, n_idx] = 0
                for rank in range(self.size):
                    self.C[fold_id, n_idx] += all_parameters[rank][0][fold_id, n_idx]
                    if self.bandwidth:
                        self.bandwidth_a[fold_id, n_idx] += all_parameters[rank][1][fold_id, n_idx]
                        self.bandwidth_alpha[fold_id, n_idx] += all_parameters[rank][2][fold_id, n_idx]

    def create_directories(self):
        os.makedirs(self.path_2_export_confusion_matrices, exist_ok=True)
        os.makedirs(self.path_2_export_kernel_matrices, exist_ok=True)
        os.makedirs(self.path_2_export_accuracies, exist_ok=True)
        os.makedirs(self.path_2_export_parameters, exist_ok=True)
        os.makedirs(self.path_2_export_kernel_matrices_time, exist_ok=True)

    def initialize_classifier(self, kernel='precomputed', C=1):
        clf = SVC(kernel=kernel, C=C)
        return(clf)
        
    def make_bsp(self,n_dim):
        param = ParameterVector("p",n_dim)
        bsp_qc = QuantumCircuit(n_dim)
        bsp_qc.h(list(range(n_dim)))
        i = 0
        for q in range(n_dim):
            bsp_qc.rz(param.params[q],[q])
            bsp_qc.ry(param.params[q],[q])
        for q in range(n_dim-1):
            bsp_qc.cx(0+i, 1+i)
            i+=1
        for q in range(n_dim):
            bsp_qc.rz(param.params[q],[q])
        return bsp_qc
        
    def build_qsvm_qc(self,bsp_qc,n_dim,y_t,x_t):
        qc_1 = bsp_qc.assign_parameters(y_t).to_gate()
        qc_2 = bsp_qc.assign_parameters(x_t).inverse().to_gate()
        kernel_qc = QuantumCircuit(n_dim)
        kernel_qc.append(qc_1,list(range(n_dim)))
        kernel_qc.append(qc_2,list(range(n_dim)))
        return kernel_qc
    
    def renew_operand(self,n_dim,oper_tmp,y_t,x_t):
        oper = oper_tmp.copy()
        n_zg, n_zy_g = [], []
        for d1 in y_t:
            z_g  = np.array([[np.exp(-1j*0.5*d1),0],[0,np.exp(1j*0.5*d1)]])
            n_zg.append(z_g)
            y_g  = np.array([[np.cos(d1/2),-np.sin(d1/2)],[np.sin(d1/2),np.cos(d1/2)]])
            n_zy_g.append(z_g)
            n_zy_g.append(y_g)
        oper[n_dim*2:n_dim*4] = cp.array(n_zy_g)
        oper[n_dim*5-1:n_dim*6-1] = cp.array(n_zg)
        n_zgd, n_zy_gd = [], []
        for d2 in x_t[::-1]:       
            z_gd  = np.array([[np.exp(1j*0.5*d2),0],[0,np.exp(-1j*0.5*d2)]])
            n_zgd.append(z_gd)  
            y_gd  = np.array([[np.cos(d2/2),np.sin(d2/2)],[-np.sin(d2/2),np.cos(d2/2)]])
            n_zy_gd.append(y_gd)
            n_zy_gd.append(z_gd)
        oper[n_dim*6-1:n_dim*7-1] = cp.array(n_zgd)
        oper[n_dim*8-2:n_dim*10-2] = cp.array(n_zy_gd)
        return oper

    def data_partition(self, indices_list):
        num_data = len(indices_list)
        chunk, extra = num_data // self.size, num_data % self.size
        data_begin = self.rank * chunk + min(self.rank, extra)
        data_end = num_data if self.rank == self.size - 1 else (self.rank + 1) * chunk + min(self.rank + 1, extra)
        data_index = range(data_begin,data_end)
        indices_list_rank = indices_list[data_begin:data_end]
        return indices_list_rank
    
    def data_to_operand(self, n_dim,operand_tmp,data1,data2,indices_list):
        operand_list = []
        for i1, i2 in indices_list:
            n_op = self.renew_operand(n_dim,operand_tmp,data1[i1-1],data2[i2-1])
            operand_list.append(n_op) 
        return operand_list

    def kernel_matrix_tnsm(self, y_t, x_t, exp, opers, indices_list, options, mode=None):
        """
        Calculate the kernel matrix using tensor network contraction accelerated by cuQuantum.

        Args:
            y_t (numpy.ndarray): The first set of input data.
            x_t (numpy.ndarray): The second set of input data.
            exp (str): The tensor network expression.
            opers (list): List of tensors.
            indices_list (list): List of index pairs for kernel matrix calculation.
            options (class): Options specified by cuquantum.NetworkOptions for the tensor network.
            mode (str, optional): If 'train', the function will make the kernel matrix symmetric and add a diagonal of ones.

        Returns:
            np.ndarray: The computed kernel matrix.
        """
        
        kernel_matrix = np.zeros((len(y_t),len(x_t)))
        i, oper = -1, opers[0]
        with Network(exp, *oper, options=options) as tn:
            tn.contract_path()
            for i1, i2 in indices_list:
                i += 1
                tn.reset_operands(*opers[i])
                amp_tn = abs(tn.contract()) ** 2
                kernel_matrix[i1-1][i2-1] = np.round(amp_tn,8)
            tn.free()
        if mode == 'train':
            kernel_matrix = kernel_matrix + kernel_matrix.T+np.diag(np.ones((len(x_t))))
            
        return kernel_matrix

    def kernel_matrix_qiskit(self, y_t, x_t, indices_list, mode=None):
        """
        Calculate the kernel matrix using Qiskit.

        Args:
            y_t (numpy.ndarray): The first set of input data.
            x_t (numpy.ndarray): The second set of input data.
            indices_list (list): List of index pairs for kernel matrix calculation.
            mode (str, optional): If 'train', the function will make the kernel matrix symmetric and add a diagonal of ones.

        Returns:
            np.ndarray: The computed kernel matrix.
        """
        
        kernel_matrix = np.zeros((len(y_t),len(x_t)))
        for i1, i2 in indices_list:
            qc = self.build_qsvm_qc(self.make_bsp(len(y_t[0])), len(y_t[0]), y_t[i1-1], x_t[i2-1])
            #backend = BasicAer.get_backend('statevector_simulator')
            # backend = StatevectorSimulator()
            # job = transpile(qc, backend)
            # result = backend.run(job).result()
            # statevector = result.get_statevector()
            statevector = Statevector.from_instruction(qc)
            prob0 = abs(statevector[0]) ** 2
            kernel_matrix[i1-1][i2-1] = np.round(prob0,8)
        if mode == 'train':
            kernel_matrix = kernel_matrix + kernel_matrix.T+np.diag(np.ones((len(x_t))))
            
        return kernel_matrix

    def optimize_parameters(self, calls = 100):
        """
        Optimize C, bandwidth_a, and bandwidth_alpha for every fold and every n in n_range using MPI.
        Each rank handles a subset of tasks based on self.rank and self.size.
        """
        # Define the search space for Bayesian optimization
        if self.bandwidth:
            space = [
                Real(1, 100.0, name='C'),               # Regularization parameter
                Real(0.1, 10.0, name='bandwidth_a'),    # Bandwidth scaling factor
                Real(0.0, 3.0, name='bandwidth_alpha')  # Bandwidth exponent
            ]
        else:   
            space = [
                Real(1, 100.0, name='C'),               # Regularization parameter
            ]

        # Distribute (fold_id, n_idx) pairs among ranks
        tasks = [(fold_id, n_idx) for fold_id in range(self.n_folds) for n_idx in range(len(self.n_range))]
        local_tasks = tasks[self.rank::self.size]  # Each rank gets a subset of tasks

        for fold_id, n_idx in local_tasks:
            n = self.n_range[n_idx]
            X_train = self.data[fold_id]['X_train'][:, :n]
            y_train = self.data[fold_id]['Y_train']
            X_val = self.data[fold_id]['X_val'][:, :n]
            y_val = self.data[fold_id]['Y_val']

            # Define the objective function for Bayesian optimization
            @use_named_args(space)
            def objective(**params):
                C = round(params['C'], 2)
                bandwidth_a = round(params['bandwidth_a'], 2) if 'bandwidth_a' in params else 1.0
                bandwidth_alpha = round(params['bandwidth_alpha'], 2) if 'bandwidth_alpha' in params else 0.0

                # Rescale the data with the bandwidth parameters
                c = bandwidth_a * np.power(float(n), -bandwidth_alpha)
                X_train_scaled = c * X_train
                X_val_scaled = c * X_val

                # Compute kernel matrices
                kernel_train, kernel_test = self.compute_full_kernel_matrices(n_dim=n, data_train=X_train_scaled, data_test=X_val_scaled)

                # Train the classifier
                clf = self.initialize_classifier(kernel=self.kernel, C=C)
                clf.fit(kernel_train, y_train)

                # Evaluate on validation data
                val_score = clf.score(kernel_test, y_val)
                
                print(f"Rank {self.rank} - Fold {fold_id + 1}, n = {n}: Optimizing C = {C}, bandwidth_a = {bandwidth_a}, bandwidth_alpha = {bandwidth_alpha}, val_score = {val_score}")
                return -val_score  # Minimize the negative validation accuracy

            # Run Bayesian optimization
            res = gp_minimize(objective, space, n_calls=calls, random_state=self.random_state)
            self.C[fold_id, n_idx] = round(res.x[0], 2)
            if self.bandwidth:
                print("Best parameters for fold_id:", fold_id, "n_idx:", n_idx, "C:", res.x[0], "bandwidth_a:", res.x[1], "bandwidth_alpha:", res.x[2], "val_score:", -res.fun)
                self.bandwidth_a[fold_id, n_idx] = round(res.x[1], 2)
                self.bandwidth_alpha[fold_id, n_idx] = round(res.x[2], 2)
        
            if(False):
                # Recompute kernel matrices with optimal parameters
                n = self.n_range[n_idx]
                X_train = self.data[fold_id]['X_train'][:, :n]
                y_train = self.data[fold_id]['Y_train']
                X_val = self.data[fold_id]['X_val'][:, :n]
                y_val = self.data[fold_id]['Y_val']

                # Use optimized bandwidth parameters
                current_bandwidth_a = self.bandwidth_a[fold_id, n_idx]
                current_bandwidth_alpha = self.bandwidth_alpha[fold_id, n_idx]
                c = current_bandwidth_a * np.power(float(n), -current_bandwidth_alpha)
                X_train_scaled = c * X_train
                X_val_scaled = c * X_val

                # Recompute kernel matrices
                kernel_train, kernel_val = self.compute_full_kernel_matrices(n_dim=n, data_train=X_train_scaled, data_test=X_val_scaled)

                # Recompute val_score
                clf = self.initialize_classifier(kernel=self.kernel, C=self.C[fold_id, n_idx])
                clf.fit(kernel_train, y_train)
                val_score = clf.score(kernel_val, y_val)
                print(f"Rank {self.rank} - Recomputed val_score for fold {fold_id + 1}, n = {n}: val_score = {val_score}")
                print("Recomputed kernel matrix for training data for fold_id:", fold_id, "n_idx:", n_idx, "is ", kernel_train)
                print("Recomputed kernel matrix for validation data for fold_id:", fold_id, "n_idx:", n_idx, "is ", kernel_val)

    def compute_full_kernel_matrices(self, n_dim, data_train, data_test):
        # Used in optimize_parameters
        bsp_qc = self.make_bsp(n_dim)

        indices_list_train = list(combinations(range(1, len(data_train) + 1), 2))  # Index pairs list of training data for kernel matrix calculation.
        indices_list_test  = list(product(range(1, len(data_test) + 1),range(1, len(data_train) + 1)))  # Index pairs list of testing data for kernel matrix calculation

        circuit = self.build_qsvm_qc(bsp_qc,n_dim, data_train[0], data_train[0])
        converter = CircuitToEinsum(circuit, dtype='complex128', backend='cupy')
        a = str(0).zfill(n_dim)
        exp, oper = converter.amplitude(a)

        operand_train = self.data_to_operand(n_dim,oper,data_train,data_train,indices_list_train)
        operand_test  = self.data_to_operand(n_dim,oper,data_test,data_train,indices_list_test)
        #print("The total number of the operands:", int(len(operand_train) + len(operand_test)))
        oper = operand_train[0]
        options = NetworkOptions(blocking="auto")
        network = Network(exp, *oper,options=options)
        path, info = network.contract_path()

        # Compute the kernel matrix for training and testing data
        self.current_kernel_matrix_train = self.kernel_matrix_tnsm(data_train, data_train, exp, operand_train, indices_list_train, options, mode='train')
        self.current_kernel_matrix_test  = self.kernel_matrix_tnsm(data_test, data_train, exp, operand_test, indices_list_test, options, mode=None)
        return self.current_kernel_matrix_train, self.current_kernel_matrix_test

    def compute_partial_kernel_matrices(self, validation = False, qiskit=False, cuTN=True):
        print("Computing kernel matrices")
        for fold_id in range(self.n_folds):
            for n_idx, n in enumerate(self.n_range):
                start = time.time()
                X_train = self.data[fold_id]['X_train'][:, :n]
                y_train = self.data[fold_id]['Y_train']
                if validation:
                    X_test = self.data[fold_id]['X_val'][:, :n]
                    y_test = self.data[fold_id]['Y_val']
                else:
                    X_test = self.data[fold_id]['X_test'][:, :n]
                    y_test = self.data[fold_id]['Y_test']

                # Use optimized bandwidth parameters
                current_bandwidth_a = self.bandwidth_a[fold_id, n_idx]
                current_bandwidth_alpha = self.bandwidth_alpha[fold_id, n_idx]
                c = current_bandwidth_a * np.power(float(n), -current_bandwidth_alpha)
                X_train = c * X_train
                X_test = c * X_test

                # TODO: rename everywhere
                n_dim, data_train, data_test = n, X_train, X_test

                bsp_qc = self.make_bsp(n_dim)

                indices_list_train_full = list(combinations(range(1, len(data_train) + 1), 2))  # Index pairs list of training data for kernel matrix calculation.
                indices_list_test_full  = list(product(range(1, len(data_test) + 1),range(1, len(data_train) + 1)))  # Index pairs list of testing data for kernel matrix calculation
                indices_list_train = self.data_partition(indices_list_train_full)
                indices_list_test  = self.data_partition(indices_list_test_full)

                if qiskit:
                    # Compute the kernel matrix using Qiskit
                    start_train = time.time()
                    new_kernel_matrix_train = self.kernel_matrix_qiskit(data_train, data_train, indices_list_train, mode='train')
                    end_train = time.time()
                    start_test = time.time()
                    new_kernel_matrix_test  = self.kernel_matrix_qiskit(data_test, data_train, indices_list_test, mode=None)
                    end_test = time.time()

                    # Store it in self.qiskit_kernel_matrices_train/test for current fold_id and n_idx, originally an empty dictionary
                    if fold_id not in self.qiskit_kernel_matrices_train:
                        self.qiskit_kernel_matrices_train[fold_id] = {}
                        self.qiskit_kernel_matrices_train_time[fold_id] = {}
                    self.qiskit_kernel_matrices_train[fold_id][n_idx] = new_kernel_matrix_train
                    self.qiskit_kernel_matrices_train_time[fold_id][n_idx] = end_train - start_train

                    if fold_id not in self.qiskit_kernel_matrices_test:
                        self.qiskit_kernel_matrices_test[fold_id] = {}
                        self.qiskit_kernel_matrices_test_time[fold_id] = {}
                    self.qiskit_kernel_matrices_test[fold_id][n_idx] = new_kernel_matrix_test
                    self.qiskit_kernel_matrices_test_time[fold_id][n_idx] = end_test - start_test

                if cuTN:
                    
                    start_all = time.time()
                    # Compute the kernel matrix using cuTN
                    circuit = self.build_qsvm_qc(bsp_qc,n_dim, data_train[0], data_train[0])
                    converter = CircuitToEinsum(circuit, dtype='complex128', backend='cupy')
                    a = str(0).zfill(n_dim)
                    exp, oper = converter.amplitude(a)

                    operand_train = self.data_to_operand(n_dim,oper,data_train,data_train,indices_list_train)
                    operand_test  = self.data_to_operand(n_dim,oper,data_test,data_train,indices_list_test)
                    #print("The total number of the operands:", int(len(operand_train) + len(operand_test)))
                    oper = operand_train[0]
                    options = NetworkOptions(blocking="auto")
                    network = Network(exp, *oper,options=options)
                    path, info = network.contract_path()

                    # Compute the kernel matrices with timing
                    start_train = time.time()
                    new_kernel_matrix_train = self.kernel_matrix_tnsm(data_train, data_train, exp, operand_train, indices_list_train, options, mode='train')
                    end_train = time.time()
                    start_test = time.time()
                    new_kernel_matrix_test  = self.kernel_matrix_tnsm(data_test, data_train, exp, operand_test, indices_list_test, options, mode=None)
                    end_test = time.time()

                    # Store it in self.tnsm_kernel_matrices_train/test for current fold_id and n_idx, originally an empty dictionary
                    if fold_id not in self.tnsm_kernel_matrices_train:
                        self.tnsm_kernel_matrices_train[fold_id] = {}
                        self.tnsm_kernel_matrices_train_time[fold_id] = {}
                    self.tnsm_kernel_matrices_train[fold_id][n_idx] = new_kernel_matrix_train
                    self.tnsm_kernel_matrices_train_time[fold_id][n_idx] = end_train - start_all

                    if fold_id not in self.tnsm_kernel_matrices_test:
                        self.tnsm_kernel_matrices_test[fold_id] = {}
                        self.tnsm_kernel_matrices_test_time[fold_id] = {}
                    self.tnsm_kernel_matrices_test[fold_id][n_idx] = new_kernel_matrix_test
                    self.tnsm_kernel_matrices_test_time[fold_id][n_idx] = end_test - start_test + start_train - start_all

    
    def export_all_kernel_matrices(self, validation = False, qiskit = False):
        for fold_id in range(self.n_folds):
            for n_idx, n in enumerate(self.n_range):
                X_train = self.data[fold_id]['X_train'][:, :n]
                y_train = self.data[fold_id]['Y_train']
                if validation:
                    X_test = self.data[fold_id]['X_val'][:, :n]
                    y_test = self.data[fold_id]['Y_val']
                else:
                    X_test = self.data[fold_id]['X_test'][:, :n]
                    y_test = self.data[fold_id]['Y_test']

                # Use optimized bandwidth parameters
                current_bandwidth_a = self.bandwidth_a[fold_id, n_idx]
                current_bandwidth_alpha = self.bandwidth_alpha[fold_id, n_idx]
                c = current_bandwidth_a * np.power(float(n), -current_bandwidth_alpha)
                X_train = c * X_train
                X_test = c * X_test
                
                # Export to file
                self.export_kernel_matrices(self.tnsm_kernel_matrices_train[fold_id][n_idx], method=self.method, fold_id=fold_id, n=n, is_train=True,
                                                    bandwidth_a=current_bandwidth_a, bandwidth_alpha=current_bandwidth_alpha)
                self.export_kernel_matrices(self.tnsm_kernel_matrices_test[fold_id][n_idx], method=self.method, fold_id=fold_id, n=n, is_train=False,
                                                    bandwidth_a=current_bandwidth_a, bandwidth_alpha=current_bandwidth_alpha)
                if qiskit:
                    self.export_kernel_matrices(self.qiskit_kernel_matrices_train[fold_id][n_idx], method=self.method, fold_id=fold_id, n=n, is_train=True,
                                                    bandwidth_a=current_bandwidth_a, bandwidth_alpha=current_bandwidth_alpha, label='qiskit_')
                    self.export_kernel_matrices(self.qiskit_kernel_matrices_test[fold_id][n_idx], method=self.method, fold_id=fold_id, n=n, is_train=False,
                                                    bandwidth_a=current_bandwidth_a, bandwidth_alpha=current_bandwidth_alpha, label='qiskit_')

    def export_all_kernel_matrices_time(self, validation = False, qiskit = False):
        np.save(self.path_2_export_kernel_matrices_time + get_accuracy_filename(method=self.method, is_train=True, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, bandwidth_a=None, bandwidth_alpha=None),self.tnsm_kernel_matrices_train_time)
        np.save(self.path_2_export_kernel_matrices_time + get_accuracy_filename(method=self.method, is_train=False, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, bandwidth_a=None, bandwidth_alpha=None),self.tnsm_kernel_matrices_test_time)
        if qiskit:
            np.save(self.path_2_export_kernel_matrices_time + "qiskit_" + get_accuracy_filename(method=self.method, is_train=True, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, bandwidth_a=None, bandwidth_alpha=None),self.qiskit_kernel_matrices_train_time)
            np.save(self.path_2_export_kernel_matrices_time + "qiskit_" + get_accuracy_filename(method=self.method, is_train=False, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, bandwidth_a=None, bandwidth_alpha=None),self.qiskit_kernel_matrices_test_time)


    def perform_classification(self, info=True, validation=False, export=True):
        """
        Perform classification for each fold and each value of n in n_range.
        Dynamically use optimized C, bandwidth_a, and bandwidth_alpha.
        """
        folds_accs_train = np.zeros((self.n_range.shape[0], self.n_folds + 1))
        folds_accs_train[:, 0] = self.n_range
        folds_accs_test = np.zeros((self.n_range.shape[0], self.n_folds + 1))
        folds_accs_test[:, 0] = self.n_range

        for fold_id in range(self.n_folds):
            if info:
                print('FOLD: ', fold_id + 1, ' of ', self.n_folds)
            acc_train = []
            acc_test = []

            for n_idx, n in enumerate(self.n_range):
                X_train = self.data[fold_id]['X_train'][:, :n]
                y_train = self.data[fold_id]['Y_train']
                if validation:
                    X_test = self.data[fold_id]['X_val'][:, :n]
                    y_test = self.data[fold_id]['Y_val']
                else:
                    X_test = self.data[fold_id]['X_test'][:, :n]
                    y_test = self.data[fold_id]['Y_test']

                # Use optimized bandwidth parameters
                current_bandwidth_a = self.bandwidth_a[fold_id, n_idx]
                current_bandwidth_alpha = self.bandwidth_alpha[fold_id, n_idx]
                c = current_bandwidth_a * np.power(float(n), -current_bandwidth_alpha)
                X_train = c * X_train
                X_test = c * X_test

                # Use optimized C
                current_C = self.C[fold_id, n_idx]
                self.clf = self.initialize_classifier(kernel=self.kernel, C=current_C)

                # --------------Train--------------
                kernel_train = self.tnsm_kernel_matrices_train[fold_id][n_idx]
                kernel_test = self.tnsm_kernel_matrices_test[fold_id][n_idx]
                self.clf.fit(kernel_train, y_train)
                y_train_pred = self.clf.predict(kernel_train)
                acc_train.append(self.clf.score(kernel_train, y_train))
                self.confusion_matrix_train = confusion_matrix(y_train, y_train_pred)

                # --------------Test--------------
                y_test_pred = self.clf.predict(kernel_test)
                acc_test.append(self.clf.score(kernel_test, y_test))
                self.confusion_matrix_test = confusion_matrix(y_test, y_test_pred)

                # -------------Export-------------
                if export:
                    self.export_confusion_matrix(method=self.method, fold_id=fold_id, n=n, is_train=True,
                                                    bandwidth_a=current_bandwidth_a, bandwidth_alpha=current_bandwidth_alpha)
                    self.export_confusion_matrix(method=self.method, fold_id=fold_id, n=n, is_train=False,
                                                    bandwidth_a=current_bandwidth_a, bandwidth_alpha=current_bandwidth_alpha)

            folds_accs_train[:, fold_id + 1] = np.array(acc_train)
            folds_accs_test[:, fold_id + 1] = np.array(acc_test)

        self.folds_accs_train = folds_accs_train
        self.folds_accs_test = folds_accs_test

        if export:
            self.export_accuracies(is_train=True, bandwidth_a=None, bandwidth_alpha=None)
            self.export_accuracies(is_train=False, bandwidth_a=None, bandwidth_alpha=None)
            self.export_parameters()
        
    def export_confusion_matrix(self, method, fold_id, n, bandwidth_a, bandwidth_alpha, is_train=True):
        self.create_directories()
        if(is_train):
            cm = self.confusion_matrix_train
        else:
            cm = self.confusion_matrix_train
        np.save(self.path_2_export_confusion_matrices+get_confusion_matrix_filename(method=self.method, fold_id=fold_id, n=n, is_train=is_train, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, bandwidth_a=bandwidth_a, bandwidth_alpha=bandwidth_alpha),cm)

    def export_accuracies(self, bandwidth_a, bandwidth_alpha, is_train=True):
        if(is_train):
            accs = self.folds_accs_train
        else:
            accs = self.folds_accs_test
        np.save(self.path_2_export_accuracies+get_accuracy_filename(method=self.method, is_train=is_train, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, bandwidth_a=bandwidth_a, bandwidth_alpha=bandwidth_alpha),accs)

    def export_kernel_matrices(self, km, bandwidth_a, bandwidth_alpha, method, fold_id, n, is_train, label=''):
        self.create_directories()
        np.save(self.path_2_export_kernel_matrices + label + get_kernel_matrix_filename(method=self.method, fold_id=fold_id, n=n, is_train=is_train, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, bandwidth_a=bandwidth_a, bandwidth_alpha=bandwidth_alpha),km)
    
    def export_parameters(self):
        self.create_directories()
        np.save(self.path_2_export_parameters+get_parameters_filename(method=self.method, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test),[self.C,self.bandwidth_a,self.bandwidth_alpha])