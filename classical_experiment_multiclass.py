import os
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
import numpy as np
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args
from sklearn.metrics.pairwise import rbf_kernel
from tools_multiclass import *

#------------------------------------------
class classical_experiment:
    def __init__(self, dataset, random_state, train, val, test, data, class_1, class_2, ns, kernel='rbf', path_2_setup=''):
        self.dataset = dataset
        self.path_2_setup = path_2_setup
        self.path_2_export_confusion_matrices = path_2_setup + f'results/{dataset}/confusion_matrices/'
        self.path_2_export_kernel_matrices = path_2_setup + f'results/{dataset}/kernel_matrices/'
        self.path_2_export_accuracies = path_2_setup + f'results/{dataset}/accuracies/'
        self.path_2_export_parameters = path_2_setup + f'results/{dataset}/parameters/'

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
        self.C = np.zeros((self.n_folds,self.n_range.shape[0]))
        self.gamma = np.zeros((self.n_folds,self.n_range.shape[0]))
       
        self.method = kernel
        self.clf = self.initialize_classifier(kernel=kernel)

    def initialize_classifier(self, kernel='rbf', C=1.0, gamma='scale'):
        clf = SVC(kernel=kernel, C=C, gamma=gamma)
        return clf

    def create_directories(self):
        os.makedirs(self.path_2_export_confusion_matrices, exist_ok=True)
        os.makedirs(self.path_2_export_kernel_matrices, exist_ok=True)
        os.makedirs(self.path_2_export_accuracies, exist_ok=True)
        os.makedirs(self.path_2_export_parameters, exist_ok=True)

    def optimize_parameters(self):
        # Define the search space for Bayesian optimization
        space = [Real(1, 100, name='C'), Real(0.0001, 1.0, name='gamma')]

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
                    C = round(params['C'], 4)
                    gamma = round(params['gamma'], 4)
                    clf = self.initialize_classifier(kernel=self.method, C=C, gamma=gamma)
                    clf.fit(X_train, y_train)
                    val_score = clf.score(X_val, y_val)
                    print(f"For C={C}, gamma={gamma} -> val_score={val_score}")
                    return -val_score  # Minimize the negative validation accuracy

                # Run Bayesian optimization
                res = gp_minimize(objective, space, n_calls=50, random_state=fold_id*1000+n_idx)

                # Store the optimized parameters
                self.C[fold_id, n_idx] = round(res.x[0], 4)
                self.gamma[fold_id, n_idx] = round(res.x[1], 4)

                print(f"Fold {fold_id + 1}, n = {n}: Optimized C = {self.C[fold_id, n_idx]}, "
                      f"gamma = {self.gamma[fold_id, n_idx]}")

    def perform_classification(self, info=True, export=True):
        self.create_directories()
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
                X_test = self.data[fold_id]['X_test'][:, :n]
                y_train = self.data[fold_id]['Y_train']
                y_test = self.data[fold_id]['Y_test']

                current_C, current_gamma = self.C[fold_id, n_idx], self.gamma[fold_id, n_idx]

                # Initialize classifier with dynamic C and gamma
                self.clf = self.initialize_classifier(kernel=self.method, C=current_C, gamma=current_gamma)

                # --------------Kernel-------------
                # Compute kernel matrix from clf
                self.clf.fit(X_train, y_train)
                if self.method == 'rbf': # only one we care about rn
                    self.kernel_matrix_train = rbf_kernel(X_train, X_train, gamma=self.clf.gamma)
                    self.kernel_matrix_test = rbf_kernel(X_test, X_train, gamma=self.clf.gamma)

                # --------------Train--------------
                y_train_pred = self.clf.predict(X_train)
                acc_train.append(self.clf.score(X_train, y_train))
                self.confusion_matrix_train = confusion_matrix(y_train, y_train_pred)

                # --------------Test--------------
                y_test_pred = self.clf.predict(X_test)
                acc_test.append(self.clf.score(X_test, y_test))
                self.confusion_matrix_test = confusion_matrix(y_test, y_test_pred)

                # -------------Export-------------
                if export:
                    self.export_kernel_matrices(method=self.method, fold_id=fold_id, n=n, is_train=True)
                    self.export_kernel_matrices(method=self.method, fold_id=fold_id, n=n, is_train=False)
                    self.export_confusion_matrix(method=self.method, fold_id=fold_id, n=n, is_train=True)
                    self.export_confusion_matrix(method=self.method, fold_id=fold_id, n=n, is_train=False)
                    self.export_parameters()

            folds_accs_train[:, fold_id + 1] = np.array(acc_train)
            folds_accs_test[:, fold_id + 1] = np.array(acc_test)

        self.folds_accs_train = folds_accs_train
        self.folds_accs_test = folds_accs_test

        if export:
            self.export_accuracies(is_train=True)
            self.export_accuracies(is_train=False)

    def export_confusion_matrix(self, method, fold_id, n, is_train=True):
        if(is_train):
            cm = self.confusion_matrix_train
        else:
            cm = self.confusion_matrix_test
        np.save(self.path_2_export_confusion_matrices+get_confusion_matrix_filename(method=self.method, fold_id=fold_id, n=n, is_train=is_train, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, C=self.C),cm)

    def export_accuracies(self, is_train=True):
        if(is_train):
            accs = self.folds_accs_train
        else:
            accs = self.folds_accs_test
        np.save(self.path_2_export_accuracies+get_accuracy_filename(method=self.method, is_train=is_train, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, C=self.C),accs)
    
    def export_kernel_matrices(self, method, fold_id, n, is_train):
        self.create_directories()
        if(is_train):
            km = self.kernel_matrix_train
        else:
            km = self.kernel_matrix_test
        np.save(self.path_2_export_kernel_matrices+get_kernel_matrix_filename(method=self.method, fold_id=fold_id, n=n, is_train=is_train, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test, C=self.C),km)

    def export_parameters(self):
        np.save(self.path_2_export_parameters+get_parameters_filename(method=self.method, class_1=self.class_1, class_2=self.class_2, random_state=self.random_state, train=self.train, val = self.val, test=self.test),[self.C,self.gamma])

    def run(self):
        self.optimize_parameters()
        self.perform_classification()

class classical_experiment_multiclass:
    def __init__(self, dataset, random_state, train, val, test, data, classes, ns, kernel='rbf', path_2_setup=''):
        self.dataset = dataset
        self.path_2_setup = path_2_setup
        self.path_2_export_confusion_matrices = path_2_setup + f'results/{dataset}/confusion_matrices/'
        self.path_2_export_kernel_matrices = path_2_setup + f'results/{dataset}/kernel_matrices/'
        self.path_2_export_accuracies = path_2_setup + f'results/{dataset}/accuracies/'
        self.path_2_export_parameters = path_2_setup + f'results/{dataset}/parameters/'

        self.classes = classes  # List of classes for multiclass classification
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
        self.C = np.zeros((self.n_folds,self.n_range.shape[0]))
        self.gamma = np.zeros((self.n_folds,self.n_range.shape[0]))
       
        self.method = kernel
        self.clf = self.initialize_classifier(kernel=kernel)

    def initialize_classifier(self, kernel='rbf', C=1.0, gamma='scale'):
        # Use one-vs-rest (ovr) decision function for multiclass classification
        clf = SVC(kernel=kernel, C=C, gamma=gamma, decision_function_shape='ovr')
        return clf

    def create_directories(self):
        os.makedirs(self.path_2_export_confusion_matrices, exist_ok=True)
        os.makedirs(self.path_2_export_kernel_matrices, exist_ok=True)
        os.makedirs(self.path_2_export_accuracies, exist_ok=True)
        os.makedirs(self.path_2_export_parameters, exist_ok=True)

    def optimize_parameters(self):
        # Define the search space for Bayesian optimization
        space = [Real(1, 100, name='C'), Real(0.0001, 1.0, name='gamma')]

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
                    C = round(params['C'], 4)
                    gamma = round(params['gamma'], 4)
                    clf = self.initialize_classifier(kernel=self.method, C=C, gamma=gamma)
                    clf.fit(X_train, y_train)
                    val_score = clf.score(X_val, y_val)
                    print(f"For C={C}, gamma={gamma} -> val_score={val_score}")
                    return -val_score  # Minimize the negative validation accuracy

                # Run Bayesian optimization
                res = gp_minimize(objective, space, n_calls=50, random_state=fold_id*1000+n_idx)

                # Store the optimized parameters
                self.C[fold_id, n_idx] = round(res.x[0], 4)
                self.gamma[fold_id, n_idx] = round(res.x[1], 4)

                print(f"Fold {fold_id + 1}, n = {n}: Optimized C = {self.C[fold_id, n_idx]}, "
                      f"gamma = {self.gamma[fold_id, n_idx]}")

    def perform_classification(self, info=True, export=True):
        self.create_directories()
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
                X_test = self.data[fold_id]['X_test'][:, :n]
                y_train = self.data[fold_id]['Y_train']
                y_test = self.data[fold_id]['Y_test']

                current_C, current_gamma = self.C[fold_id, n_idx], self.gamma[fold_id, n_idx]

                # Initialize classifier with dynamic C and gamma
                self.clf = self.initialize_classifier(kernel=self.method, C=current_C, gamma=current_gamma)

                # --------------Kernel-------------
                # Compute kernel matrix from clf
                self.clf.fit(X_train, y_train)
                if self.method == 'rbf': # only one we care about rn
                    self.kernel_matrix_train = rbf_kernel(X_train, X_train, gamma=self.clf.gamma)
                    self.kernel_matrix_test = rbf_kernel(X_test, X_train, gamma=self.clf.gamma)

                # --------------Train--------------
                y_train_pred = self.clf.predict(X_train)
                acc_train.append(self.clf.score(X_train, y_train))
                self.confusion_matrix_train = confusion_matrix(y_train, y_train_pred)

                # --------------Test--------------
                y_test_pred = self.clf.predict(X_test)
                acc_test.append(self.clf.score(X_test, y_test))
                self.confusion_matrix_test = confusion_matrix(y_test, y_test_pred)

                # -------------Export-------------
                if export:
                    self.export_kernel_matrices(method=self.method, fold_id=fold_id, n=n, is_train=True)
                    self.export_kernel_matrices(method=self.method, fold_id=fold_id, n=n, is_train=False)
                    self.export_confusion_matrix(method=self.method, fold_id=fold_id, n=n, is_train=True)
                    self.export_confusion_matrix(method=self.method, fold_id=fold_id, n=n, is_train=False)
                    self.export_parameters()

            folds_accs_train[:, fold_id + 1] = np.array(acc_train)
            folds_accs_test[:, fold_id + 1] = np.array(acc_test)

        self.folds_accs_train = folds_accs_train
        self.folds_accs_test = folds_accs_test

        if export:
            self.export_accuracies(is_train=True)
            self.export_accuracies(is_train=False)

    def export_confusion_matrix(self, method, fold_id, n, is_train=True):
        if(is_train):
            cm = self.confusion_matrix_train
        else:
            cm = self.confusion_matrix_test
        np.save(self.path_2_export_confusion_matrices+get_confusion_matrix_filename(method=self.method, fold_id=fold_id, n=n, is_train=is_train, classes=self.classes, random_state=self.random_state, train=self.train, val = self.val, test=self.test, C=self.C),cm)

    def export_accuracies(self, is_train=True):
        if(is_train):
            accs = self.folds_accs_train
        else:
            accs = self.folds_accs_test
        np.save(self.path_2_export_accuracies+get_accuracy_filename(method=self.method, is_train=is_train, classes=self.classes, random_state=self.random_state, train=self.train, val = self.val, test=self.test, C=self.C),accs)
    
    def export_kernel_matrices(self, method, fold_id, n, is_train):
        self.create_directories()
        if(is_train):
            km = self.kernel_matrix_train
        else:
            km = self.kernel_matrix_test
        np.save(self.path_2_export_kernel_matrices+get_kernel_matrix_filename(method=self.method, fold_id=fold_id, n=n, is_train=is_train, classes=self.classes, random_state=self.random_state, train=self.train, val = self.val, test=self.test, C=self.C),km)

    def export_parameters(self):
        np.save(self.path_2_export_parameters+get_parameters_filename(method=self.method, classes=self.classes, random_state=self.random_state, train=self.train, val = self.val, test=self.test),[self.C,self.gamma])

    def run(self):
        self.optimize_parameters()
        self.perform_classification()