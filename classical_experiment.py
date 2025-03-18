import os
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
import numpy as np
from tools import *

#------------------------------------------
class classical_experiment:
    def __init__(self, dataset, random_state, train, val, test, data, class_1, class_2, ns, kernel='rbf', C=-1):
        self.dataset = dataset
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
        self.C = C

        self.method = kernel
        self.clf = self.initialize_classifier(kernel=kernel, C=C)

    def initialize_classifier(self, kernel='rbf', C=-1):
        if(C==-1):
            clf = SVC(kernel=kernel)
            return(clf)
        else:
            clf = SVC(kernel=kernel, C=C)
            return(clf)

    def create_directories(self):
        os.makedirs(self.path_2_export_confusion_matrices, exist_ok=True)
        os.makedirs(self.path_2_export_kernel_matrices, exist_ok=True)
        os.makedirs(self.path_2_export_accuracies, exist_ok=True)

    def perform_classification(self, info=True, export=True):
        self.create_directories()
        folds_accs_train = np.zeros((self.n_range.shape[0],self.n_folds+1))
        folds_accs_train[:,0] = self.n_range
        folds_accs_test = np.zeros((self.n_range.shape[0],self.n_folds+1))
        folds_accs_test[:,0] = self.n_range
        for fold_id in range(self.n_folds):
            if(info): print('FOLD: ', fold_id+1, ' of ', self.n_folds)
            acc_train = []
            acc_test = []
            for n in self.n_range:
                X_train = self.data[fold_id]['X_train'][:,:n]
                X_test = self.data[fold_id]['X_test'][:,:n]
                y_train = self.data[fold_id]['Y_train']
                y_test = self.data[fold_id]['Y_test']
                # --------------Kernel-------------
                # compute kernel matrix from clf
                self.kernel_matrix_train = self.clf.fit(X_train, y_train).decision_function(X_train)
                self.kernel_matrix_test = self.clf.decision_function(X_test)
                # --------------Train--------------
                self.clf.fit(X_train, y_train)
                y_train_pred = self.clf.predict(X_train)
                acc_train.append(self.clf.score(X_train, y_train))
                self.confusion_matrix_train = confusion_matrix(y_train, y_train_pred)
                # --------------Test--------------
                y_test_pred = self.clf.predict(X_test)
                acc_test.append(self.clf.score(X_test, y_test))
                #print('Test acc: ', acc_test[-1])
                self.confusion_matrix_test = confusion_matrix(y_test, y_test_pred)
                # -------------Export-------------
                if export:
                    self.export_kernel_matrices(method=self.method, fold_id=fold_id, n=n, is_train=True)
                    self.export_kernel_matrices(method=self.method, fold_id=fold_id, n=n, is_train=False)
                    self.export_confusion_matrix(method=self.method, fold_id=fold_id, n=n, is_train=True)
                    self.export_confusion_matrix(method=self.method, fold_id=fold_id, n=n, is_train=False)
            folds_accs_train[:,fold_id+1] = np.array(acc_train)
            folds_accs_test[:,fold_id+1] = np.array(acc_test)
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
