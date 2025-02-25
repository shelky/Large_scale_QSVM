import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import scipy.io

class prepare_indian_pines:
    def __init__(self, path: str = 'data/'):
        self.Pines = scipy.io.loadmat(path+'indian_pines_corrected.mat')
        self.Pines_gt = scipy.io.loadmat(path+'indian_pines_gt.mat')
        self.X_raw = np.array(self.Pines['indian_pines_corrected'])
        self.Y_raw = np.array(self.Pines_gt['indian_pines_gt'])
        self.X_flat = self.X_raw.reshape(self.X_raw.shape[0]*self.X_raw.shape[1], self.X_raw.shape[2])
        self.Y_flat = self.Y_raw.reshape(self.Y_raw.shape[0]*self.Y_raw.shape[1],)

    def prepare_classes(self, class_1: int, class_2: int):
        if(class_1 > 16 or class_2 > 16 or class_1 < 0 or class_2 < 0):
            print('ERROR: invalid class id')
            return
        
        if(class_1 == class_2):
            print('ERROR: choose different classes ids')
            return
        
        self.image_mask_class_1 = (self.Y_raw == class_1)
        self.image_mask_class_2 = (self.Y_raw == class_2)

        self.X_1 = self.X_raw[self.image_mask_class_1]
        #self.Y_1 = self.Y_raw[self.image_mask_class_1]
        self.Y_1 = np.zeros((self.X_1.shape[0],))
        self.X_2 = self.X_raw[self.image_mask_class_2]
        #self.Y_2 = self.Y_raw[self.image_mask_class_2]
        self.Y_2 = np.ones((self.X_2.shape[0],))

    def prepare_n_fold_cv(self, n_splits=5, shuffle=True, random_state=None, fraction=1):
        """Prepares n-fold stratified cross-validation with merged training and test sets."""
       
        # Select a fraction of the data for training and testing
        n_samples_1 = int(self.X_1.shape[0] * fraction)
        n_samples_2 = int(self.X_2.shape[0] * fraction)
        self.X_1 = self.X_1[:n_samples_1]
        self.X_2 = self.X_2[:n_samples_2]
        self.Y_1 = self.Y_1[:n_samples_1]
        self.Y_2 = self.Y_2[:n_samples_2]

        # Concatenate all data and labels
        X = np.concatenate([self.X_1, self.X_2], axis=0)
        Y = np.concatenate([self.Y_1, self.Y_2], axis=0)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)

        self.folds = []
        for train_idx, test_idx in skf.split(X, Y):
            X_train, X_test = X[train_idx], X[test_idx]
            Y_train, Y_test = Y[train_idx], Y[test_idx]

            self.folds.append({
                "X_train": X_train, "Y_train": Y_train,
                "X_test": X_test, "Y_test": Y_test,
            })

    def order_columns_by_variance(self):
            """Orders the columns of X in descending order of variance."""
            ordered_folds = []
            for fold in self.folds:
                X_train = fold['X_train']
                X_test = fold['X_test']
                Y_train = fold['Y_train']
                Y_test = fold['Y_test']
                variances = np.var(X_train, axis=0)  # Compute variance of each column
                sorted_indices = np.argsort(variances)[::-1]  # Sort indices in descending order
                X_train = X_train[:, sorted_indices]  # Reorder columns
                X_test = X_test[:, sorted_indices]  # Reorder columns
                ordered_folds.append({
                "X_train": X_train, "Y_train": Y_train,
                "X_test": X_test, "Y_test": Y_test,
                })
            self.folds = ordered_folds
                


    def standardize(self):
        standardized_folds = []
        for fold in self.folds:
            scaler = StandardScaler()
            X_train = fold['X_train']
            Y_train = fold['Y_train']
            X_test = fold['X_test']
            Y_test = fold['Y_test']

            X_train = scaler.fit_transform(X_train)  # Fit on train, transform train
            X_test = scaler.transform(X_test)  # Transform test using the same scaler
            standardized_folds.append({
                "X_train": X_train, "Y_train": Y_train,
                "X_test": X_test, "Y_test": Y_test,
            })
        self.folds = standardized_folds
         
    def prepare_dataset(self, class_1, class_2, n_splits=5, order=True, standardize=True, shuffle=True, random_state=None, fraction=1):
        self.prepare_classes(class_1=class_1, class_2=class_2)
        self.prepare_n_fold_cv(n_splits=n_splits, shuffle=shuffle, random_state=random_state, fraction=fraction)
        if(order): self.order_columns_by_variance()
        if(standardize): self.standardize()

    def get_dataset(self):
        return(self.folds)
    
    def get_dataset_reduced_dim(self, n=5):
        reduced_folds = []
        for fold in self.folds:
            scaler = StandardScaler()
            X_train = fold['X_train']
            Y_train = fold['Y_train']
            X_test = fold['X_test']
            Y_test = fold['Y_test']

            reduced_folds.append({
                "X_train": X_train[:,:n], "Y_train": Y_train,
                "X_test": X_test[:,:n], "Y_test": Y_test,
            })
        return(reduced_folds)
    
class prepare_indian_pines_with_splits:
    ###
    def __init__(self, path: str = 'data/'):
        self.Pines = scipy.io.loadmat(path+'indian_pines_corrected.mat')
        self.Pines_gt = scipy.io.loadmat(path+'indian_pines_gt.mat')
        self.X_raw = np.array(self.Pines['indian_pines_corrected'])
        self.Y_raw = np.array(self.Pines_gt['indian_pines_gt'])
        self.X_flat = self.X_raw.reshape(self.X_raw.shape[0]*self.X_raw.shape[1], self.X_raw.shape[2])
        self.Y_flat = self.Y_raw.reshape(self.Y_raw.shape[0]*self.Y_raw.shape[1],)

    def prepare_classes(self, class_1: int, class_2: int):
        if(class_1 > 16 or class_2 > 16 or class_1 < 0 or class_2 < 0):
            print('ERROR: invalid class id')
            return
        
        if(class_1 == class_2):
            print('ERROR: choose different classes ids')
            return
        
        self.image_mask_class_1 = (self.Y_raw == class_1)
        self.image_mask_class_2 = (self.Y_raw == class_2)

        self.X_1 = self.X_raw[self.image_mask_class_1]
        #self.Y_1 = self.Y_raw[self.image_mask_class_1]
        self.Y_1 = np.zeros((self.X_1.shape[0],))
        self.X_2 = self.X_raw[self.image_mask_class_2]
        #self.Y_2 = self.Y_raw[self.image_mask_class_2]
        self.Y_2 = np.ones((self.X_2.shape[0],))

    def prepare_n_fold_cv(self, n_splits=5, shuffle=True, random_state=None, fraction=1):
        """Prepares n-fold stratified cross-validation with merged training and test sets."""
       
        # Select a fraction of the data for training and testing
        n_samples_1 = int(self.X_1.shape[0] * fraction)
        n_samples_2 = int(self.X_2.shape[0] * fraction)
        self.X_1 = self.X_1[:n_samples_1]
        self.X_2 = self.X_2[:n_samples_2]
        self.Y_1 = self.Y_1[:n_samples_1]
        self.Y_2 = self.Y_2[:n_samples_2]

        # Concatenate all data and labels
        X = np.concatenate([self.X_1, self.X_2], axis=0)
        Y = np.concatenate([self.Y_1, self.Y_2], axis=0)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)

        self.folds = []
        for train_idx, test_idx in skf.split(X, Y):
            X_train, X_test = X[train_idx], X[test_idx]
            Y_train, Y_test = Y[train_idx], Y[test_idx]

            self.folds.append({
                "X_train": X_train, "Y_train": Y_train,
                "X_test": X_test, "Y_test": Y_test,
            })

    def order_columns_by_variance(self):
            """Orders the columns of X in descending order of variance."""
            ordered_folds = []
            for fold in self.folds:
                X_train = fold['X_train']
                X_test = fold['X_test']
                Y_train = fold['Y_train']
                Y_test = fold['Y_test']
                variances = np.var(X_train, axis=0)  # Compute variance of each column
                sorted_indices = np.argsort(variances)[::-1]  # Sort indices in descending order
                X_train = X_train[:, sorted_indices]  # Reorder columns
                X_test = X_test[:, sorted_indices]  # Reorder columns
                ordered_folds.append({
                "X_train": X_train, "Y_train": Y_train,
                "X_test": X_test, "Y_test": Y_test,
                })
            self.folds = ordered_folds
                


    def standardize(self):
        standardized_folds = []
        for fold in self.folds:
            scaler = StandardScaler()
            X_train = fold['X_train']
            Y_train = fold['Y_train']
            X_test = fold['X_test']
            Y_test = fold['Y_test']

            X_train = scaler.fit_transform(X_train)  # Fit on train, transform train
            X_test = scaler.transform(X_test)  # Transform test using the same scaler
            standardized_folds.append({
                "X_train": X_train, "Y_train": Y_train,
                "X_test": X_test, "Y_test": Y_test,
            })
        self.folds = standardized_folds
         
    def prepare_dataset(self, class_1, class_2, n_splits=5, order=True, standardize=True, shuffle=True, random_state=None, fraction=1):
        self.prepare_classes(class_1=class_1, class_2=class_2)
        self.prepare_n_fold_cv(n_splits=n_splits, shuffle=shuffle, random_state=random_state, fraction=fraction)
        if(order): self.order_columns_by_variance()
        if(standardize): self.standardize()

    def get_dataset(self):
        return(self.folds)
    
    def get_dataset_reduced_dim(self, n=5):
        reduced_folds = []
        for fold in self.folds:
            scaler = StandardScaler()
            X_train = fold['X_train']
            Y_train = fold['Y_train']
            X_test = fold['X_test']
            Y_test = fold['Y_test']

            reduced_folds.append({
                "X_train": X_train[:,:n], "Y_train": Y_train,
                "X_test": X_test[:,:n], "Y_test": Y_test,
            })
        return(reduced_folds)