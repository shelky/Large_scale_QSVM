import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import scipy.io
import glob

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
        # Update self.folds with the standardized data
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
    def __init__(self, random_state=0, path: str = 'data/Indian Pines/indiana_fold_', fold_id_max=4):
        self.path = path 
        self.fold_id_max = fold_id_max

        self.tests = []
        self.tests_gt = []
        self.Xs_all = []
        self.Ys_all = []
        self.random_state = random_state
        for fold_id in range(self.fold_id_max):
            test = np.load(path+str(fold_id)+'/test.npy')
            test = test.reshape((test.shape[0]*test.shape[1], test.shape[2]))
            test_gt = np.load(path+str(fold_id)+'/test_gt.npy')
            test_gt = test_gt.reshape((test_gt.shape[0]*test_gt.shape[1], ))
            self.tests.append(test)
            self.tests_gt.append(test_gt)
            self.Xs_all.append(self.create_XY_all(fold_id=fold_id)[0])
            self.Ys_all.append(self.create_XY_all(fold_id=fold_id)[1])
        
    def create_XY_all(self, fold_id):
        fs = glob.glob(self.path+str(fold_id)+'/patch*')
        fs = [f for f in fs if 'gt' not in f]
        fs.sort()

        patches = []
        patches_gt = []
        for f in fs:
            patch = np.load(f)
            patch = patch.reshape((patch.shape[0]*patch.shape[1],patch.shape[2]))
            patch_gt = np.load(f.replace('.', '_gt.'))
            patch_gt = patch_gt.reshape((patch_gt.shape[0]*patch_gt.shape[1],))
            patches.append(patch)
            patches_gt.append(patch_gt)

        X_all = np.concatenate(patches)
        Y_all = np.concatenate(patches_gt)

        return(X_all, Y_all)

    def prepare_classes_multiclass_fold(self, class_1: int, class_2: int, fold_id: int):
        if(class_1 > 16 or class_2 > 16 or class_1 < 0 or class_2 < 0):
            print('ERROR: invalid class id')
            return
        
        if(class_1 == class_2):
            print('ERROR: choose different classes ids')
            return
        
        image_mask_class_1 = (self.Ys_all[fold_id] == class_1)
        image_mask_class_2 = (self.Ys_all[fold_id] == class_2)

        X_1 = self.Xs_all[fold_id][image_mask_class_1]
        #self.Y_1 = self.Y_raw[self.image_mask_class_1]
        Y_1 = np.zeros((X_1.shape[0],))
        X_2 = self.Xs_all[fold_id][image_mask_class_2]
        #self.Y_2 = self.Y_raw[self.image_mask_class_2]
        Y_2 = np.ones((X_2.shape[0],))
        return(X_1,Y_1,X_2,Y_2)

    def prepare_classes_fold(self, class_1: int, class_2: int, fold_id: int):
        if(class_1 > 16 or class_2 > 16 or class_1 < 0 or class_2 < 0):
            print('ERROR: invalid class id')
            return
        
        if(class_1 == class_2):
            print('ERROR: choose different classes ids')
            return
        
        image_mask_class_1 = (self.Ys_all[fold_id] == class_1)
        image_mask_class_2 = (self.Ys_all[fold_id] == class_2)

        X_1 = self.Xs_all[fold_id][image_mask_class_1]
        #self.Y_1 = self.Y_raw[self.image_mask_class_1]
        Y_1 = np.zeros((X_1.shape[0],))
        X_2 = self.Xs_all[fold_id][image_mask_class_2]
        #self.Y_2 = self.Y_raw[self.image_mask_class_2]
        Y_2 = np.ones((X_2.shape[0],))
        return(X_1,Y_1,X_2,Y_2)

    def prepare_classes_test(self, class_1: int, class_2:int):
        self.X_tests = []
        self.Y_tests = []
        for fold_id in range(self.fold_id_max):
            gt_mask_1 = (self.tests_gt[fold_id] == class_1)
            gt_mask_2 = (self.tests_gt[fold_id] == class_2)
            X_1 = self.tests[fold_id][gt_mask_1]
            X_2 = self.tests[fold_id][gt_mask_2]
            self.X_tests.append(np.concatenate([X_1,X_2],axis=0))
            self.Y_tests.append(np.concatenate([np.zeros((X_1.shape[0],)), np.ones((X_2.shape[0],))], axis=0))

    def prepare_classes_multiclass_test(self, classes: list):
        """Prepares multiclass test data, taking a list of class indices."""
        if any(c > 16 or c < 0 for c in classes):
            print('ERROR: invalid class id')
            return
        
        if len(classes) != len(set(classes)):
            print('ERROR: duplicate classes found')
            return
        
        self.X_tests = []
        self.Y_tests = []
        
        for fold_id in range(self.fold_id_max):
            Xs_test_fold = []
            Ys_test_fold = []
            
            for class_idx, class_id in enumerate(classes):
                gt_mask = (self.tests_gt[fold_id] == class_id)
                X_class = self.tests[fold_id][gt_mask]
                Y_class = np.full((X_class.shape[0],), class_idx)
                
                Xs_test_fold.append(X_class)
                Ys_test_fold.append(Y_class)
            
            self.X_tests.append(np.concatenate(Xs_test_fold, axis=0))
            self.Y_tests.append(np.concatenate(Ys_test_fold, axis=0))

    def prepare_classes(self, class_1: int, class_2: int):
        self.Xs_1 = []
        self.Xs_2 = []
        self.Ys_1 = []
        self.Ys_2 = []
        for fold_id in range(self.fold_id_max):
            self.Xs_1.append(self.prepare_classes_fold(class_1=class_1, class_2=class_2, fold_id=fold_id)[0])
            self.Ys_1.append(self.prepare_classes_fold(class_1=class_1, class_2=class_2, fold_id=fold_id)[1])
            self.Xs_2.append(self.prepare_classes_fold(class_1=class_1, class_2=class_2, fold_id=fold_id)[2])
            self.Ys_2.append(self.prepare_classes_fold(class_1=class_1, class_2=class_2, fold_id=fold_id)[3])

    def prepare_classes_multiclass(self, classes: list):
        """Prepares multiclass data for training, taking a list of class indices."""
        if any(c > 16 or c < 0 for c in classes):
            print('ERROR: invalid class id')
            return
        
        if len(classes) != len(set(classes)):
            print('ERROR: duplicate classes found')
            return
        
        self.Xs_multiclass = []
        self.Ys_multiclass = []
        
        for fold_id in range(self.fold_id_max):
            Xs_fold = []
            Ys_fold = []
            
            for class_idx, class_id in enumerate(classes):
                image_mask = (self.Ys_all[fold_id] == class_id)
                X_class = self.Xs_all[fold_id][image_mask]
                Y_class = np.full((X_class.shape[0],), class_idx)
                
                Xs_fold.append(X_class)
                Ys_fold.append(Y_class)
            
            self.Xs_multiclass.append(np.concatenate(Xs_fold, axis=0))
            self.Ys_multiclass.append(np.concatenate(Ys_fold, axis=0))

    def prepare_folds(self, n_train=20, n_val=5, n_test=50):
        self.folds = []
        for fold_id in range(self.fold_id_max):
            X1 = self.Xs_1[fold_id]
            X2 = self.Xs_2[fold_id]
            Y1 = self.Ys_1[fold_id]
            Y2 = self.Ys_2[fold_id]
            X_tv = np.concatenate([X1, X2], axis=0)
            Y_tv = np.concatenate([Y1, Y2], axis=0)

            # Ensure n_train + n_val does not exceed the available data
            if n_train + n_val > X_tv.shape[0]:
                raise ValueError(f"Requested n_train ({n_train}) + n_val ({n_val}) exceeds available data ({X_tv.shape[0]}).")

            # Shuffle the data
            rng = np.random.default_rng(seed=self.random_state)
            indices = rng.permutation(X_tv.shape[0])
            X_tv = X_tv[indices]
            Y_tv = Y_tv[indices]

            # Stratified train/val split
            sss_train_val = StratifiedShuffleSplit(n_splits=1, train_size=n_train, test_size=n_val, random_state=self.random_state)
            for train_index, val_index in sss_train_val.split(X_tv, Y_tv):
                X_train, X_val = X_tv[train_index], X_tv[val_index]
                y_train, y_val = Y_tv[train_index], Y_tv[val_index]

            # Test split
            X_test_full = self.X_tests[fold_id]
            Y_test_full = self.Y_tests[fold_id]

            # Ensure n_test does not exceed the available test data
            if n_test > X_test_full.shape[0]:
                raise ValueError(f"Requested n_test ({n_test}) exceeds available test data ({X_test_full.shape[0]}).")

            # Stratified test split
            sss_test = StratifiedShuffleSplit(n_splits=1, test_size=n_test, random_state=self.random_state)
            for _, test_index in sss_test.split(X_test_full, Y_test_full):
                X_test = X_test_full[test_index]
                y_test = Y_test_full[test_index]

            # Append the fold
            self.folds.append({
                "X_train": X_train, "Y_train": y_train,
                "X_val": X_val, "Y_val": y_val,
                "X_test": X_test, "Y_test": y_test
            })

    def prepare_folds_multiclass(self, n_train=20, n_val=5, n_test=50):
        """Prepares multiclass folds for training, validation, and testing."""
        self.folds = []
        for fold_id in range(self.fold_id_max):
            X_tv = self.Xs_multiclass[fold_id]
            Y_tv = self.Ys_multiclass[fold_id]

            # Ensure n_train + n_val does not exceed the available data
            if n_train + n_val > X_tv.shape[0]:
                raise ValueError(f"Requested n_train ({n_train}) + n_val ({n_val}) exceeds available data ({X_tv.shape[0]}).")

            # Shuffle the data
            rng = np.random.default_rng(seed=self.random_state)
            indices = rng.permutation(X_tv.shape[0])
            X_tv = X_tv[indices]
            Y_tv = Y_tv[indices]

            # Stratified train/val split
            sss_train_val = StratifiedShuffleSplit(n_splits=1, train_size=n_train, test_size=n_val, random_state=self.random_state)
            for train_index, val_index in sss_train_val.split(X_tv, Y_tv):
                X_train, X_val = X_tv[train_index], X_tv[val_index]
                y_train, y_val = Y_tv[train_index], Y_tv[val_index]

            # Test split
            X_test_full = self.X_tests[fold_id]
            Y_test_full = self.Y_tests[fold_id]

            # Ensure n_test does not exceed the available test data
            if n_test > X_test_full.shape[0]:
                raise ValueError(f"Requested n_test ({n_test}) exceeds available test data ({X_test_full.shape[0]}).")

            # Stratified test split
            sss_test = StratifiedShuffleSplit(n_splits=1, test_size=n_test, random_state=self.random_state)
            for _, test_index in sss_test.split(X_test_full, Y_test_full):
                X_test = X_test_full[test_index]
                y_test = Y_test_full[test_index]

            # Append the fold
            self.folds.append({
                "X_train": X_train, "Y_train": y_train,
                "X_val": X_val, "Y_val": y_val,
                "X_test": X_test, "Y_test": y_test
            })

    def order_columns_by_variance(self):
            """Orders the columns of X in descending order of variance."""
            ordered_folds = []
            for fold in self.folds:
                X_train = fold['X_train']
                X_test = fold['X_test']
                X_val = fold['X_val']
                Y_val = fold['Y_val']
                Y_train = fold['Y_train']
                Y_test = fold['Y_test']
                variances = np.var(np.concatenate([X_train,X_val], axis=0), axis=0)  # Compute variance of each column
                sorted_indices = np.argsort(variances)[::-1]  # Sort indices in descending order
                X_train = X_train[:, sorted_indices]  # Reorder columns
                X_val = X_val[:, sorted_indices]  # Reorder columns
                X_test = X_test[:, sorted_indices]  # Reorder columns
                ordered_folds.append({
                "X_train": X_train, "Y_train": Y_train,
                "X_val": X_val, "Y_val": Y_val,
                "X_test": X_test, "Y_test": Y_test,
                })
            self.folds = ordered_folds
                
    def standardize(self):
        standardized_folds = []
        for fold in self.folds:
            scaler = StandardScaler()
            X_train = fold['X_train']
            Y_train = fold['Y_train']
            X_val = fold['X_val']
            Y_val = fold['Y_val']
            X_test = fold['X_test']
            Y_test = fold['Y_test']

            X_train = scaler.fit_transform(X_train)  # Fit on train, transform train
            X_val = scaler.transform(X_val)  # Transform validation using the same scaler
            X_test = scaler.transform(X_test)  # Transform test using the same scaler
            standardized_folds.append({
                "X_train": X_train, "Y_train": Y_train,
                "X_val": X_val, "Y_val": Y_val,
                "X_test": X_test, "Y_test": Y_test,
            })
        self.folds = standardized_folds
         
    def prepare_dataset(self, class_1, class_2, n_train=10, n_val=10, n_test=10, order=True, standardize=True):
        self.prepare_classes(class_1=class_1, class_2=class_2)
        self.prepare_classes_test(class_1=class_1, class_2=class_2)
        self.prepare_folds(n_train=n_train, n_val=n_val, n_test=n_test)
        if(order): self.order_columns_by_variance()
        if(standardize): self.standardize()

    def prepare_dataset_multiclass(self, classes, n_train=10, n_val=10, n_test=10, order=True, standardize=True):
        self.prepare_classes_multiclass(classes=classes)
        self.prepare_classes_multiclass_test(classes=classes)
        self.prepare_folds_multiclass(n_train=n_train, n_val=n_val, n_test=n_test)
        if(order): self.order_columns_by_variance()
        if(standardize): self.standardize()

    def get_dataset(self):
        return(self.folds)
    
    def prepare_dataset_wholemap(self, classes, n_train=10, n_val=10, n_test=10, order=True, standardize=True):
        self.prepare_classes_multiclass(classes=classes)
        self.prepare_classes_multiclass_test(classes=classes)
        self.prepare_folds_multiclass(n_train=n_train, n_val=n_val, n_test=n_test)
        self.X_tests_whole = []
        self.Y_tests_whole = []

        # Read the Indian Pines data
        Pines = scipy.io.loadmat('data/indian_pines_corrected.mat')
        Pines_gt = scipy.io.loadmat('data/indian_pines_gt.mat')
        X_raw = np.array(Pines['indian_pines_corrected'])
        Y_raw = np.array(Pines_gt['indian_pines_gt'])
        
        # Flatten the spatial dimensions
        X_flat = X_raw.reshape(X_raw.shape[0]*X_raw.shape[1], X_raw.shape[2])
        Y_flat = Y_raw.reshape(Y_raw.shape[0]*Y_raw.shape[1],)
        print("X: ", X_flat.shape, Y_flat.shape, Y_flat[:100])
        
        # Filter for the specified classes and remap labels
        for fold_id in range(self.fold_id_max):
            mask = np.isin(Y_flat, classes)
            X_whole_fold = X_flat[mask]
            Y_whole_fold = Y_flat[mask]
            if fold_id == 1:
                print("X filtered: ", X_whole_fold.shape, Y_whole_fold.shape, Y_whole_fold[:1000])
            
            # Remap class labels to 0, 1, 2, ... to match training labels
            Y_remapped = np.zeros_like(Y_whole_fold)
            for class_idx, class_id in enumerate(classes):
                Y_remapped[Y_whole_fold == class_id] = class_idx
            
            self.X_tests_whole.append(X_whole_fold)
            self.Y_tests_whole.append(Y_remapped)
        
        # Substituting test to previously defined splits for given classes
        for fold_id in range(self.fold_id_max):
            self.folds[fold_id]['X_test'] = self.X_tests_whole[fold_id]
            self.folds[fold_id]['Y_test'] = self.Y_tests_whole[fold_id]

        if(order): self.order_columns_by_variance()
        if(standardize): self.standardize()
