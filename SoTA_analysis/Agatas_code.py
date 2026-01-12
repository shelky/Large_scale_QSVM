import os
import pandas as pd
import numpy as np
from scipy.stats import norm
from sklearn import svm
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
#from xgboost import XGBClassifier
from imblearn.ensemble import RUSBoostClassifier
from joblib import dump
from evaluate_model import evaluate_model


imputer = SimpleImputer(strategy='mean')


def Fun_featuresAugmentation(trainTable, labelTrainingFold, n):
    augTrainData = np.zeros((trainTable.shape[0]*n, trainTable.shape[1]))
    augTrainLabel = np.zeros((labelTrainingFold.shape[0] * n,))

    for i in range(n):
        augTrainDataTmp = np.zeros_like(trainTable)

        for col_idx, column in enumerate(trainTable.T):
            augColumn = column.copy()  # Create a copy of the column to avoid modifying the original data
            uc = np.unique(augColumn[~np.isnan(augColumn)])

            if np.array_equal(uc, [0, 1]):
                prob = np.sum(augColumn) / len(augColumn)
                x = np.random.rand(len(augColumn))
                ind = x < prob
                augColumn[ind] = 1 - augColumn[ind]
            else:
                ind = np.isnan(augColumn)
                augColumn[ind] = 0
                r = norm.rvs(scale=np.std(augColumn), size=len(augColumn))
                augColumn = np.abs(augColumn + r)

            augTrainDataTmp[:, col_idx] = augColumn

        augTrainData[i*augColumn.shape[0]:(i+1)*augColumn.shape[0],:] = augTrainDataTmp

        augColumn = labelTrainingFold.copy()  # Create a copy of the labels to avoid modifying the original data
        uc = np.unique(augColumn[~np.isnan(augColumn)])

        if np.array_equal(uc, [0, 1]):
            prob = np.sum(augColumn) / len(augColumn)
            x = np.random.rand(len(augColumn))
            ind = x < prob
            augColumn[ind] = 1 - augColumn[ind]
        else:
            r = norm.rvs(scale=np.std(augColumn), size=len(augColumn))
            augColumn = np.abs(augColumn + r)

        augTrainLabel[i*augColumn.shape[0]:(i+1)*augColumn.shape[0]] = augColumn

    return {'data': augTrainData, 'label': augTrainLabel}


def handle_missing_values(data, strategy):
    if data.ndim == 1:
        data = np.expand_dims(data, axis=-1)

    if strategy == 'mean':
        # Check if data is a DataFrame or Series
        if isinstance(data, pd.Series):
            data = data.to_frame()
        return imputer.fit_transform(data), np.ndarray(())
    elif strategy == 'drop':
        return data[~np.isnan(data).any(axis=1), :], ~np.isnan(data).any(axis=1)


if __name__ == '__main__':
    path_features = 'features/'
    filename_features = '20250320_spectralCurveMedian_100.csv'
    full_path_feature = os.path.join(path_features, filename_features)
    df = pd.read_csv(full_path_feature, sep=",")

    fold_column_idx = 1
    label_column_idx = 7

    # User's choice of bands as a vector
    bands = [30, 39, 40, 110, 225]  # Example vector, replace with user input

    # Create a directory for the models
    model_dir = os.path.join("results/featureSelection", os.path.splitext(filename_features)[0])
    os.makedirs(model_dir, exist_ok=True)

    classifierList = [
        "SVM",
        "KNN",
        "RF",
        "DT",
        "LR",
        "RUSBoost", 
        "GentleBoost",
        "GaussianNaiveBayes",
        "AdaBoost",
        "XGBoost"
    ]

    missing_values_strategy = 'drop'
    test_type = 0
    isAugmentation = False

    results = pd.DataFrame(
        columns=['Model', 'Fold', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall', 'Specificity', 'Accuracy',
                 'F-measure', 'IoU', 'NPV', 'FPR', 'MCC', 'AUC', 'CI'])

    for i in range(1, 6):
        if test_type == 1:
            test_fold = df[df[df.columns[fold_column_idx]] == i]
        else:
            test_fold = df[df[df.columns[fold_column_idx]] == i]

        train_fold = df[df[df.columns[fold_column_idx]] != i]

        train_features, idxs_to_remove = None, None
        for band in bands:
            train_features_band, idxs_to_remove_band = handle_missing_values(train_fold.iloc[:, band].to_numpy(), missing_values_strategy)
            if train_features is None:
                train_features = train_features_band
                idxs_to_remove = idxs_to_remove_band
            else:
                train_features = np.concatenate((train_features, train_features_band), axis=1)
        train_labels, _ = handle_missing_values(np.expand_dims(train_fold.iloc[:, label_column_idx].to_numpy(), -1), missing_values_strategy)
        if len(idxs_to_remove) != 0:
            train_labels = train_labels[idxs_to_remove,:]
        train_features[train_features == np.inf] = 0

        test_features, idxs_to_remove = None, None
        for band in bands:
            test_features_band, idxs_to_remove_band = handle_missing_values(test_fold.iloc[:, band].to_numpy(), missing_values_strategy)
            if test_features is None:
                test_features = test_features_band
                idxs_to_remove = idxs_to_remove_band
            else:
                test_features = np.concatenate((test_features, test_features_band), axis=1)
        test_labels, _ = handle_missing_values(np.expand_dims(test_fold.iloc[:, label_column_idx].to_numpy(), -1), missing_values_strategy)
        if len(idxs_to_remove) != 0:
            test_labels = test_labels[idxs_to_remove,:]
        test_features[test_features == np.inf] = 0

        if len(test_labels.shape) == 1:
            test_labels = np.expand_dims(test_labels, -1)
            train_labels = np.expand_dims(train_labels, -1)

        if isAugmentation and np.any(train_labels == 1):
            indices = np.where(train_labels == 1)
            out = Fun_featuresAugmentation(train_features[indices[0]], train_labels[indices], 10)
            train_features = np.concatenate((train_features, out['data']))
            train_labels = np.concatenate((train_labels, np.expand_dims(out['label'], -1)))

        classifiers = {
            "SVM": svm.SVC(kernel='rbf', cache_size=1000, probability=True),
            "KNN": KNeighborsClassifier(n_neighbors=1),
            "RF": RandomForestClassifier(oob_score=True),
            "DT": DecisionTreeClassifier(),
            "LR": LogisticRegression(solver='liblinear'),
            "RUSBoost": RUSBoostClassifier(learning_rate=1, algorithm="SAMME"),
            "GentleBoost": GradientBoostingClassifier(),
            "GaussianNaiveBayes": GaussianNB(),
            "AdaBoost": AdaBoostClassifier(n_estimators=200, learning_rate=0.01),
            #"XGBoost": XGBClassifier(scale_pos_weight=float(sum(train_labels == 0) / sum(train_labels == 1))),
        }

        for classifier_name in classifierList:
            if classifier_name in classifiers:
                model = classifiers[classifier_name]
                model.fit(train_features, train_labels.ravel())
                print(classifier_name)
                model_filename = os.path.join(model_dir, f"{os.path.splitext(filename_features)[0]}_{classifier_name}_fold{i}.joblib")
                dump(model, model_filename)
                print(f"Model saved as {model_filename}")

                predictions = model.predict(test_features)

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(test_features)[:, 1]
                else:
                    probabilities = None

                metrics = evaluate_model(model, test_features, test_labels, predictions, probabilities)
                print(metrics)

                results_row = pd.Series([model_filename, i] + metrics, index=results.columns)
                results = pd.concat([results, results_row.to_frame().T], ignore_index=True)

                results_filename = os.path.join(model_dir, f"{os.path.splitext(filename_features)[0]}_ml_result.csv")
                results.to_csv(results_filename, index=False)

