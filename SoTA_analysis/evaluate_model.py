import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.model_selection import cross_val_score
from scipy.stats import sem


def evaluate_model(model, test_features, test_labels, predictions, probabilities):
    # Compute confusion matrix
    tn, fp, fn, tp = confusion_matrix(test_labels, predictions).ravel()

    # Compute metrics
    precision = precision_score(test_labels, predictions)
    recall = recall_score(test_labels, predictions)
    specificity = tn / (tn+fp)
    accuracy = accuracy_score(test_labels, predictions)
    f_measure = f1_score(test_labels, predictions)
    iou = tp / (tp + fp + fn)
    npv = tn / (tn + fn)
    fpr = fp / (fp + tn)
    mcc = (tp*tn - fp*fn) / ((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))**0.5

    # Compute AUC
    auc = roc_auc_score(test_labels, probabilities)

    # Compute CI for AUC using cross-validation on test set
    cv_scores = cross_val_score(model, test_features, test_labels.ravel(), cv=2, scoring='roc_auc')
    ci = sem(cv_scores) * 1.96

    # Return metrics as a vector
    return [tp, fp, fn, tn, precision, recall, specificity, accuracy, f_measure, iou, npv, fpr, mcc, auc, ci]


def evaluate_model_conf_matrix(test_labels, predictions):
    # Compute confusion matrix
    tn, fp, fn, tp = confusion_matrix(test_labels, predictions).ravel()

    # Compute metrics
    precision = precision_score(test_labels, predictions)
    recall = recall_score(test_labels, predictions)
    specificity = tn / (tn+fp)
    accuracy = accuracy_score(test_labels, predictions)
    f_measure = f1_score(test_labels, predictions)
    iou = tp / (tp + fp + fn)
    npv = tn / (tn + fn)
    fpr = fp / (fp + tn)
    mcc = (tp*tn - fp*fn) / ((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))**0.5

    # Compute AUC
    #auc = roc_auc_score(test_labels, probabilities)

    # Compute CI for AUC using cross-validation on test set
    #cv_scores = cross_val_score(model, test_features, test_labels.ravel(), cv=2, scoring='roc_auc')
    #ci = sem(cv_scores) * 1.96

    # Return metrics as a vector
    return [tp, fp, fn, tn, precision, recall, specificity, accuracy, f_measure, iou, npv, fpr, mcc]
