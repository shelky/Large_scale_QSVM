import numpy as np
from sklearn.metrics import confusion_matrix, multilabel_confusion_matrix, roc_auc_score
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, cohen_kappa_score, matthews_corrcoef, balanced_accuracy_score
from sklearn.model_selection import cross_val_score
from scipy.stats import sem

def evaluate_model_multiclass(test_labels, predictions):
    metrics = {
        # Overall metrics
        'accuracy': accuracy_score(test_labels, predictions),
        'balanced_accuracy': balanced_accuracy_score(test_labels, predictions),
        
        # Macro averages (all classes equally important)
        'precision_macro': precision_score(test_labels, predictions, average='macro'),
        'recall_macro': recall_score(test_labels, predictions, average='macro'),
        'f1_macro': f1_score(test_labels, predictions, average='macro'),
        
        # Weighted averages (for imbalanced classes)
        'precision_weighted': precision_score(test_labels, predictions, average='weighted'),
        'recall_weighted': recall_score(test_labels, predictions, average='weighted'),
        'f1_weighted': f1_score(test_labels, predictions, average='weighted'),
        
        # Additional balanced metrics
        'cohen_kappa': cohen_kappa_score(test_labels, predictions),
        'mcc': matthews_corrcoef(test_labels, predictions),
    }
    # Convert dict to a list of metrics
    metrics = [metrics[key] for key in metrics.keys()]
    return metrics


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
