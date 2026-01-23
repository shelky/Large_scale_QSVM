def format_number(i: int, digits: int) -> str:
    return f"{i:0{digits}d}"

def get_confusion_matrix_filename(method, fold_id, n, is_train, classes, random_state, train, val, test, C=1, bandwidth_a=1, bandwidth_alpha=0, n_digits=3, class_digits=2):
    if(is_train):
        stage = '_train_'
    else:
        stage = '_test_'
    classes_str = '_'.join([format_number(c, digits=class_digits) for c in classes])
    filename = method + stage + 'fold_' + str(int(fold_id)) + '_dim_' + str(train) + '_' + str(val) + '_' + str(test) + '_randomstate_' + str(random_state) + '_n_' + format_number(n, digits=n_digits) + '_classes_' + classes_str
    #if method == 'quantum':
    #    filename += '_a_' + str(bandwidth_a) + '_alpha_' + str(bandwidth_alpha)
    #else:
    #    filename += '_C_' + str(C)
    filename += '.npy'
    return(filename)

def get_accuracy_filename(method, is_train, classes, random_state, train, val, test, C=1, bandwidth_a=1, bandwidth_alpha=0, n_digits=3, class_digits=2):
    if(is_train):
        stage = '_train_'
    else:
        stage = '_test_'
    classes_str = '_'.join([format_number(c, digits=class_digits) for c in classes])
    filename = method + stage + 'dim_' + str(train) + '_' + str(val) + '_' + str(test) + '_randomstate_' + str(random_state) + '_classes_' + classes_str   
    #if method == 'quantum':
    #    filename += '_a_' + str(bandwidth_a) + '_alpha_' + str(bandwidth_alpha)
    #else:
    #    filename += '_C_' + str(C)
    filename += '.npy'
    return(filename)

def get_kernel_matrix_filename(method, fold_id, n, is_train, classes, random_state, train, val, test, C=1, bandwidth_a=1, bandwidth_alpha=0, n_digits=3, class_digits=2):
    if(is_train):
        stage = '_train_'
    else:
        stage = '_test_'
    classes_str = '_'.join([format_number(c, digits=class_digits) for c in classes])
    filename = method + stage + 'fold_' + str(int(fold_id)) + '_dim_' + str(train) + '_' + str(val) + '_' + str(test) + '_randomstate_' + str(random_state) + '_n_' + format_number(n, digits=n_digits) + '_classes_' + classes_str
    #if method == 'quantum':
    #    filename += '_a_' + str(bandwidth_a) + '_alpha_' + str(bandwidth_alpha)
    #else:
    #    filename += '_C_' + str(C)
    filename += '.npy'
    return(filename)

def get_parameters_filename(method, classes, random_state, train, val, test, n_digits=3, class_digits=2):
    classes_str = '_'.join([format_number(c, digits=class_digits) for c in classes])
    filename = method + '_dim_' + str(train) + '_' + str(val) + '_' + str(test) + '_randomstate_' + str(random_state) + '_classes_' + classes_str
    #if method == 'quantum':
    #    filename += '_a_' + str(bandwidth_a) + '_alpha_' + str(bandwidth_alpha)
    #else:
    #    filename += '_C_' + str(C)
    filename += '.npy'
    return(filename)