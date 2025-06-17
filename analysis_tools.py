import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy.stats import linregress

def get_acc_files(path):
    accs_files = os.listdir(path)
    return(accs_files)

def get_accs(accs_files, path_2_directory):
    Q_train_f = [f for f in accs_files if ('quantum' in f and 'train' in f)][0]
    Q_train = np.load(path_2_directory+Q_train_f)

    Q_test_f = [f for f in accs_files if ('quantum' in f and 'test' in f)][0]
    Q_test = np.load(path_2_directory+Q_test_f)

    C_train_f = [f for f in accs_files if ('rbf' in f and 'train' in f)][0]
    C_train = np.load(path_2_directory+C_train_f)

    C_test_f = [f for f in accs_files if ('rbf' in f and 'test' in f)][0]
    C_test = np.load(path_2_directory+C_test_f)

    return(Q_train, Q_test, C_train, C_test)

def analyze_parameter_behavior(x_vals, c_arr):
    """
    For each row in c_arr, perform:
      - Power-law fit (log-log regression)
      - Exponential fit (log-linear regression)
    First print fit details, then show corresponding plots.
    """
    results = []

    # Step 1: Compute and print fit details
    print("Fit summaries:\n")
    for i in range(c_arr.shape[0]):
        y = c_arr[i]

        # Power-law: log-log regression
        valid_idx_power = (x_vals > 0) & (y > 0)
        x_log = np.log(x_vals[valid_idx_power])
        y_log = np.log(y[valid_idx_power])
        slope_p, intercept_p, r_value_p, _, _ = linregress(x_log, y_log)

        # Exponential: log-linear regression
        valid_idx_exp = y > 0
        x_exp = x_vals[valid_idx_exp]
        y_log_exp = np.log(y[valid_idx_exp])
        slope_e, intercept_e, r_value_e, _, _ = linregress(x_exp, y_log_exp)

        # Save results
        results.append({
            'split': i,
            'x_log': x_log, 'y_log': y_log, 'slope_p': slope_p, 'intercept_p': intercept_p, 'r2_p': r_value_p**2,
            'x_exp': x_exp, 'y_log_exp': y_log_exp, 'slope_e': slope_e, 'intercept_e': intercept_e, 'r2_e': r_value_e**2,
            'x_vals_power': x_vals[valid_idx_power], 'y_vals_power': y[valid_idx_power],
            'y_vals_exp': y[valid_idx_exp]
        })

        # Print fit results
        print(f"Split {i+1}:")
        print(f"  Power-law fit:     log(y) = {slope_p:.4f} * log(x) + {intercept_p:.4f}  (R² = {r_value_p**2:.4f})")
        print(f"  Exponential fit:   log(y) = {slope_e:.4f} * x + {intercept_e:.4f}      (R² = {r_value_e**2:.4f})\n")

    # Step 2: Show plots
    for res in results:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle(f"Split {res['split']+1}")

        # Power-law plot (log-log)
        x_vals_power = res['x_vals_power']
        y_vals_power = res['y_vals_power']
        y_pred_p = np.exp(res['intercept_p'] + res['slope_p'] * res['x_log'])
        axs[0].loglog(x_vals_power, y_vals_power, 'o', label='Data')
        axs[0].loglog(x_vals_power, y_pred_p, '-', label=f'Fit: R²={res["r2_p"]:.4f}')
        axs[0].set_xlabel("x")
        axs[0].set_ylabel("y")
        axs[0].set_title("Power-law fit (log-log)")
        axs[0].legend()

        # Exponential plot (semi-log)
        x_exp = res['x_exp']
        y_vals_exp = res['y_vals_exp']
        y_pred_e = np.exp(res['intercept_e'] + res['slope_e'] * x_exp)
        axs[1].semilogy(x_exp, y_vals_exp, 'o', label='Data')
        axs[1].semilogy(x_exp, y_pred_e, '-', label=f'Fit: R²={res["r2_e"]:.4f}')
        axs[1].set_xlabel("x")
        axs[1].set_ylabel("y")
        axs[1].set_title("Exponential fit (semi-log)")
        axs[1].legend()

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()

def analyze_behavior_with_table(x_vals, c_arr, save_dir=None):
    """
    Analyze power-law and exponential behavior of each row in c_arr.
    Prints fit summaries, shows and/or saves plots, and returns a summary DataFrame.

    Parameters:
    - x_vals: 1D numpy array of x values
    - c_arr: 2D numpy array of shape (num_splits, num_x)
    - save_dir: optional directory path to save plots (as PNG files)
    """
    results = []
    table_rows = []

    print("Fit summaries:\n")
    for i in range(c_arr.shape[0]):
        y = c_arr[i]

        # Power-law: log-log regression
        valid_idx_power = (x_vals > 0) & (y > 0)
        x_log = np.log(x_vals[valid_idx_power])
        y_log = np.log(y[valid_idx_power])
        slope_p, intercept_p, r_value_p, _, _ = linregress(x_log, y_log)

        # Exponential: log-linear regression
        valid_idx_exp = y > 0
        x_exp = x_vals[valid_idx_exp]
        y_log_exp = np.log(y[valid_idx_exp])
        slope_e, intercept_e, r_value_e, _, _ = linregress(x_exp, y_log_exp)

        # Save fit results to table
        table_rows.append({
            "Split": i + 1,
            "Fit": "Power law",
            "a": slope_p,
            "b": intercept_p,
            "R^2": r_value_p**2
        })
        table_rows.append({
            "Split": i + 1,
            "Fit": "Exponential",
            "a": slope_e,
            "b": intercept_e,
            "R^2": r_value_e**2
        })

        # Print fit results
        print(f"Split {i+1}:")
        print(f"  Power-law fit:     log(y) = {slope_p:.4f} * log(x) + {intercept_p:.4f}  (R² = {r_value_p**2:.4f})")
        print(f"  Exponential fit:   log(y) = {slope_e:.4f} * x + {intercept_e:.4f}      (R² = {r_value_e**2:.4f})\n")

        # Save for plotting
        results.append({
            'split': i,
            'x_log': x_log, 'y_log': y_log, 'slope_p': slope_p, 'intercept_p': intercept_p, 'r2_p': r_value_p**2,
            'x_exp': x_exp, 'y_log_exp': y_log_exp, 'slope_e': slope_e, 'intercept_e': intercept_e, 'r2_e': r_value_e**2,
            'x_vals_power': x_vals[valid_idx_power], 'y_vals_power': y[valid_idx_power],
            'y_vals_exp': y[valid_idx_exp]
        })

    # Step 2: Show or save plots
    for res in results:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle(f"Split {res['split']+1}")

        # Power-law plot
        y_pred_p = np.exp(res['intercept_p'] + res['slope_p'] * res['x_log'])
        axs[0].loglog(res['x_vals_power'], res['y_vals_power'], 'o', label='Data')
        axs[0].loglog(res['x_vals_power'], y_pred_p, '-', label=f'Fit: R²={res["r2_p"]:.4f}')
        axs[0].set_xlabel("x")
        axs[0].set_ylabel("y")
        axs[0].set_title("Power-law fit (log-log)")
        axs[0].legend()

        # Exponential plot
        y_pred_e = np.exp(res['intercept_e'] + res['slope_e'] * res['x_exp'])
        axs[1].semilogy(res['x_exp'], res['y_vals_exp'], 'o', label='Data')
        axs[1].semilogy(res['x_exp'], y_pred_e, '-', label=f'Fit: R²={res["r2_e"]:.4f}')
        axs[1].set_xlabel("x")
        axs[1].set_ylabel("y")
        axs[1].set_title("Exponential fit (semi-log)")
        axs[1].legend()

        plt.tight_layout(rect=[0, 0, 1, 0.95])

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            fig_path = os.path.join(save_dir, f"c_split_{res['split']+1}.pdf")
            plt.savefig(fig_path, dpi=300, transparent=True)
            plt.close(fig)
        else:
            plt.show()

    # Return DataFrame with fit results
    return pd.DataFrame(table_rows)


def save_latex_table(df, filename, caption=None, label=None, index=False):
    """
    Save a pandas DataFrame as a LaTeX table to a file.

    Parameters:
    - df: pandas DataFrame
    - filename: output .tex file name (e.g. "fit_results.tex")
    - caption: optional LaTeX caption
    - label: optional LaTeX label (e.g. "tab:fit-results")
    - index: whether to include the DataFrame index in the table
    """
    with open(filename, 'w') as f:
        f.write("\\begin{table}[ht]\n\\centering\n")
        latex = df.to_latex(index=index, float_format="%.4f")
        f.write(latex)
        if caption:
            f.write(f"\\caption{{{caption}}}\n")
        if label:
            f.write(f"\\label{{{label}}}\n")
        f.write("\\end{table}\n")

        
def get_kernel_files_splits_train_test(path, quantum=True, n_splits=4):
    kernel_files = os.listdir(path)
    if(quantum==True):
        kernel_files = [f for f in kernel_files if 'quantum' in f]
    else:
        kernel_files = [f for f in kernel_files if 'rbf' in f]
    
    kernel_files_splits_train = []
    kernel_files_splits_test = []
    n_splits = n_splits
    for i in range(n_splits):
        temp = [f for f in kernel_files if 'fold_'+str(i) in  f]
        temp_train = [f for f in temp if 'train' in  f]
        temp_test = [f for f in temp if 'test' in  f]
        kernel_files_splits_train.append(temp_train)
        kernel_files_splits_test.append(temp_test)
    kernel_files_splits_train = np.array(kernel_files_splits_train)
    kernel_files_splits_test = np.array(kernel_files_splits_test)
    kernel_files_splits_train.sort()
    kernel_files_splits_test.sort()
    return(kernel_files_splits_train, kernel_files_splits_test)

def get_train_kernels(path_2_train, m):
    Q_kernels_train = np.zeros((path_2_train.shape[0],path_2_train.shape[1], m, m))
    for split_id in range(Q_kernels_train.shape[0]):
        for n_id in range(Q_kernels_train.shape[1]):
            Q_kernels_train[split_id, n_id] = np.load(path_2_train[split_id, n_id])
    
    return(Q_kernels_train)

def get_independent_kernel_entries(k_arr):
    m = k_arr.shape[-1]
    ind = np.zeros((k_arr.shape[0], k_arr.shape[1],int(m*(m-1)/2)))
    for split_id in range(k_arr.shape[0]):
        for n_id in range(k_arr.shape[1]):
            temp_k = k_arr[split_id, n_id]
            ind[split_id, n_id] = temp_k[np.triu_indices(temp_k.shape[0], k=1)]
    return(ind)

def get_mean_kernel_value(ind):
    mu = np.mean(ind, axis=2)
    return(mu)

def get_std_kernel_value(ind):
    std = np.std(ind, axis=2)
    return(std)