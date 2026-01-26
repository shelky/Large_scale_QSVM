# Large-scale QSVM in remote sensing
Code and data accompanying the paper  
**“Large-Scale Quantum Kernels for Hyperspectral Data Classification”**  
(Amer Delilbasic et al., 2025)

## Kernel implementation

* `classical_experiment.py`: classical kernel.
* `quantum_experiment.py`: quantum kernel.

## Experiment scripts

Script names are in the format `run_DATASET_EXPERIMENT.py`:
* `DATASET` = \[`indian`, `methane`\]
* `EXPERIMENT` = \[`no_bandwidth`, `bandwidth`, `bandwidth_full_features`\]

Experiments performed are:

* `no_bandwidth`: no bandwidth-based data scaling, feature selection.
* `bandwidth`: bandwidth-based data scaling, feature selection.
* `bandwidth_full_features`: bandwidth-based data scaling, full features.

## Results

Dedicated folder for each experiment.

Each folder contains:
* `figures`: relevant plots.
* `results`: computed results for each dataset (`indian`, `methane`), pretty self-explanatory. 
    - `dim_Xt_Xv_Y` indicates results for number of training, validation, test samples = \[Xt, Xv, Y\].
    - `n_N` indicates results for selected number of features N.

## State-of-the-Art comparison

Directory `SoTA_analysis`:
* `evaluate_model.py`: tools for evaluating models.
* `prepare_indian_sota.py`: prepare Indian Pines data.
* `prepare_methane_sota.py`: prepare Methane Detection data.
* `run_sota_indian.ipynb`: run and produce results for SotA comparison on Indian Pines data. Produces data for Table II.
* `run_sota_methane.ipynb`: run and produce results for SotA comparison on Methane Detection data. Produces data for Table IV.

## Analysis

* `analysis_indian.ipynb`: analysis notebook for Indian Pines dataset. Produces Figs. 3-7.
* `analysis_methane.ipynb`: analysis notebook for Metahne detection dataset. Produces Figs. 9-13.

## Algorithm

To update.

```mermaid
graph TD;
    A[Indian Pines data]-->B["<u>Prepare data:</u>
    a. Take 2 selected classes
    b. k-fold split
    c. Order features (decreasing variance)
    d. Standardize data"];
    B-->C["<u>For first n features:</u>"
    Perform classification for all folds];
    C-->D["Export kernel matrices"]
    C-->E["Export confusion matrices"]
```
