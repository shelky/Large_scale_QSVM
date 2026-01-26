# Large-scale QSVM in remote sensing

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
