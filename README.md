# Large-scale QSVM in remote sensing

TO DO

## Run scripts

`python -m venv .cutn-qsvm`

## Algorithm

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
