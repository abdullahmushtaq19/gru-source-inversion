# Optuna-GRU source term inversion

This repo reproduces the workflow in Zhao et al., *Source term inversion of nuclear accidents based on the Optuna–GRU model*, AIP Advances **16**, 035301 (2026). [doi:10.1063/5.0303741](https://doi.org/10.1063/5.0303741)

The task is inverse: given three consecutive time steps of weather and monitor readings, predict the radioactive release rate `Q` at the next two steps.

The data are simulated with an enhanced Gaussian plume model (GPM+). They are not measurements from a real accident.

## Result

Saved Optuna-GRU test scores:

| Step | MAE (normalized) | RMSE (normalized) | R² | MAPE (original Q) |
|---|---|---|---|---|
| t+1 | 0.002314 | 0.029576 | 0.9848 | 1.66% |
| t+2 | 0.002631 | 0.016335 | 0.9951 | 1.89% |

`python evaluate.py` reprints this table from `gru_weights.pth`.

The paper reports MAPE 11.95% and R² 0.9705 at t+1, and R² 0.9344 at t+2. The numbers above are from this reproduction, on the arrays in `input/`.

Best hyperparameters from the Optuna search (`output/best_params.json`):

| Parameter | Value |
|---|---|
| hidden size | 64 |
| layers | 2 |
| batch size | 32 |
| learning rate | 0.009613 |
| dropout | 9.38e-5 |
| optimizer | Adam |
| validation loss | 0.000156 |

## Data

`dataset-creation.ipynb` builds the GPM+ tables.

- 16,000 simulations, 24 time steps each
- Files 1–3: 12,000 training simulations
- File 4: 4,000 test simulations
- Train and test simulation IDs do not overlap

Each row has stability class A–F, precipitation, release height, wind speed, release rate `Q`, and concentrations at 1, 2, 5, 7, and 10 km.

Preprocessing, matching the paper:

1. One-hot encode stability, which gives 14 input features.
2. Min-max normalize with training min/max only.
3. Sliding window: 3 input steps, 2 future `Q` values.

That produces:

| Array | Shape |
|---|---|
| `input/X_train.npy` | `(240000, 3, 14)` |
| `input/y_train.npy` | `(240000, 2)` |
| `input/X_test.npy` | `(80000, 3, 14)` |
| `input/y_test.npy` | `(80000, 2)` |

`leakage_audit.py` rebuilds those arrays from the CSVs and checks temporal order, split overlap, and train-only scaling.

## Model

The network is a stacked GRU. It reads `(batch, 3, 14)`, keeps the last hidden state, applies dropout, and outputs two values: `Q` at t+1 and t+2.

Optuna searches hidden size, layer count, batch size, learning rate, dropout, and optimizer for 50 trials. Each trial trains up to 100 epochs with median pruning. The final model then trains on the full training set with the best trial.

`optuna_gru.ipynb` also contains the paper baselines: GRU, Optuna-LSTM, DFNN, and Optuna-DFNN, plus the figure code.

## Layout

```
dataset-creation.ipynb          GPM+ simulation and preprocessing
optuna_gru.ipynb                search, training, evaluation, figures
search_hyperparameters.py       Optuna search, then final training
train_gru.py                    final training with the saved best trial
evaluate.py                     score gru_weights.pth on the test arrays
leakage_audit.py                rebuild arrays and check for leakage
search_hyperparameters_cpu.slurm
gru_weights.pth                 trained Optuna-GRU weights
input/                          CSVs and .npy arrays
output/                         metrics, predictions, Optuna logs
```

## Setup

Python 3.10 or newer. A GPU is optional.

**Windows (PowerShell)**

```
py -3 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS and Linux**

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Score the saved weights:

```
python evaluate.py
```

Check that the arrays match the CSVs:

```
python leakage_audit.py
```

Retrain with the saved best hyperparameters:

```
python train_gru.py
```

Run a new Optuna search, then train:

```
python search_hyperparameters.py
```

On a Slurm CPU node:

```
sbatch search_hyperparameters_cpu.slurm
```

The notebooks should be opened from this folder so `input/` and `output/` resolve.

## Citation

Zhao, C., Li, S., Cai, X., Huo, Y., and Wang, F. Source term inversion of nuclear accidents based on the Optuna–GRU model. *AIP Advances* 16, 035301 (2026).
