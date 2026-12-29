# ══════════════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset
import optuna
from optuna.pruners import MedianPruner
import time
import warnings
import os
import threading
from tqdm import tqdm
from scipy.stats import gaussian_kde

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.INFO)

# ── Reproducibility ───────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

ROOT = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(ROOT, "input")
os.chdir(ROOT)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 65)
print("  Optuna-GRU Source Term Inversion")
print("  Zhao et al., AIP Advances 16, 035301 (2026)")
print("=" * 65)
print(f"\n  Device : {DEVICE}")
print(f"  PyTorch: {torch.__version__}")
print(f"  Optuna : {optuna.__version__}\n")

#  ## Step 1 — Load Data


# ══════════════════════════════════════════════════════════════════
# STEP 1 — LOAD DATA
# ══════════════════════════════════════════════════════════════════

print("=" * 65)
print("[Step 1] Loading preprocessed data...")
print("=" * 65)

X_train_np = np.load(os.path.join(INPUT_DIR, 'X_train.npy')).astype(np.float32)  # (N, 3, 14)
y_train_np = np.load(os.path.join(INPUT_DIR, 'y_train.npy')).astype(np.float32)  # (N, 2)
X_test_np  = np.load(os.path.join(INPUT_DIR, 'X_test.npy' )).astype(np.float32)
y_test_np  = np.load(os.path.join(INPUT_DIR, 'y_test.npy' )).astype(np.float32)

print(f"  X_train : {X_train_np.shape}   y_train : {y_train_np.shape}")
print(f"  X_test  : {X_test_np.shape}    y_test  : {y_test_np.shape}")

# Convert to tensors
X_train_t = torch.from_numpy(X_train_np)
y_train_t = torch.from_numpy(y_train_np)
X_test_t  = torch.from_numpy(X_test_np)
y_test_t  = torch.from_numpy(y_test_np)

# Build group-safe splits so windows from the same simulation
# never appear in both train and validation subsets.
full_dataset = TensorDataset(X_train_t, y_train_t)
WINDOWS_PER_SIM = 20  # 24 steps with win_in=3 and win_out=2


def groups_to_sample_indices(group_ids, group_size):
    idx = []
    for gid in group_ids:
        start = int(gid) * group_size
        idx.extend(range(start, start + group_size))
    return idx


def split_groups(group_ids, val_ratio, seed):
    group_ids = np.array(group_ids, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(group_ids)
    n_val = int(round(val_ratio * len(group_ids)))
    n_val = min(max(n_val, 1), len(group_ids) - 1)
    val_groups = group_ids[:n_val]
    train_groups = group_ids[n_val:]
    return train_groups, val_groups


if len(full_dataset) % WINDOWS_PER_SIM != 0:
    raise ValueError(
        f"Dataset size {len(full_dataset)} is not divisible by WINDOWS_PER_SIM={WINDOWS_PER_SIM}."
    )

n_groups_total = len(full_dataset) // WINDOWS_PER_SIM
all_groups = np.arange(n_groups_total, dtype=np.int64)

# Use 12000 samples for Optuna (paper Step 2 in Section III C)
n_optuna_samples = min(12000, len(full_dataset))
n_optuna_groups = max(1, n_optuna_samples // WINDOWS_PER_SIM)
n_optuna = n_optuna_groups * WINDOWS_PER_SIM

rng_groups = np.random.default_rng(SEED)
shuffled_groups = all_groups.copy()
rng_groups.shuffle(shuffled_groups)
optuna_groups = shuffled_groups[:n_optuna_groups]

# 80/20 train/val split on the 12000
optuna_train_groups, optuna_val_groups = split_groups(optuna_groups, val_ratio=0.20, seed=SEED)
train_ds = Subset(full_dataset, groups_to_sample_indices(optuna_train_groups, WINDOWS_PER_SIM))
val_ds = Subset(full_dataset, groups_to_sample_indices(optuna_val_groups, WINDOWS_PER_SIM))
n_tr = len(train_ds)
n_val = len(val_ds)

# Full training set (all data, for final model training)
full_train_groups, full_val_groups = split_groups(all_groups, val_ratio=0.20, seed=SEED)
full_train_ds = Subset(full_dataset, groups_to_sample_indices(full_train_groups, WINDOWS_PER_SIM))
full_val_ds = Subset(full_dataset, groups_to_sample_indices(full_val_groups, WINDOWS_PER_SIM))
n_tr_full = len(full_train_ds)
n_val_full = len(full_val_ds)

print(f"\n  Optuna train  : {n_tr:,}  samples")
print(f"  Optuna val    : {n_val:,}  samples")
print(f"  Full train    : {n_tr_full:,}  samples")
print(f"  Full val      : {n_val_full:,}  samples")
print(f"  Test          : {len(X_test_t):,}  samples")
print(f"  Split mode    : group-safe ({WINDOWS_PER_SIM} windows/simulation)")

INPUT_SIZE  = X_train_np.shape[2]   # 14
SEQ_LEN     = X_train_np.shape[1]   # 3
OUTPUT_SIZE = y_train_np.shape[1]   # 2



#  ## Step 2 — Model Definitions


# ══════════════════════════════════════════════════════════════════
# STEP 2 — MODEL DEFINITIONS
# Paper Section III A, B, C
# ══════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("[Step 2] Defining model architectures...")
print("=" * 65)

# ── Optuna-GRU (primary model) ────────────────────────────────────

class OptGRU(nn.Module):
    """
    Stacked GRU with dropout, followed by fully connected output.
    Paper Figure 7 — Optuna-GRU model structure.

    Input  : (batch, seq_len=3, input_size=14)
    Output : (batch, output_size=2)
    """
    def __init__(self, input_size, hidden_size, num_layers,
                 dropout_rate, output_size=2):
        super().__init__()
        self.gru = nn.GRU(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout_rate if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc      = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, _ = self.gru(x)          # out: (batch, seq_len, hidden)
        out    = out[:, -1, :]        # take last time step h3(n)
        out    = self.dropout(out)
        return self.fc(out)           # (batch, 2)


# ── Optuna-LSTM ───────────────────────────────────────────────────

class OptLSTM(nn.Module):
    """Stacked LSTM baseline. Same architecture as GRU but with LSTM cells."""
    def __init__(self, input_size, hidden_size, num_layers,
                 dropout_rate, output_size=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout_rate if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc      = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out    = out[:, -1, :]
        out    = self.dropout(out)
        return self.fc(out)


# ── DFNN (Deep Feedforward Neural Network) ────────────────────────
# Paper: static model, 3D input flattened to 2D before feeding in

class DFNN(nn.Module):
    """
    Deep feedforward neural network baseline.
    Input is flattened from (batch,3,14) to (batch,42).
    Paper Section IV B: static models cannot capture temporal dynamics.
    """
    def __init__(self, input_flat, hidden_size, num_layers,
                 dropout_rate, output_size=2):
        super().__init__()
        layers = []
        in_dim = input_flat
        for _ in range(num_layers):
            layers += [nn.Linear(in_dim, hidden_size),
                       nn.ReLU(),
                       nn.Dropout(dropout_rate)]
            in_dim = hidden_size
        layers.append(nn.Linear(hidden_size, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # x: (batch, seq, feat) → flatten to (batch, seq*feat)
        x = x.reshape(x.size(0), -1)
        return self.net(x)


print("  GRU, LSTM, DFNN architectures defined.")



#  ## Step 3 — Training Utilities


# ══════════════════════════════════════════════════════════════════
# STEP 3 — TRAINING UTILITIES
# ══════════════════════════════════════════════════════════════════

def get_optimizer(name, model, lr):
    """Return optimizer by name — paper Table VI uses Adam/SGD/RMSprop."""
    name = name.lower()
    if   name == 'adam'    : return torch.optim.Adam(model.parameters(), lr=lr)
    elif name == 'sgd'     : return torch.optim.SGD(model.parameters(),  lr=lr, momentum=0.9)
    elif name == 'rmsprop' : return torch.optim.RMSprop(model.parameters(), lr=lr)
    else                   : raise ValueError(f"Unknown optimizer: {name}")


def train_one_epoch(model, loader, optimizer, criterion, device):
    """One epoch of training. Returns mean loss."""
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate model. Returns mean loss."""
    model.eval()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        pred   = model(xb)
        total_loss += criterion(pred, yb).item() * xb.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict_all(model, loader, device):
    """Return all predictions and targets as numpy arrays."""
    model.eval()
    preds_list, trues_list = [], []
    for xb, yb in loader:
        preds_list.append(model(xb.to(device)).cpu().numpy())
        trues_list.append(yb.numpy())
    return np.vstack(preds_list), np.vstack(trues_list)


def compute_metrics(y_true, y_pred):
    """
    Paper Section III D — five evaluation metrics.
    Both arrays shape (N,) — call per prediction step.
    """
    y_true = y_true.ravel()
    y_pred = y_pred.ravel() #ADDED BY ABDULLAH

    
    eps = 1e-10
    mae  = np.mean(np.abs(y_true - y_pred))
    mse  = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2   = 1.0 - ss_res / (ss_tot + eps)
    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}



def train_full_model(model, train_ds, val_ds, batch_size,
                     optimizer_name, lr, n_epochs, device,
                     desc="Training", patience_stop=20,
                     train_workers_override=None, val_workers_override=None):

    criterion = nn.MSELoss()
    is_cuda = device.type == 'cuda'
    train_workers = 2 if is_cuda else 0
    val_workers = 2 if is_cuda else 0
    if train_workers_override is not None:
        train_workers = max(0, int(train_workers_override))
    if val_workers_override is not None:
        val_workers = max(0, int(val_workers_override))
    train_dl  = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                           num_workers=train_workers, pin_memory=is_cuda,
                           persistent_workers=(train_workers > 0))
    val_dl    = DataLoader(val_ds,   batch_size=batch_size*2, shuffle=False,
                           num_workers=val_workers, pin_memory=is_cuda,
                           persistent_workers=(val_workers > 0))
    optimizer = get_optimizer(optimizer_name, model, lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, factor=0.5, patience=10)

    train_losses, val_losses = [], []
    best_val   = float('inf')
    best_state = None
    no_improve = 0
    t0         = time.time()

    for epoch in tqdm(range(n_epochs), desc=f"  {desc}", ncols=70):
        tl = train_one_epoch(model, train_dl, optimizer, criterion, device)
        vl = evaluate(model, val_dl, criterion, device)
        scheduler.step(vl)
        train_losses.append(tl)
        val_losses.append(vl)

        if vl < best_val:
            best_val   = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience_stop:
                tqdm.write(f"  Early stop at epoch {epoch+1} (best val={best_val:.6f})")
                break

    # Restore best weights before returning
    if best_state is not None:
        model.load_state_dict(best_state)

    return train_losses, val_losses, time.time() - t0

#  ## Step 4 — Optuna Hyperparameter Search


# ══════════════════════════════════════════════════════════════════
# STEP 4 — OPTUNA HYPERPARAMETER SEARCH  (T4 x2, threading-based)
# ══════════════════════════════════════════════════════════════════

import json
import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

print("\n" + "=" * 65)
print("[Step 4] Optuna hyperparameter search (50 trials)...")
print("         Paper Table IV search space — T4 x2 parallel")
print("=" * 65)

HP_SPACE = {
    'hidden_size'  : [32, 64, 128, 256],
    'num_layers'   : [1, 2, 3, 4],
    'batch_size'   : [16, 32, 64, 128],
    'learning_rate': (1e-5, 1e-2),
    'dropout_rate' : (0.00, 0.50),
    'optimizer'    : ['Adam', 'SGD', 'RMSprop'],
}

N_OPTUNA_TRIALS = 50
N_OPTUNA_EPOCHS = 100
PATIENCE_LR     = 10
N_GPUS          = torch.cuda.device_count()
N_CPUS          = os.cpu_count() or 1

# CPU tuning knobs (env-overridable).
# - CPU_THREADS_PER_TRIAL=1 is best for high worker parallelism in Optuna.
# - OPTUNA_WORKERS_OVERRIDE=0 means auto (no hard cap other than available CPUs).
# - FINAL_TRAIN_THREADS controls only Step 5 single-model training on CPU.
CPU_THREADS_PER_TRIAL   = max(1, int(os.getenv('CPU_THREADS_PER_TRIAL', '1')))
OPTUNA_WORKERS_OVERRIDE = int(os.getenv('OPTUNA_WORKERS_OVERRIDE', '0'))
FINAL_TRAIN_THREADS     = max(1, int(os.getenv('FINAL_TRAIN_THREADS', str(N_CPUS))))
# Step 5 CPU DataLoader workers: -1 means auto heuristic from FINAL_TRAIN_THREADS.
FINAL_DATALOADER_WORKERS = int(os.getenv('FINAL_DATALOADER_WORKERS', '-1'))

OUTPUT_DIR       = os.path.join(ROOT, "output")
DB_PATH          = os.path.join(OUTPUT_DIR, "gru_optuna.db")
TRIALS_JSON_PATH = os.path.join(OUTPUT_DIR, "all_trials.json")
BEST_JSON_PATH   = os.path.join(OUTPUT_DIR, "best_params.json")
storage_name     = f"sqlite:///{DB_PATH}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.backends.cudnn.benchmark = True

# ── Thread-safe file write lock ────────────────────────────────────
_json_lock = threading.Lock()                                      # ← NEW


def save_trial_json(trial, val_loss):
    record = {
        "trial_number" : trial.number,
        "val_loss"     : val_loss,
        "params"       : trial.params,
        "timestamp"    : time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_sec" : (trial.datetime_complete - trial.datetime_start).total_seconds()
                         if trial.datetime_complete else None,
    }
    with _json_lock:                                               # ← CHANGED: lock before file write
        with open(TRIALS_JSON_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")


def save_best_json(study):
    record = {
        "best_trial"   : study.best_trial.number,
        "best_val_loss": study.best_value,
        "best_params"  : study.best_params,
        "timestamp"    : time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with _json_lock:                                               # ← CHANGED: lock before file write
        with open(BEST_JSON_PATH, "w") as f:
            json.dump(record, f, indent=2)
    print(f"  ↳ best so far: trial #{study.best_trial.number}  "
          f"loss={study.best_value:.6f}  params={study.best_params}")


def trial_callback(study, trial):
    if trial.state == optuna.trial.TrialState.COMPLETE:
        save_trial_json(trial, trial.value)
        save_best_json(study)


def dataloader_settings(device):
    """Conservative, robust defaults for TensorDataset on HPC."""
    if device.type == 'cuda':
        return {
            'num_workers': 2,
            'pin_memory': True,
            'persistent_workers': True,
        }
    return {
        # For in-memory TensorDataset on CPU, multiprocessing dataloaders
        # often add overhead and contention; 0 is usually fastest/stablest.
        'num_workers': 0,
        'pin_memory': False,
        'persistent_workers': False,
    }


# ── Objective factory — closes over a fixed device ────────────────
def make_objective(device):                                        # ← NEW: factory pattern
    """Returns an objective function bound to a specific GPU device."""
    def objective(trial):
        hs  = trial.suggest_categorical('hidden_size',  HP_SPACE['hidden_size'])
        nl  = trial.suggest_categorical('num_layers',   HP_SPACE['num_layers'])
        bs  = trial.suggest_categorical('batch_size',   HP_SPACE['batch_size'])
        lr  = trial.suggest_float('learning_rate',
                                  HP_SPACE['learning_rate'][0],
                                  HP_SPACE['learning_rate'][1], log=True)
        dr  = trial.suggest_float('dropout_rate',
                                  HP_SPACE['dropout_rate'][0],
                                  HP_SPACE['dropout_rate'][1])
        opt = trial.suggest_categorical('optimizer', HP_SPACE['optimizer'])

        model     = OptGRU(INPUT_SIZE, hs, nl, dr).to(device)
        criterion = nn.MSELoss()
        optimizer = get_optimizer(opt, model, lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, factor=0.5, patience=PATIENCE_LR)

        dl_cfg = dataloader_settings(device)

        tr_dl = DataLoader(train_ds, batch_size=bs,   shuffle=True,
                   num_workers=dl_cfg['num_workers'],
                   pin_memory=dl_cfg['pin_memory'],
                   persistent_workers=dl_cfg['persistent_workers'])
        vl_dl = DataLoader(val_ds,   batch_size=bs*2, shuffle=False,
                   num_workers=dl_cfg['num_workers'],
                   pin_memory=dl_cfg['pin_memory'],
                   persistent_workers=dl_cfg['persistent_workers'])

        best_vl = float('inf')
        for epoch in range(N_OPTUNA_EPOCHS):
            train_one_epoch(model, tr_dl, optimizer, criterion, device)
            vl = evaluate(model, vl_dl, criterion, device)
            scheduler.step(vl)
            if vl < best_vl:
                best_vl = vl
            trial.report(vl, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
        return best_vl
    return objective


# ── Thread worker ─────────────────────────────────────────────────
def run_worker(gpu_id, n_trials, worker_rank):                     # ← CHANGED: threading, no spawn issues
    if gpu_id >= 0:
        device = torch.device(f"cuda:{gpu_id}")
        worker_name = f"GPU {gpu_id}"
    else:
        device = torch.device("cpu")
        worker_name = threading.current_thread().name

    print(f"  [{worker_name}] Starting {n_trials} trials on {device}")

    worker_seed = SEED + 1000 + worker_rank
    worker_study = optuna.load_study(
        study_name = "gru_optimization",
        storage    = storage_name,
        sampler    = optuna.samplers.TPESampler(seed=worker_seed),
    )
    worker_study.optimize(
        make_objective(device),                                    # ← bound to this GPU
        n_trials          = n_trials,
        callbacks         = [trial_callback],
        show_progress_bar = False,
        gc_after_trial    = True,
    )
    print(f"  [{worker_name}] Done.")


# ── Create / resume study ─────────────────────────────────────────
study = optuna.create_study(
    study_name     = "gru_optimization",
    storage        = storage_name,
    load_if_exists = True,
    direction      = "minimize",
    sampler        = optuna.samplers.TPESampler(seed=SEED),
    pruner         = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5),
    # Optional alternative (uncomment to try):
    # pruner       = optuna.pruners.HyperbandPruner(min_resource=5, max_resource=N_OPTUNA_EPOCHS, reduction_factor=3),
)

completed    = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
already_done = len(completed)
remaining    = max(0, N_OPTUNA_TRIALS - already_done)

print(f"  GPUs detected            : {N_GPUS}")
print(f"  CPUs detected            : {N_CPUS}")
print(f"  Trials already completed : {already_done}")
print(f"  Trials remaining         : {remaining}")

if remaining == 0:
    print("  All trials already done — loading best from DB.")
else:
    if N_GPUS > 0:
        n_workers = N_GPUS
        torch.set_num_threads(max(1, N_CPUS // n_workers))
        torch.set_num_interop_threads(1)
        worker_ids = list(range(N_GPUS))
    else:
        auto_workers = max(1, N_CPUS // max(1, CPU_THREADS_PER_TRIAL))
        n_workers = OPTUNA_WORKERS_OVERRIDE if OPTUNA_WORKERS_OVERRIDE > 0 else auto_workers
        n_workers = max(1, min(n_workers, remaining, N_CPUS))
        torch.set_num_threads(max(1, CPU_THREADS_PER_TRIAL))
        torch.set_num_interop_threads(1)
        worker_ids = [-1] * n_workers

    trials_per_worker = [remaining // n_workers] * n_workers
    for i in range(remaining % n_workers):
        trials_per_worker[i] += 1

    mode_name = "GPU" if N_GPUS > 0 else "CPU"
    print(f"  Execution mode           : {mode_name}")
    print(f"  Optuna workers           : {n_workers}")
    print(f"  Optuna trials            : {N_OPTUNA_TRIALS}")
    print(f"  Optuna epochs/trial      : {N_OPTUNA_EPOCHS}")
    print(f"  torch num threads        : {torch.get_num_threads()}")
    if N_GPUS == 0:
        print(f"  CPU threads/trial        : {CPU_THREADS_PER_TRIAL}")
    print(f"  final train threads      : {FINAL_TRAIN_THREADS}")
    print(f"  Trials per worker        : {trials_per_worker}")
    print("  Launching threads...\n")

    threads = []
    for idx in range(n_workers):
        if trials_per_worker[idx] == 0:
            continue
        t = threading.Thread(
            target = run_worker,
            args   = (worker_ids[idx], trials_per_worker[idx], idx),
            daemon = True,
            name   = f"CPU worker {idx+1}",
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    print("\n  All threads finished.")


# ── Results ───────────────────────────────────────────────────────
study = optuna.load_study(study_name="gru_optimization", storage=storage_name)
best          = study.best_params
best_val_loss = study.best_value

print(f"\n  Optuna search complete.")
print(f"  Best validation loss : {best_val_loss:.6f}")
print(f"\n  Best hyperparameters (Paper Table V):")
for k, v in best.items():
    print(f"    {k:<16}: {v}")

pd.DataFrame([
    {"Hyperparameter": "Hidden_size",    "Best_value": best["hidden_size"]},
    {"Hyperparameter": "Num_layers",     "Best_value": best["num_layers"]},
    {"Hyperparameter": "Batch_size",     "Best_value": best["batch_size"]},
    {"Hyperparameter": "Learning_rate",  "Best_value": f"{best['learning_rate']:.3e}"},
    {"Hyperparameter": "Dropout_rate",   "Best_value": f"{best['dropout_rate']:.5f}"},
    {"Hyperparameter": "Optimizer",      "Best_value": best["optimizer"]},
    {"Hyperparameter": "Validation_loss","Best_value": f"{best_val_loss:.7f}"},
]).to_csv(os.path.join(OUTPUT_DIR, "best_hyperparams.csv"), index=False)
print("\n  Saved -> best_hyperparams.csv, best_params.json, all_trials.json, gru_optuna.db")



#  ## Step 5 — Train Final Optuna-GRU

# ══════════════════════════════════════════════════════════════════
# STEP 5 — TRAIN OPTUNA-GRU (final model, 100 epochs, full data)
# Paper Section IV A
# ══════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("[Step 5] Training final Optuna-GRU model (100 epochs)...")
print("=" * 65)

# Optional manual override for Step 5:
# Uncomment and edit this block to reuse a fixed best config without rerunning Optuna.
# best = {
#     "hidden_size": 64,
#     "num_layers": 2,
#     "batch_size": 32,
#     "learning_rate": 0.009613232522461353,
#     "dropout_rate": 9.384348120067276e-05,
#     "optimizer": "Adam",
# }
# best_val_loss = 0.00015583650820190088

if DEVICE.type == 'cpu':
    torch.set_num_threads(min(N_CPUS, max(1, FINAL_TRAIN_THREADS)))
    torch.set_num_interop_threads(1)
    print(f"  CPU threads for Step 5   : {torch.get_num_threads()}")

# Step 5 DataLoader workers on CPU.
# For in-memory TensorDataset, too many workers can hurt; use a moderate default.
final_train_workers = 2 if DEVICE.type == 'cuda' else 0
final_val_workers = 2 if DEVICE.type == 'cuda' else 0
if DEVICE.type == 'cpu':
    if FINAL_DATALOADER_WORKERS >= 0:
        final_train_workers = min(FINAL_DATALOADER_WORKERS, N_CPUS)
    else:
        # Auto heuristic: scale gently with training threads.
        final_train_workers = min(8, max(0, torch.get_num_threads() // 4))
    final_val_workers = min(final_train_workers, 2)
    print(f"  Step 5 train loader workers: {final_train_workers}")
    print(f"  Step 5 val loader workers  : {final_val_workers}")

optgru_model = OptGRU(
    INPUT_SIZE,
    best['hidden_size'],
    best['num_layers'],
    best['dropout_rate']
).to(DEVICE)

tl_optgru, vl_optgru, time_optgru = train_full_model(
    optgru_model, full_train_ds, full_val_ds,
    batch_size     = best['batch_size'],
    optimizer_name = best['optimizer'],
    lr             = best['learning_rate'],
    n_epochs       = 100,
    device         = DEVICE,
    desc           = "Optuna-GRU",
    train_workers_override = final_train_workers,
    val_workers_override   = final_val_workers,
)

torch.save(optgru_model.state_dict(), 'gru_weights.pth')
print(f"\n  Training time : {time_optgru:.2f} s  "
      f"(paper reports 510.70 s)")
print(f"  Saved -> gru_weights.pth")

# Inference time measurement (paper: < 1 ms)
test_dl_timed = DataLoader(
    TensorDataset(X_test_t, y_test_t),
    batch_size=best['batch_size'], shuffle=False
)
inf_times = []
optgru_model.eval()
with torch.no_grad():
    for xb, _ in test_dl_timed:
        t0 = time.perf_counter()
        _ = optgru_model(xb.to(DEVICE))
        inf_times.append((time.perf_counter() - t0) * 1000)  # ms

print(f"  Inference time: max={max(inf_times):.4f} ms  "
      f"mean={np.mean(inf_times):.4f} ms  "
      f"(paper: max < 1 ms)")



print("Best parameters being used:")
print(f"  hidden_size  : {best['hidden_size']}")
print(f"  num_layers   : {best['num_layers']}")
print(f"  batch_size   : {best['batch_size']}")
print(f"  learning_rate: {best['learning_rate']:.6e}")
print(f"  dropout_rate : {best['dropout_rate']:.6f}")
print(f"  optimizer    : {best['optimizer']}")
print(f"  val_loss     : {best_val_loss:.6f}")