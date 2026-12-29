"""Score the saved Optuna-GRU weights on the held-out test arrays."""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(ROOT, "input")
OUTPUT_DIR = os.path.join(ROOT, "output")
WEIGHTS = os.path.join(ROOT, "gru_weights.pth")
BEST_PARAMS = os.path.join(OUTPUT_DIR, "best_params.json")
NORM_PARAMS = os.path.join(OUTPUT_DIR, "norm_params.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class OptGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout_rate, output_size=2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        return self.fc(out)


def compute_metrics(y_true, y_pred):
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()
    eps = 1e-10
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + eps)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def main():
    best = pd.read_json(BEST_PARAMS, typ="series")["best_params"]
    norm = pd.read_csv(NORM_PARAMS).set_index("feature")
    q_min = float(norm.loc["Q", "min"])
    q_max = float(norm.loc["Q", "max"])

    x_test = torch.from_numpy(np.load(os.path.join(INPUT_DIR, "X_test.npy")).astype(np.float32))
    y_test = torch.from_numpy(np.load(os.path.join(INPUT_DIR, "y_test.npy")).astype(np.float32))

    model = OptGRU(14, int(best["hidden_size"]), int(best["num_layers"]), float(best["dropout_rate"])).to(DEVICE)
    try:
        state = torch.load(WEIGHTS, map_location=DEVICE, weights_only=True)
    except TypeError:
        state = torch.load(WEIGHTS, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    loader = DataLoader(TensorDataset(x_test, y_test), batch_size=256, shuffle=False)
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.append(model(xb.to(DEVICE)).cpu().numpy())
            trues.append(yb.numpy())
    preds = np.vstack(preds)
    trues = np.vstack(trues)

    print(f"Device: {DEVICE}")
    print(f"Weights: {WEIGHTS}")
    print(f"{'Step':<6} {'MAE_norm':>10} {'RMSE_norm':>10} {'R2':>8} {'MAPE_real':>10}")
    for i, step in enumerate(["t+1", "t+2"]):
        m_norm = compute_metrics(trues[:, i], preds[:, i])
        pred_real = np.clip(preds[:, i], 0, None) * (q_max - q_min) + q_min
        true_real = trues[:, i] * (q_max - q_min) + q_min
        m_real = compute_metrics(true_real, pred_real)
        print(
            f"{step:<6} {m_norm['MAE']:10.6f} {m_norm['RMSE']:10.6f} "
            f"{m_norm['R2']:8.4f} {m_real['MAPE']:9.2f}%"
        )


if __name__ == "__main__":
    main()
