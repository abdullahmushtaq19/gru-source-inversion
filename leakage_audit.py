import os
import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
inp = os.path.join(root, "input")
out = os.path.join(root, "output")

X_train = np.load(os.path.join(inp, "X_train.npy"))
y_train = np.load(os.path.join(inp, "y_train.npy"))
X_test = np.load(os.path.join(inp, "X_test.npy"))
y_test = np.load(os.path.join(inp, "y_test.npy"))

f1 = pd.read_csv(os.path.join(inp, "gpm_file1.csv"))
f2 = pd.read_csv(os.path.join(inp, "gpm_file2.csv"))
f3 = pd.read_csv(os.path.join(inp, "gpm_file3.csv"))
f4 = pd.read_csv(os.path.join(inp, "gpm_file4_test.csv"))

train_raw = pd.concat([f1, f2, f3], ignore_index=True)
test_raw = f4.copy()
all_raw = pd.concat([train_raw, test_raw], ignore_index=True)

print("=== SHAPES ===")
print("X_train", X_train.shape, "y_train", y_train.shape)
print("X_test ", X_test.shape, "y_test ", y_test.shape)

STABILITY_CLASSES = ["A", "B", "C", "D", "E", "F"]


def one_hot_encode_stability(df):
    df = df.copy()
    for cls in STABILITY_CLASSES:
        df[f"stab_{cls}"] = (df["stability"] == cls).astype(int)
    return df.drop(columns=["stability"])


def minmax_normalize(df, feature_cols):
    df_norm = df.copy()
    norm_params = {}
    for col in feature_cols:
        lo, hi = df[col].min(), df[col].max()
        norm_params[col] = (lo, hi)
        denom = hi - lo
        df_norm[col] = 0.0 if denom < 1e-12 else (df[col] - lo) / denom
    return df_norm, norm_params


def sliding_window_with_indices(
    df,
    feature_cols,
    label_col="Q",
    group_col="global_sim_id",
    time_col="time_step",
    win_in=3,
    win_out=2,
    strict=True,
):
    X_list, y_list = [], []
    idx_meta = []

    for gid, grp in df.groupby(group_col, sort=False):
        grp = grp.sort_values(time_col).reset_index(drop=True)

        if strict:
            if grp[time_col].duplicated().any():
                raise ValueError(f"duplicate time_step in gid={gid}")
            expected = np.arange(int(grp[time_col].iloc[0]), int(grp[time_col].iloc[0]) + len(grp))
            if not np.array_equal(grp[time_col].to_numpy(), expected):
                raise ValueError(f"non-consecutive time_step in gid={gid}")

        feat = grp[feature_cols].to_numpy()
        labs = grp[label_col].to_numpy()
        tvals = grp[time_col].to_numpy()
        n = len(grp)
        if n < win_in + win_out:
            continue

        for t in range(win_in - 1, n - win_out):
            X_list.append(feat[t - win_in + 1 : t + 1])
            y_list.append(labs[t + 1 : t + 1 + win_out])
            idx_meta.append((
                int(gid),
                tvals[t - win_in + 1 : t + 1].copy(),
                tvals[t + 1 : t + 1 + win_out].copy(),
            ))

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32), idx_meta


train_enc = one_hot_encode_stability(train_raw)
test_enc = one_hot_encode_stability(test_raw)
feature_cols = [f"stab_{c}" for c in STABILITY_CLASSES] + ["precipitation", "height", "wind"] + [
    "M1_1km",
    "M2_2km",
    "M3_5km",
    "M4_7km",
    "M5_10km",
]

train_norm, train_norm_params = minmax_normalize(train_enc, feature_cols + ["Q"])
test_norm = test_enc.copy()
for col in feature_cols + ["Q"]:
    lo, hi = train_norm_params[col]
    denom = hi - lo
    test_norm[col] = 0.0 if denom < 1e-12 else (test_enc[col] - lo) / denom

X_train_re, y_train_re, meta_train = sliding_window_with_indices(train_norm, feature_cols)
X_test_re, y_test_re, meta_test = sliding_window_with_indices(test_norm, feature_cols)

print("\n=== REPRODUCIBILITY CHECK ===")
print("X_train exact match:", X_train_re.shape == X_train.shape and np.array_equal(X_train_re, X_train))
print("y_train exact match:", y_train_re.shape == y_train.shape and np.array_equal(y_train_re, y_train))
print("X_test exact match :", X_test_re.shape == X_test.shape and np.array_equal(X_test_re, X_test))
print("y_test exact match :", y_test_re.shape == y_test.shape and np.array_equal(y_test_re, y_test))

viol_train = sum(1 for _, x_idx, y_idx in meta_train if x_idx.max() >= y_idx.min())
viol_test = sum(1 for _, x_idx, y_idx in meta_test if x_idx.max() >= y_idx.min())

print("\n=== TEMPORAL ORDER CHECK ===")
print("violations in train:", viol_train)
print("violations in test :", viol_test)

print("\nFirst 5 windows (X indices -> y indices):")
for j, (_, x_idx, y_idx) in enumerate(meta_train[:5]):
    print(f"{j}: {x_idx.tolist()} -> {y_idx.tolist()}")

train_gid = set(train_raw["global_sim_id"].unique())
test_gid = set(test_raw["global_sim_id"].unique())
overlap_gid = train_gid.intersection(test_gid)

train_pairs = set(zip(train_raw["global_sim_id"].to_numpy(), train_raw["time_step"].to_numpy()))
test_pairs = set(zip(test_raw["global_sim_id"].to_numpy(), test_raw["time_step"].to_numpy()))
overlap_pairs = train_pairs.intersection(test_pairs)

print("\n=== SPLIT INTEGRITY ===")
print("global_sim_id overlap:", len(overlap_gid))
print("(global_sim_id, time_step) overlap:", len(overlap_pairs))

all_enc = one_hot_encode_stability(all_raw)
full_norm_params = {col: (all_enc[col].min(), all_enc[col].max()) for col in (feature_cols + ["Q"])}

same_cols = []
diff_cols = []
for col in feature_cols + ["Q"]:
    if train_norm_params[col] == full_norm_params[col]:
        same_cols.append(col)
    else:
        diff_cols.append(col)

print("\n=== SCALING LEAKAGE CHECK (train-fit vs full-fit params) ===")
print("columns where train min/max == full min/max:", len(same_cols))
print("columns where train min/max differs from full:", len(diff_cols))
print("different columns:", diff_cols)

norm_path_candidates = [
    os.path.join(root, "norm_params.csv"),
    os.path.join(out, "norm_params.csv"),
    os.path.join(inp, "norm_params.csv"),
]
found_norm = next((p for p in norm_path_candidates if os.path.exists(p)), None)

if found_norm is not None:
    npdf = pd.read_csv(found_norm)
    bad = []
    for _, r in npdf.iterrows():
        col = r["feature"]
        if col in train_norm_params:
            lo, hi = train_norm_params[col]
            if not (np.isclose(lo, r["min"]) and np.isclose(hi, r["max"])):
                bad.append(col)
    print("saved norm_params file:", found_norm)
    print("saved params mismatch count vs train-only recompute:", len(bad))
else:
    print("No norm_params.csv found to compare")

print("\n=== FEATURE LIST CHECK ===")
print("Is target Q inside feature_cols?", "Q" in feature_cols)

proxy = X_train[:, -1, feature_cols.index("M1_1km")]
mae_proxy_h1 = np.mean(np.abs(proxy - y_train[:, 0]))
mae_proxy_h2 = np.mean(np.abs(proxy - y_train[:, 1]))
print("\n=== DUMMY BASELINE SANITY ===")
print("MAE(proxy M1_1km_last -> y_h1):", float(mae_proxy_h1))
print("MAE(proxy M1_1km_last -> y_h2):", float(mae_proxy_h2))

full_count = 0
split_train = 0
split_val = 0
for t in range(2, 22):
    x_idx = np.array([t - 2, t - 1, t])
    y_idx = np.array([t + 1, t + 2])
    full_count += 1
    if x_idx.max() <= 16 and y_idx.min() <= 16:
        split_train += 1
    if x_idx.min() >= 19 and y_idx.min() >= 19:
        split_val += 1

print("\n=== TEMPORAL GAP SPLIT FEASIBILITY ===")
print("windows per simulation (full):", full_count)
print("windows/train per simulation with gap scheme:", split_train)
print("windows/val per simulation with gap scheme  :", split_val)
