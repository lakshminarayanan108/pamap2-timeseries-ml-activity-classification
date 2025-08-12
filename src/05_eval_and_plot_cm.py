# src/05_eval_and_plot_cm.py
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt


# -------- Model (must match 04_train_lstm.py) --------
class LSTMHAR(nn.Module):
    def __init__(self, input_size, hidden=128, layers=2, dropout=0.4, num_classes=12):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)          # (B, T, H)
        return self.head(out[:, -1, :])  # (B, num_classes)


# -------- Data helpers --------
def load_npz(npz_path: Path):
    d = np.load(npz_path, allow_pickle=True)
    X, y = d["X"], d["y"]
    # Optional mapping saved by windowing (original_label -> reindexed)
    inv_map = {}
    if "label_reindex" in d and d["label_reindex"].size > 0:
        pairs = dict(d["label_reindex"].tolist())       # orig -> idx
        inv_map = {v: k for k, v in pairs.items()}      # idx -> orig
    return X, y, inv_map


# PAMAP2 activity names (subset we kept)
PAMAP2_NAMES = {
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "Nordic walking",
    12: "ascending stairs",
    13: "descending stairs",
    16: "vacuum cleaning",
    17: "ironing",
    24: "rope jumping",
}

def labels_to_names(model_indices, idx_to_orig):
    names = []
    for idx in model_indices:
        orig = idx_to_orig.get(idx, idx)
        names.append(PAMAP2_NAMES.get(orig, str(orig)))
    return names


# -------- Scaling + inference --------
def apply_saved_scaler(X, mean, scale):
    """
    X: (N, T, C); mean/scale: (C,)
    Applies the StandardScaler stats saved at training time.
    """
    if mean is None or scale is None:
        return X
    N, T, C = X.shape
    X2 = X.reshape(N * T, C)
    scale_safe = np.where(scale == 0, 1.0, scale)
    X2 = (X2 - mean) / scale_safe
    return X2.reshape(N, T, C)

@torch.no_grad()
def predict(model, X, device):
    model.eval()
    X = torch.from_numpy(X.astype(np.float32)).to(device)
    logits = model(X)
    return logits.argmax(1).cpu().numpy()


# -------- Plotting --------
def plot_cm(cm, class_names, title, out_png, normalize=False):
    fig, ax = plt.subplots(figsize=(10, 8))
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
        cm_disp = cm / row_sums
        im = ax.imshow(cm_disp, aspect="auto")
        text_vals, fmt, cbar_label = cm_disp, ".2f", "Row-normalized proportion"
    else:
        im = ax.imshow(cm, aspect="auto")
        text_vals, fmt, cbar_label = cm, "d", "Count"

    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(class_names)), labels=class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), labels=class_names)

    # annotate
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = text_vals[i, j]
            color = "white" if im.norm(val) > 0.5 else "black"
            ax.text(j, i, format(val, fmt), ha="center", va="center", fontsize=8, color=color)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=600)  # hi-res for README
    plt.close(fig)


# -------- Main --------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint (contains scaler stats & model dims)
    ckpt = torch.load(Path(args.ckpt), map_location=device)
    input_size = int(ckpt["input_size"])
    num_classes = int(ckpt["num_classes"])
    scaler_mean = ckpt.get("scaler_mean", None)
    scaler_scale = ckpt.get("scaler_scale", None)

    # Load test set
    Xte, yte, idx_to_orig = load_npz(Path(args.test_npz))
    class_names = labels_to_names(list(range(num_classes)), idx_to_orig)

    # Apply training scaler to test windows
    Xte = apply_saved_scaler(Xte, scaler_mean, scaler_scale)

    # Build model & load weights
    model = LSTMHAR(input_size=input_size,
                    hidden=args.hidden, layers=args.layers,
                    dropout=args.dropout, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model"])

    # Predict and compute confusion matrices
    ypred = predict(model, Xte, device)
    cm = confusion_matrix(yte, ypred, labels=list(range(num_classes)))

    out_dir = Path(args.out_dir)
    plot_cm(cm, class_names, "Confusion Matrix (counts)", out_dir / "cm_counts.png", normalize=False)
    plot_cm(cm, class_names, "Confusion Matrix (row-normalized)", out_dir / "cm_normalized.png", normalize=True)

    # Save raw arrays too
    np.save(out_dir / "cm_counts.npy", cm)
    print(f"Saved figures to: {out_dir/'cm_counts.png'} and {out_dir/'cm_normalized.png'}")
    print("Class order used:", class_names)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="models/lstm_best.pt")
    ap.add_argument("--test_npz", type=str, default="data/processed/cache/test_windows_fs50_w400_s200.npz")
    ap.add_argument("--out_dir", type=str, default="reports/figures")
    # Must match training config
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.4)
    args = ap.parse_args()
    main(args)

