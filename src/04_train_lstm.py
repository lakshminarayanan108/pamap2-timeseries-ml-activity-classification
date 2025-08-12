# src/04_train_lstm.py
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix


# ----------------------------- Data -----------------------------

class WindowsDataset(Dataset):
    """
    X: (N, T, C), y: (N,)
    Scales features channel-wise using a provided StandardScaler
    (fit on training data only).
    """
    def __init__(self, X, y, scaler=None, fit_scaler=False):
        self.y = torch.from_numpy(y.astype(np.int64))
        N, T, C = X.shape
        X2d = X.reshape(N * T, C)

        if scaler is None:
            scaler = StandardScaler(with_mean=True, with_std=True)

        if fit_scaler:
            scaler.fit(X2d)

        Xz = scaler.transform(X2d).reshape(N, T, C)
        self.X = torch.from_numpy(Xz.astype(np.float32))
        self.scaler = scaler

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def load_npz(path: Path):
    d = np.load(path, allow_pickle=True)
    X = d["X"]
    y = d["y"]
    feat_cols = list(d["feat_cols"])
    fs = int(d["fs"][0])
    return X, y, feat_cols, fs


def class_weights(y):
    classes, counts = np.unique(y, return_counts=True)
    w = counts.sum() / (counts.astype(np.float32) + 1e-9)
    w = w / w.mean()  # normalize
    # expand to full class range
    maxcls = int(classes.max()) if classes.size else -1
    weights = np.ones(maxcls + 1, dtype=np.float32)
    weights[classes] = w
    return torch.tensor(weights, dtype=torch.float32)


# ----------------------------- Model -----------------------------

class LSTMHAR(nn.Module):
    def __init__(self, input_size, hidden=128, layers=2, dropout=0.4, num_classes=25):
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
        # x: (B, T, C)
        out, _ = self.lstm(x)      # (B, T, H)
        h_last = out[:, -1, :]     # last timestep
        return self.head(h_last)


# ----------------------------- Train / Eval -----------------------------

def train_epoch(model, loader, optim, device, criterion, max_grad_norm=1.0):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optim.zero_grad(set_to_none=True)
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optim.step()

        loss_sum += loss.item() * X.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += X.size(0)

    return (loss_sum / total) if total else 0.0, (correct / total) if total else 0.0


@torch.no_grad()
def eval_epoch(model, loader, device, criterion):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    preds_all, y_all = [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss = criterion(logits, y)
        loss_sum += loss.item() * X.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += X.size(0)
        preds_all.append(preds.detach().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())

    preds_all = np.concatenate(preds_all) if preds_all else np.array([])
    y_all = np.concatenate(y_all) if y_all else np.array([])
    return ((loss_sum / total) if total else 0.0,
            (correct / total) if total else 0.0,
            preds_all, y_all)


# ----------------------------- Main -----------------------------

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # infer filenames from fs/win_len/stride
    train_path = Path(args.cache_dir) / f"train_windows_fs{args.fs}_w{args.win_len}_s{args.stride}.npz"
    val_path   = Path(args.cache_dir) / f"val_windows_fs{args.fs}_w{args.win_len}_s{args.stride}.npz"
    test_path  = Path(args.cache_dir) / f"test_windows_fs{args.fs}_w{args.win_len}_s{args.stride}.npz"

    Xtr, ytr, feat_cols, fs = load_npz(train_path)
    Xva, yva, _, _ = load_npz(val_path)
    Xte, yte, _, _ = load_npz(test_path)

    input_size = Xtr.shape[-1]
    num_classes = int(max(
        ytr.max(initial=0),
        yva.max(initial=0),
        yte.max(initial=0)
    )) + 1

    # datasets (fit scaler on train only)
    train_ds = WindowsDataset(Xtr, ytr, scaler=None, fit_scaler=True)
    scaler = train_ds.scaler
    val_ds  = WindowsDataset(Xva, yva, scaler=scaler, fit_scaler=False)
    test_ds = WindowsDataset(Xte, yte, scaler=scaler, fit_scaler=False)

    # loaders
    if args.balanced:
        # build per-sample weights from inverse class frequency
        classes, counts = np.unique(ytr, return_counts=True)
        inv = 1.0 / (counts.astype(np.float32) + 1e-9)
        sample_weight = inv[ytr]
        sampler = WeightedRandomSampler(sample_weight, num_samples=len(sample_weight), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                  num_workers=2, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=2, pin_memory=True)

    val_loader   = DataLoader(val_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    # model + loss + opt
    model = LSTMHAR(input_size=input_size, hidden=args.hidden, layers=args.layers,
                    dropout=args.dropout, num_classes=num_classes).to(device)

    weights = class_weights(ytr).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, factor=0.5, patience=3, verbose=False)

    # train
    best_val_acc = -1.0
    ckpt_path = Path(args.out_dir) / "lstm_best.pt"

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optim, device, criterion, max_grad_norm=1.0)
        va_loss, va_acc, _, _ = eval_epoch(model, val_loader, device, criterion)
        scheduler.step(va_loss)
        print(f"Epoch {epoch:03d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.3f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({
                "model": model.state_dict(),
                "scaler_mean": scaler.mean_,
                "scaler_scale": scaler.scale_,
                "feat_cols": feat_cols,
                "input_size": input_size,
                "num_classes": num_classes
            }, ckpt_path)

    # test with best
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    te_loss, te_acc, preds, ytrue = eval_epoch(model, test_loader, device, criterion)

    print(f"\nTEST  | loss {te_loss:.4f} acc {te_acc:.3f}")
    # sklearn may warn for classes with no predictions; set zero_division=0
    print(classification_report(ytrue, preds, digits=3, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(ytrue, preds))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="data/processed/cache")
    ap.add_argument("--out_dir", type=str, default="models")

    # these must match how NPZ filenames were created in 03_make_windows.py
    ap.add_argument("--fs", type=int, default=50)
    ap.add_argument("--win_len", type=int, default=400)
    ap.add_argument("--stride", type=int, default=200)

    # model / training
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--balanced", action="store_true", help="Use class-balanced sampling for train loader")
    ap.add_argument("--epochs", type=int, default=25)

    args = ap.parse_args()
    main(args)

