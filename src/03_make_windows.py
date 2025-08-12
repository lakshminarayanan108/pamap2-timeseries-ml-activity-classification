import argparse
from pathlib import Path
import re
from collections import Counter
import numpy as np
import pandas as pd

# keep acc16g + gyro by default
KEEP_SUBSTR = [
    "acc_x16","acc_y16","acc_z16",
    "gyro_x","gyro_y","gyro_z",
]

def select_feature_cols(df: pd.DataFrame):
    cols = [c for c in df.columns if c not in ("timestamp","activity_id")]
    keep = [c for c in cols if any(k in c for k in KEEP_SUBSTR)]
    return keep

def parse_subject_id(fp: Path):
    m = re.search(r"subject(\d{3})", fp.name)
    return int(m.group(1)) if m else None

def windows_from_df(df: pd.DataFrame, feat_cols, win_len, stride, keep_set, excl_set,
                    min_majority_frac=0.0, reindex_map=None):
    X, y = [], []
    # filter by allowed labels
    labels = df["activity_id"].astype("Int64")
    mask = labels.notna()
    if keep_set is not None:
        mask &= labels.isin(list(keep_set))
    if excl_set:
        mask &= ~labels.isin(list(excl_set))
    df = df.loc[mask, ["timestamp","activity_id"] + feat_cols].reset_index(drop=True)

    values = df[feat_cols].to_numpy()     # (N, C)
    labs    = df["activity_id"].to_numpy()
    N = len(df)
    for start in range(0, N - win_len + 1, stride):
        end = start + win_len
        block = values[start:end]         # (T, C)
        if np.isnan(block).any():
            continue                      # drop windows with any NaN
        win_labels = labs[start:end]
        # majority vote
        lab, cnt = Counter(win_labels).most_common(1)[0]
        if min_majority_frac > 0:
            if cnt / win_len < min_majority_frac:
                continue
        if reindex_map is not None:
            lab = reindex_map[int(lab)]
        X.append(block)
        y.append(int(lab))
    if len(X) == 0:
        return np.empty((0, win_len, len(feat_cols))), np.empty((0,), dtype=int)
    return np.stack(X), np.array(y, dtype=int)

def main(in_dir, out_dir, train_subjects, val_subjects, test_subjects,
         win_sec, fs, stride_frac, keep_labels, exclude_labels,
         reindex_labels, min_majority_frac):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("subject*.csv*"))
    if not files:
        files = sorted(in_dir.glob("*.csv*"))
    assert files, f"No processed CSVs found in {in_dir}"

    # discover features
    tmp = pd.read_csv(files[0])
    feat_cols = select_feature_cols(tmp)
    print(f"Using {len(feat_cols)} features: {feat_cols[:10]}{' ...' if len(feat_cols)>10 else ''}")

    win_len  = int(round(win_sec * fs))
    stride   = max(1, int(round(win_len * stride_frac)))

    keep_set = set(keep_labels) if keep_labels else None
    excl_set = set(exclude_labels)

    # build reindex map if needed
    reindex_map = None
    if reindex_labels:
        if keep_set is not None:
            bases = sorted(keep_set)
        else:
            # if user only excludes, keep everything else that appears
            # build from all labels we find across files
            labs = set()
            for fp in files:
                df = pd.read_csv(fp, usecols=["activity_id"])
                labs.update(df["activity_id"].dropna().astype(int).tolist())
            bases = sorted([l for l in labs if l not in excl_set])
        reindex_map = {lab:i for i,lab in enumerate(bases)}
        print("Label reindex map:", reindex_map)

    splits = {"train": set(train_subjects), "val": set(val_subjects), "test": set(test_subjects)}
    data = {k: {"X": [], "y": []} for k in splits}

    for fp in files:
        sid = parse_subject_id(fp)
        if sid is None:
            print(f"Skip {fp.name} (no subject id)")
            continue
        split = None
        for k, s in splits.items():
            if sid in s: split = k; break
        if split is None:
            print(f"Subject {sid} not in any split, skipping {fp.name}")
            continue

        df = pd.read_csv(fp)
        df = df[["timestamp","activity_id"] + feat_cols]
        X, y = windows_from_df(df, feat_cols, win_len, stride, keep_set, excl_set,
                               min_majority_frac=min_majority_frac, reindex_map=reindex_map)
        print(f"{fp.name}: subject {sid} -> {split} windows: {X.shape[0]}")
        if X.shape[0]:
            data[split]["X"].append(X); data[split]["y"].append(y)

    # save NPZ per split
    for k in ["train","val","test"]:
        if data[k]["X"]:
            Xk = np.concatenate(data[k]["X"], axis=0)
            yk = np.concatenate(data[k]["y"], axis=0)
        else:
            Xk = np.empty((0, win_len, len(feat_cols)))
            yk = np.empty((0,), dtype=int)

        np.savez_compressed(
            out_dir / f"{k}_windows_fs{fs}_w{win_len}_s{stride}.npz",
            X=Xk, y=yk, feat_cols=np.array(feat_cols),
            fs=np.array([fs]), win_len=np.array([win_len]), stride=np.array([stride]),
            label_reindex=np.array(list(reindex_map.items()), dtype=object) if reindex_map else np.array([], dtype=object)
        )
        print(f"Saved {k}: X{Xk.shape}, y{yk.shape}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--out_dir", type=Path, default=Path("data/processed/cache"))
    ap.add_argument("--train_subjects", type=str, default="101,104,105,106,108")
    ap.add_argument("--val_subjects",   type=str, default="103,107")
    ap.add_argument("--test_subjects",  type=str, default="102")
    ap.add_argument("--win_sec", type=float, default=8.0)
    ap.add_argument("--fs", type=int, default=50)
    ap.add_argument("--stride_frac", type=float, default=0.5)
    ap.add_argument("--keep_labels", type=str, default="")      # e.g. "1,2,3,4,5,6,7,12,13,16,17,24"
    ap.add_argument("--exclude_labels", type=str, default="0")  # always drop 0 by default
    ap.add_argument("--reindex_labels", action="store_true")
    ap.add_argument("--min_majority_frac", type=float, default=0.0, help="Require this fraction of same label in window")
    args = ap.parse_args()

    train = [int(x) for x in args.train_subjects.split(",") if x]
    val   = [int(x) for x in args.val_subjects.split(",") if x]
    test  = [int(x) for x in args.test_subjects.split(",") if x]

    keep = [int(x) for x in args.keep_labels.split(",") if x]
    excl = [int(x) for x in args.exclude_labels.split(",") if x]

    main(args.in_dir, args.out_dir, train, val, test, args.win_sec, args.fs, args.stride_frac,
         keep, excl, args.reindex_labels, args.min_majority_frac)

