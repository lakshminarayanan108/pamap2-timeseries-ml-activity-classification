# src/03b_label_audit.py
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ACTIVITY_MAP = {
    0: "other/transient",
    1: "lying", 2: "sitting", 3: "standing",
    4: "walking", 5: "running", 6: "cycling",
    7: "Nordic walking",
    9: "watching TV", 10: "computer work", 11: "car driving",
    12: "ascending stairs", 13: "descending stairs",
    16: "vacuum cleaning", 17: "ironing", 18: "folding laundry",
    19: "house cleaning", 20: "playing soccer", 24: "rope jumping",
}

def parse_subject_id(name: str) -> int | None:
    m = re.search(r"subject(\d{3})", name)
    return int(m.group(1)) if m else None

def load_npz_counts(npz_path: Path):
    if not npz_path.exists():
        return None
    d = np.load(npz_path, allow_pickle=True)
    y = d["y"]
    labels, counts = np.unique(y, return_counts=True)
    return dict(zip(labels.tolist(), counts.tolist()))

def bar_plot(counts: pd.Series, title: str, out_png: Path):
    plt.figure(figsize=(12, 5))
    counts.sort_index().plot(kind="bar")
    plt.title(title)
    plt.xlabel("Activity ID")
    plt.ylabel("Count")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()

def main(args):
    processed_dir = Path(args.processed_dir)
    cache_dir = Path(args.cache_dir)
    out_reports = Path("reports")
    out_reports.mkdir(exist_ok=True)
    figs_dir = out_reports / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    exclude = set(int(x) for x in args.exclude_labels.split(",") if x != "")

    # ----- Per-subject row counts from processed CSVs -----
    rows = []
    files = sorted(processed_dir.glob("subject*_proc_*hz.csv*"))
    if not files:
        raise SystemExit(f"No processed CSVs found in {processed_dir}")

    for fp in files:
        sid = parse_subject_id(fp.name)
        if sid is None:
            continue
        df = pd.read_csv(fp, usecols=["activity_id"])
        ser = df["activity_id"].dropna().astype(int)
        # Optionally exclude some labels (e.g., 0)
        ser = ser[~ser.isin(exclude)]
        # per-subject counts
        cnt = ser.value_counts().sort_index()
        for k, v in cnt.items():
            rows.append({"subject": sid, "label": int(k), "row_count": int(v)})

    per_subj = pd.DataFrame(rows).sort_values(["subject", "label"])
    per_subj_out = out_reports / "label_audit_per_subject.csv"
    per_subj.to_csv(per_subj_out, index=False)
    print(f"Saved {per_subj_out}")

    # Summary across subjects
    total_rows = per_subj.groupby("label")["row_count"].sum().astype(int)
    subjects_per_label = per_subj.groupby("label")["subject"].nunique().astype(int)
    summary = pd.DataFrame({
        "label": total_rows.index.astype(int),
        "label_name": [ACTIVITY_MAP.get(int(k), f"id_{int(k)}") for k in total_rows.index],
        "total_rows": total_rows.values,
        "num_subjects": subjects_per_label.reindex(total_rows.index).values,
    }).sort_values("label")

    # ----- Add window counts from NPZs if present -----
    def counts_from(npzname: str):
        return load_npz_counts(cache_dir / npzname)

    # Infer naming from defaults; adjust if yours differ
    train_npz = next(cache_dir.glob("train_windows_fs*_w*_s*.npz"), None)
    val_npz   = next(cache_dir.glob("val_windows_fs*_w*_s*.npz"), None)
    test_npz  = next(cache_dir.glob("test_windows_fs*_w*_s*.npz"), None)

    for split, npz in [("train", train_npz), ("val", val_npz), ("test", test_npz)]:
        if npz is not None:
            d = load_npz_counts(npz)
            if d is not None:
                # exclude labels here too
                for lab in list(d.keys()):
                    if int(lab) in exclude:
                        d.pop(lab, None)
                counts_series = pd.Series(d, dtype="int64")
                summary[f"{split}_windows"] = summary["label"].map(counts_series).fillna(0).astype(int)

    # Save summary
    summary_out = out_reports / "label_audit_summary.csv"
    summary.to_csv(summary_out, index=False)
    print(f"Saved {summary_out}")

    # Plots
    bar_plot(total_rows, f"Row counts per label (excluded: {sorted(exclude)})", figs_dir / "label_counts_rows.png")
    if train_npz is not None:
        for split in ["train", "val", "test"]:
            if f"{split}_windows" in summary.columns:
                s = summary.set_index("label")[f"{split}_windows"]
                bar_plot(s, f"{split.capitalize()} window counts per label (excluded: {sorted(exclude)})",
                         figs_dir / f"label_counts_windows_{split}.png")

    # Recommendation: labels with at least N subjects
    keep_labels = summary.loc[summary["num_subjects"] >= args.min_subjects, "label"].tolist()
    print("\nLabels meeting subject-count threshold "
          f"(>= {args.min_subjects} subjects, excluding {sorted(exclude)}):")
    print(keep_labels)
    # Pretty mapping
    kept = summary[summary["label"].isin(keep_labels)][["label", "label_name", "num_subjects", "total_rows"]]
    print("\nKept label details:\n", kept.to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_dir", type=str, default="data/processed")
    ap.add_argument("--cache_dir", type=str, default="data/processed/cache")
    ap.add_argument("--exclude_labels", type=str, default="0", help="Comma-separated labels to exclude (e.g., '0,20')")
    ap.add_argument("--min_subjects", type=int, default=6, help="Recommend labels with at least this many subjects")
    args = ap.parse_args()
    main(args)

