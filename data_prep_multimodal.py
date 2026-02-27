"""
Offline data preparation for the multi-modal EKG training pipeline.

Loads the raw data_before.pkl, performs a stratified patient split, remaps
labels, and writes separate train / val / test pkl files.  Run this once
before multimodal_ekg.py when you want pre-saved split files.

Usage
-----
    python data_prep_multimodal.py \\
        --input  /path/to/data_before.pkl \\
        --out-dir splits/

Output
------
    splits/train.pkl
    splits/val.pkl
    splits/test.pkl

Each pkl contains a list of (filename, tensor, label) tuples where
label ∈ {0, 1}  (original -1 → 0, original 1 → 1).
"""

import argparse
import os
import pickle
import random
from collections import Counter


def remap_label(label: int) -> int:
    return 1 if label == 1 else 0


def load_and_split(input_path, train_ratio=0.7, val_ratio=0.15, seed=42):
    """Return stratified (train, val, test) lists from *input_path*."""
    with open(input_path, "rb") as f:
        data = pickle.load(f)

    print(f"Loaded {len(data)} samples from {input_path}")

    processed = [(fn, t, remap_label(lbl)) for fn, t, lbl in data]
    label_counts = Counter(x[2] for x in processed)
    print(f"Label distribution: {dict(label_counts)}")

    class0 = [x for x in processed if x[2] == 0]
    class1 = [x for x in processed if x[2] == 1]

    random.seed(seed)
    random.shuffle(class0)
    random.shuffle(class1)

    def split(lst):
        n = len(lst)
        a = int(n * train_ratio)
        b = int(n * (train_ratio + val_ratio))
        return lst[:a], lst[a:b], lst[b:]

    tr0, v0, te0 = split(class0)
    tr1, v1, te1 = split(class1)

    train = tr0 + tr1;  random.shuffle(train)
    val   = v0  + v1;   random.shuffle(val)
    test  = te0 + te1;  random.shuffle(test)

    print(f"\nSplit results:")
    print(f"  Train : {len(train):4d}  (cls0={len(tr0)}, cls1={len(tr1)})")
    print(f"  Val   : {len(val):4d}  (cls0={len(v0)},  cls1={len(v1)})")
    print(f"  Test  : {len(test):4d}  (cls0={len(te0)}, cls1={len(te1)})")

    return train, val, test


def main():
    p = argparse.ArgumentParser(
        description="Stratified train/val/test split for multi-modal EKG data")
    p.add_argument("--input",        required=True,
                   help="Path to data_before.pkl")
    p.add_argument("--out-dir",      default="splits",
                   help="Output directory (default: splits/)")
    p.add_argument("--train-ratio",  type=float, default=0.7)
    p.add_argument("--val-ratio",    type=float, default=0.15)
    p.add_argument("--seed",         type=int,   default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    train, val, test = load_and_split(
        args.input, args.train_ratio, args.val_ratio, args.seed)

    for name, split in (("train", train), ("val", val), ("test", test)):
        out_path = os.path.join(args.out_dir, f"{name}.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(split, f)
        print(f"Saved {out_path}  ({len(split)} samples)")


if __name__ == "__main__":
    main()
