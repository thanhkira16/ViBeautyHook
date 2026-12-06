"""Predict on the released held-out rows for a saved ViBeautyHook checkpoint."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import features as f


def predict(checkpoint):
    bundle = joblib.load(checkpoint)
    rows = f.load_cohort()
    fold = bundle["fold"]
    mask = rows.fold.to_numpy() == fold
    with np.load(f.DATA / f"fold_{fold}.npz", allow_pickle=False) as arrays:
        blocks = [
            rows[["is_ad"]].to_numpy(dtype=float)[mask]
            if group == "commercial"
            else arrays[group][mask]
            for group in bundle["groups"]
        ]
    scores = bundle["estimator"].predict(np.column_stack(blocks))
    return pd.DataFrame({"post_id": rows.index[mask], "prediction": scores})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    predict(args.checkpoint).to_csv(args.output, index=False)
