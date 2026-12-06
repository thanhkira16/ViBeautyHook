"""Test incremental ranking after commercial status is observed."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import features as f
from checkpoints import fit_checkpoint
from paired_scores import joint_scores


def main():
    cohort = f.load_cohort()
    parts = []
    for fold in range(5):
        train = np.flatnonzero(cohort.fold != fold)
        test = np.flatnonzero(cohort.fold == fold)
        cache = f.build(cohort, train)
        cache["commercial"] = (cohort[["is_ad"]].to_numpy(dtype=float), ["commercial"])
        y = f.target(cohort.er.to_numpy(), train, "p99")[0]
        for learner, params in [("catboost", {"depth": 4}), ("ridge", {"alpha": 1.0})]:
            q = cohort.iloc[test][["creator_id", "fold", "is_ad"]].assign(
                actual=y[test], model=learner
            )
            means = (
                pd.Series(y[train]).groupby(cohort.is_ad.iloc[train].to_numpy()).mean()
            )
            q["pr"] = q.is_ad.map(means)
            for arm, blocks in [
                ("base", f.SETS[2]),
                ("opening", f.SETS[2] + f.PHYSICAL),
                ("language", f.SETS[2] + ["combined", "overlap"]),
                ("full", f.SETS[3]),
            ]:
                q[arm] = fit_checkpoint(
                    cache,
                    ["commercial"] + blocks,
                    train,
                    test,
                    y,
                    learner,
                    params,
                    "commercial",
                    arm,
                    fold,
                )
            parts.append(q)
        print("Fold", fold, flush=True)
    d = pd.concat(parts)
    d.to_csv(f.DEST / "commercial_predictions.csv.gz")
    rows = []
    for model, g in d.groupby("model"):
        point, draws = joint_scores(g, ["pr", "base", "opening", "language", "full"])
        for a, b in [
            ("opening", "base"),
            ("language", "base"),
            ("full", "pr"),
            ("full", "base"),
            ("full", "language"),
        ]:
            rows.append(
                [
                    model,
                    a,
                    b,
                    point[a],
                    point[b],
                    point[a] - point[b],
                    *(draws[a] - draws[b]).quantile([0.025, 0.975]),
                ]
            )
    pd.DataFrame(
        rows, columns="model arm reference score base delta lower upper".split()
    ).to_csv(f.DEST / "commercial_contrasts.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
