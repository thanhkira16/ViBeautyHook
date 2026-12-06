"""Separate opening and language increments using the same settings on all four arms."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import features as f
from checkpoints import fit_checkpoint
from paired_scores import joint_scores


def main():
    cohort = f.load_cohort()
    groups = {
        "caption": f.SETS[2],
        "opening": f.SETS[2] + f.PHYSICAL,
        "language": f.SETS[2] + ["combined", "overlap"],
        "both": f.SETS[3],
    }
    parts = []
    for fold in range(5):
        train = np.flatnonzero(cohort.fold != fold)
        test = np.flatnonzero(cohort.fold == fold)
        cache = f.build(cohort, train)
        y = f.target(cohort.er.to_numpy(), train, "p99")[0]
        for learner, settings in [
            ("catboost", {"depth": 4}),
            ("ridge", {"alpha": 1.0}),
        ]:
            out = cohort.iloc[test][["creator_id", "fold", "is_ad"]].assign(
                actual=y[test], model=learner
            )
            for arm, blocks in groups.items():
                out[arm] = fit_checkpoint(
                    cache,
                    blocks,
                    train,
                    test,
                    y,
                    learner,
                    settings,
                    "factorial",
                    arm,
                    fold,
                )
            # PR is a descriptive reference with oracle access to annotated commercial status.
            means = (
                pd.Series(y[train]).groupby(cohort.is_ad.iloc[train].to_numpy()).mean()
            )
            out["pr"] = out.is_ad.map(means).fillna(y[train].mean())
            parts.append(out)
        print("Fold", fold, flush=True)
    data = pd.concat(parts)
    data.to_csv(f.DEST / "factorial_predictions.csv.gz")
    rows = []
    for learner, g in data.groupby("model"):
        for mode in ["global", "within"]:
            p, draws = joint_scores(g, list(groups), mode=mode)
            for a, b in [
                ("opening", "caption"),
                ("language", "caption"),
                ("both", "language"),
                ("both", "opening"),
                ("both", "caption"),
            ]:
                lo, hi = (draws[a] - draws[b]).quantile([0.025, 0.975])
                rows.append([learner, mode, a, b, p[a], p[b], p[a] - p[b], lo, hi])
        print(
            "PR fold scores",
            [f.rho(q.actual, q.pr) for _, q in g.groupby("fold")],
            flush=True,
        )
    pd.DataFrame(
        rows, columns="model mode added reference score base delta lower upper".split()
    ).to_csv(f.DEST / "factorial_contrasts.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
