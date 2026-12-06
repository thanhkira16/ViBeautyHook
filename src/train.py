from threadpoolctl import threadpool_limits

"""Fit the three cumulative feature sets and save held-out predictions."""

import json

import features as f
from checkpoints import fit_checkpoint
import numpy as np
import pandas as pd
from paired_scores import joint_scores
from sklearn.metrics import mean_absolute_error, r2_score

MODELS = ("catboost", "ridge", "rf", "xgb", "lgbm")


def main():
    cohort = f.load_cohort()
    parameters = json.loads((f.DATA / "parameters.json").read_text())
    rows = []
    with threadpool_limits(4):
        for fold in range(5):
            tr = np.flatnonzero(cohort.fold != fold)
            te = np.flatnonzero(cohort.fold == fold)
            cache = f.build(cohort, tr)
            y = f.target(cohort.er.to_numpy(), tr, "p99")[0]
            assert set(cohort.creator_id.iloc[tr]).isdisjoint(
                cohort.creator_id.iloc[te]
            )
            for arm, groups in f.SETS.items():
                for model in MODELS:
                    key = f"{fold}_{model}_{'ABC'[arm - 1]}"
                    pred = fit_checkpoint(
                        cache,
                        groups,
                        tr,
                        te,
                        y,
                        model,
                        parameters[key],
                        "main",
                        arm,
                        fold,
                    )
                    rows.append(
                        cohort.iloc[te][["creator_id", "fold", "is_ad", "er"]]
                        .assign(model=model, arm=arm, actual=y[te], prediction=pred)
                        .reset_index()
                    )
            print("Finished fold", fold, flush=True)
    predictions = pd.concat(rows, ignore_index=True)
    assert (
        len(predictions) == len(cohort) * 15
        and not predictions.duplicated(["post_id", "model", "arm"]).any()
    )
    predictions.to_csv(f.DEST / "predictions.csv.gz", index=False)
    metrics = []
    contrasts = []
    for (model, arm, fold), g in predictions.groupby(["model", "arm", "fold"]):
        metrics.append(
            (
                model,
                arm,
                fold,
                f.rho(g.actual, g.prediction),
                mean_absolute_error(g.actual, g.prediction),
                r2_score(g.actual, g.prediction),
            )
        )
    for model, g in predictions.groupby("model"):
        wide = g.pivot(
            index=["post_id", "creator_id", "fold", "actual"],
            columns="arm",
            values="prediction",
        ).reset_index()
        point, reps = joint_scores(wide, [1, 2, 3])
        for left, right in [(2, 1), (3, 2)]:
            gains = reps[left] - reps[right]
            contrasts.append(
                (
                    model,
                    left,
                    right,
                    point[left] - point[right],
                    *gains.quantile([0.025, 0.975]),
                )
            )
    pd.DataFrame(metrics, columns=["model", "arm", "fold", "rho", "mae", "r2"]).to_csv(
        f.DEST / "fold_scores.csv", index=False
    )
    pd.DataFrame(
        contrasts, columns=["model", "left", "right", "delta", "lower", "upper"]
    ).to_csv(f.DEST / "contrasts.csv", index=False)


if __name__ == "__main__":
    main()
