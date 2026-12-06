import numpy as np
import pandas as pd
from bootstrap import bootstrap_correlations

DRAWS = 2000


def joint_scores(data, cols, mode="global", mask=None):
    rng = np.random.default_rng(42)
    points = []
    reps = []
    eligible = []
    for _, fold in data.groupby("fold"):
        creators = np.sort(fold.creator_id.unique())
        n = len(creators)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
        g = fold if mask is None else fold[mask.reindex(fold.index)]
        if mode == "between":
            g = g.groupby("creator_id")[["actual", *cols]].mean().reset_index()
        if mode == "within":
            each = (
                g.groupby("creator_id")
                .apply(
                    lambda q: (
                        q[cols].corrwith(q.actual, method="spearman")
                        if len(q) >= 5
                        else pd.Series(np.nan, index=cols)
                    )
                )
                .dropna()
            )
            w = weights[:, pd.Index(creators).get_indexer(each.index)]
            points.append(each.sum().to_numpy())
            reps.append(w @ each.to_numpy())
            eligible.append((len(each), w.sum(axis=1)))
        else:
            values = g[["actual", *cols]].to_numpy(float)
            ids = pd.Index(creators).get_indexer(g.creator_id)
            reps.append(bootstrap_correlations(values, ids, weights))
            points.append(g[cols].corrwith(g.actual, method="spearman").to_numpy())
    if mode == "within":
        point = np.sum(points, axis=0) / sum(v[0] for v in eligible)
        draws = np.sum(reps, axis=0) / np.sum([v[1] for v in eligible], axis=0)[:, None]
    else:
        point = np.mean(points, axis=0)
        draws = np.mean(reps, axis=0)
    return pd.Series(point, index=cols), pd.DataFrame(draws, columns=cols)
