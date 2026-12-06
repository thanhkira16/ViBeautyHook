"""Check released checkpoints against their archived held-out predictions."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from predict import predict


def verify(models, results):
    total = 0
    for study, filename, count in [
        ("main", "predictions.csv.gz", 75),
        ("factorial", "factorial_predictions.csv.gz", 40),
        ("commercial", "commercial_predictions.csv.gz", 40),
    ]:
        expected = pd.read_csv(results / filename, float_precision="round_trip")
        paths = sorted((models / study).glob("*.joblib"))
        assert len(paths) == count, (study, len(paths), count)
        for path in paths:
            learner, arm, fold = path.stem.split("-")
            selected = expected[
                (expected.model == learner) & (expected.fold == int(fold[4:]))
            ]
            column = arm
            if study == "main":
                selected = selected[selected.arm == int(arm)]
                column = "prediction"
            saved = selected.set_index("post_id", verify_integrity=True)[
                column
            ].sort_index()
            loaded = (
                predict(path)
                .set_index("post_id", verify_integrity=True)
                .prediction.sort_index()
            )
            np.testing.assert_array_equal(saved.index, loaded.index)
            np.testing.assert_allclose(saved, loaded, rtol=0, atol=1e-10)
            total += len(saved)
        print(f"Verified {count} {study} checkpoints.", flush=True)
    print(f"Verified {total:,} held-out predictions.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(4):
        verify(args.models, args.results)
