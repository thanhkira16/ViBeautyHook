import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import regex
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
DEST = PROJECT / "outputs"
DATA = PROJECT / "data"
THREADS = 4
HASHTAG = re.compile(r"#\w+")
GROUPS = {
    "visual_hook": ["hook_person_frame_ratio", "hook_motion_score", "hook_cut_count"],
    "audio_hook": ["hook_audio_energy_mean", "hook_speechiness_proxy"],
}
PHYSICAL = list(GROUPS)
SETS = {1: ["metadata"], 2: ["metadata", "caption", "text_counts"]}
HOOK_BLOCKS = [*PHYSICAL, "combined", "overlap"]  # All four blocks use the first five seconds.
SETS[3] = [*SETS[2], *HOOK_BLOCKS]
def target(er, train, label):
    if label == "raw":
        return er, np.nan, np.nan
    low, high = er[train].min(), np.quantile(er[train], float(label[1:]) / 100)
    assert high > low
    return (np.clip(er, low, high) - low) * 100 / (high - low), low, high


def rho(actual, prediction):
    if len(actual) < 2 or np.ptp(actual) == 0 or np.ptp(prediction) == 0:
        return np.nan
    return float(spearmanr(actual, prediction).statistic)


def model(name, params):
    if name == "ridge":
        return Ridge(**params)
    if name == "linear":
        return LinearRegression()
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=48,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=THREADS,
            **params,
        )
    if name == "xgb":
        return XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            random_state=42,
            n_jobs=THREADS,
            tree_method="hist",
            **params,
        )
    if name == "lgbm":
        return LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            random_state=42,
            n_jobs=THREADS,
            verbosity=-1,
            **params,
        )
    return CatBoostRegressor(
        iterations=120,
        learning_rate=0.05,
        random_seed=42,
        thread_count=THREADS,
        verbose=False,
        allow_writing_files=False,
        **params,
    )


def assemble(cache, groups, train, name):
    matrix = np.column_stack([cache[group][0] for group in groups])
    if name in ("linear", "ridge", "ols"):
        matrix = StandardScaler().fit(matrix[train]).transform(matrix)
    return matrix, [group for group in groups for _ in cache[group][1]]



def load_cohort():
    DEST.mkdir(exist_ok=True)
    return pd.read_csv(DATA / "posts.csv.gz", float_precision="round_trip").set_index("post_id", verify_integrity=True)


def build(frame, train):
    held_out = np.ones(len(frame), dtype=bool)
    held_out[train] = False
    folds = frame.fold[held_out].unique()
    if len(folds) != 1 or not np.array_equal(held_out, frame.fold.to_numpy() == folds[0]):
        raise ValueError("Use the released creator partitions for these fold-specific projections.")
    with np.load(DATA / f"fold_{folds[0]}.npz", allow_pickle=False) as arrays:
        return {k: (arrays[k], list(range(arrays[k].shape[1]))) for k in arrays.files}
