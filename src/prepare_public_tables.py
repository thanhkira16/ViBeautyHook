"""Build the public source tables from the original research workspace."""

import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from features import DATA, GROUPS

CONTACT = re.compile(
    r"https?://\S+|www\.\S+|\S+@\S+|@[\w.]+|\+?\d[\d ().-]{6,}\d", re.I
)
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def tokens(value):
    text = unicodedata.normalize("NFC", str(value)).casefold()
    return Counter(WORD.findall(CONTACT.sub(" ", text)))


def read(path):
    return pd.read_csv(path, dtype={"video_id": str}).set_index(
        "video_id", verify_integrity=True
    )


def write(frame, path):
    frame.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})


def main(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    sources = root / "data/csv"
    raw = read(sources / "research_candidate_v2/metadata_source_with_outcomes.csv")
    hooks = read(sources / "final_20261124_185044/hook/hook_features.csv")
    language = read(root / "planB/data/video_language.csv.gz")
    split = read(root / "planB/data/split_manifest.csv")
    release = pd.read_csv(DATA / "posts.csv.gz").set_index(
        "post_id", verify_integrity=True
    )
    ids = split.index.append(raw.index[~raw.index.isin(split.index)])
    assert ids.is_unique and set(ids) == set(raw.index)
    raw = raw.loc[ids]
    creator_order = sorted(split.kol_username.unique()) + sorted(
        set(raw.kol_username) - set(split.kol_username)
    )
    creators = {name: i for i, name in enumerate(creator_order)}
    posts = pd.DataFrame(
        {
            "post_id": range(len(ids)),
            "creator_id": raw.kol_username.map(creators),
            "posting_month": pd.to_datetime(raw.post_time, format="mixed").dt.strftime(
                "%Y-%m"
            ),
            "in_evaluation": ids.isin(split.index),
        }
    )
    counts = ["views", "likes", "comments", "shares", "saves"]
    posts = posts.join(raw[["is_ad", "is_pinned", *counts]])
    assert posts[counts].ge(0).all().all() and posts.views.gt(0).all()
    posts["er"] = 100 * posts[counts[1:]].sum(axis=1) / posts.views
    published = posts.loc[split.index].set_index("post_id")
    assert published.index.equals(release.index)
    np.testing.assert_array_equal(published.creator_id, release.creator_id)
    np.testing.assert_allclose(published.er, release.er)
    write(posts, dest / "source_posts.csv.gz")

    assert hooks.index.difference(ids).empty and set(language.index) == set(hooks.index)
    physical = sum(GROUPS.values(), [])
    measurements = posts[["post_id"]].join(hooks[physical], how="inner")
    write(measurements, dest / "opening_measurements.csv.gz")

    kol = pd.read_csv(sources / "KOL-level dataset/data_level_2.csv")
    keys = ["year_start", "month_start", "year_end", "month_end"]
    fields = [
        "total_posts_pr",
        "total_posts_nonpr",
        "unique_music_pr",
        "unique_music_nonpr",
        "pr_engagement_rate_input",
        "pr_post_ratio",
        "EngagementRateOnPRPost_target",
    ]
    windows = kol[keys + fields].copy()
    windows.insert(0, "creator_id", kol.kol_username.map(creators))
    assert (
        windows.creator_id.notna().all()
        and not windows.duplicated(["creator_id", *keys]).any()
    )
    write(windows, dest / "creator_windows.csv.gz")

    # Use opaque vocabulary IDs and unordered counts to avoid publishing verbatim utterances.
    text = pd.concat(
        [
            raw.text.rename("caption"),
            language.ocr_text_clean.rename("ocr"),
            language.transcript_clean.rename("transcript"),
        ],
        axis=1,
    ).reindex(ids)
    df = Counter()
    bags = []
    for row in text.fillna("").itertuples(index=False, name=None):
        columns = [tokens(v) for v in row]
        df.update(set().union(*(bag.keys() for bag in columns)))
        bags.append(columns)
    vocab = sorted(w for w, n in df.items() if n >= 5)
    # Stable opaque integer codes across all three channels.
    codes = dict(zip(vocab, np.random.default_rng(42).permutation(len(vocab))))
    records = [
        (post, channel, int(codes[w]), n)
        for post, cols in enumerate(bags)
        for channel, bag in zip(text.columns, cols)
        for w, n in bag.items()
        if w in codes
    ]
    terms = pd.DataFrame(records, columns=["post_id", "channel", "term_id", "count"])
    terms.sort_values(["post_id", "channel", "term_id"], inplace=True)
    write(terms, dest / "text_term_counts.csv.gz")
    print(len(posts), len(measurements), len(windows), len(terms), len(vocab))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace", type=Path)
    p.add_argument("--output", type=Path, default=DATA / "cleaned")
    args = p.parse_args()
    main(args.workspace, args.output)
