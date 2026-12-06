# ViBeautyHook dataset card

ViBeautyHook extends the post-level Vietnamese cosmetics benchmark of Hoang-Long Ung and Trong-Hop Do with measurements of the first five seconds of a video and representations of video text. The expanded public tables in version 1.2.0 cover 22,750 distinct source posts by 82 creators. The paper evaluates the subset of 20,447 non-pinned posts by 80 creators. Use the source population to describe collection coverage and the fixed evaluation population to reproduce the paper.

## Tables

All paths below are relative to the repository root. The gzip files contain UTF-8 CSV with headers.

| File | Unit and size | Contents |
| --- | --- | --- |
| [Source posts](data/tables/source_posts.csv.gz) | 22,750 posts, 82 creators | Pseudonymous post and creator keys, posting month, evaluation membership, promotional and pinned flags, snapshot views, likes, comments, shares, saves and derived engagement rate. Observed posting months span January 2024 through June 2025. |
| [Opening measurements](data/tables/opening_measurements.csv.gz) | 20,545 posts | Face-frame fraction, motion score, cut count, mean audio energy and speech-band ratio in the first five seconds. The 98 pinned posts with opening records are outside the evaluation cohort. |
| [Creator windows](data/tables/creator_windows.csv.gz) | 671 source windows, 74 creators | Window start and end years/months, promotional and other post counts, distinct music counts by status, input PR engagement rate, input PR post ratio and the source PR engagement-rate target. Ratios/targets retain upstream units. |
| [Text term counts](data/tables/text_term_counts.csv.gz) | 775,158 distinct post/channel/term triples | Sparse counts by caption, OCR and transcript. A shared vocabulary of 7,425 opaque integer IDs supports frequency and overlap analysis across channels. |
| [Evaluation posts](data/posts.csv.gz) | 20,447 posts, 80 creators | Locked five-fold assignment, engagement rate, PR status, posting cadence, caption statistics, five opening signals and caption-to-hook-language overlap. |
| Fold archives in [data](data/) | Five matrices, one per held-out creator fold | Numeric blocks and training-fold text projections for the published regressions. Use the archive for the selected test fold and preserve the evaluation table row order. |

## Joining and interpreting fields

Use **post_id** for one-to-one joins among the source posts, opening records and evaluation posts. For text, the primary key is **(post_id, channel, term_id)**. Use **creator_id** to link posts to creator windows. A creator can have several windows, so joining only on creator can multiply rows. Evaluation IDs are preserved from v1.0.0. Additional posts receive IDs beyond the evaluation cohort. These identifiers are local to the release.

The post-level outcome **er** equals 100 × (likes + comments + shares + saves) / views. These are snapshot outcomes. Exclude these counts and the outcome from model inputs when predicting engagement. The training code applies the paper's fold-specific clipping and scaling. Creator window aggregates are provided for descriptive or longitudinal analysis and are outside the five-model post-level input sets.

## Cleaning and coverage

The source post table uses the consolidated, deduplicated identifier manifest. Each source post has one pseudonymous key. Snapshot counts are nonnegative, views are positive, and the rate is recomputed. Exact posting times are reduced to months in the source table. The comparison to the frozen dataset checks the post keys, creator keys and rates of every evaluation post. Missing opening records stay absent: 2,205 source posts have no matched opening row. Within matched rows, visual measurements are complete and 20 posts lack both acoustic measurements. Empty cells represent unavailable measurements.

Caption comes from the benchmark. OCR and transcript come from the separately aligned and cleaned provider export. Both were extracted from the opening five-second clip. Individual terms have no within-clip timestamps. For the additional term table we remove contact-like strings, case-fold and normalize Unicode, count alphabetic tokens, and retain terms appearing in at least five distinct source posts across the three channels. IDs are shared between channels, with word order and the vocabulary lookup omitted. After filtering, 21,771 posts have caption terms, 14,573 have OCR terms and 15,028 have transcript terms. An absent channel can mean unavailable input or no surviving terms. The public sparse counts use a separate filtering rule from the original fold-specific projections. Use the fold archives for exact model reproduction.

The public files omit original account handles, platform IDs, direct video URLs, raw audio/video and verbatim caption, OCR and transcript strings. Pseudonymous identifiers allow linkage within the release; they do not guarantee anonymity. Extraction coverage measures availability. Human reference labels would be required to estimate recognition accuracy. Commercial status and engagement are observational.

## Example

```python
import pandas as pd

posts = pd.read_csv("data/tables/source_posts.csv.gz")
opening = pd.read_csv("data/tables/opening_measurements.csv.gz")
cohort = posts.loc[posts["in_evaluation"]].merge(
    opening, on="post_id", how="left", validate="one_to_one"
)
assert len(cohort) == 20447 and cohort["creator_id"].nunique() == 80
```

The [cleaning script](src/prepare_public_tables.py) records the transformations and checks. Rebuilding the source export requires the original research workspace. The [model and results release](https://github.com/thanhkira16/ViBeautyHook/releases/tag/v1.1.0) works from the published evaluation tables. See the [README](README.md) for installation, training and inference.

## Attribution and access

Cite the ViBeautyHook manuscript and its dataset release together with Ung and Do, *A Two-Tiered Vietnamese Benchmark Dataset for TikTok Engagement Prediction in the Cosmetics Sector*, RIVF 2025. [Upstream repository](https://github.com/UngHoangLong/A-Two-Tiered-Vietnamese-Benchmark-Dataset-for-TikTok-Engagement-Prediction-in-the-Cosmetics-Sector) · [Upstream paper](https://doi.org/10.1109/RIVF68649.2025.11365035). No separate reuse license is specified for this release.

The [field and feature dictionary](feature_dictionary.csv) lists every column in the five public data tables and all 45 model inputs in the five fold archives. It includes field definitions, missing counts, the first set that introduces a predictor (introduced_in_primary_set), all primary sets that use it (used_in_primary_sets), and zero-based column positions within each array. Set 1 has 6 posting metadata inputs. Set 2 retains these and adds 23 caption and hashtag inputs (29 total). Set 3 adds five opening measurements and 11 hook-language inputs (45 total). None means the field is not a direct predictor in the three primary feature sets; for example, er defines the outcome and is_ad is used in the separate promotional-status analysis.
