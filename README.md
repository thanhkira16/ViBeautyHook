# [ViBeautyHook](https://github.com/thanhkira16/ViBeautyHook)

ViBeautyHook is a post-level dataset for studying five-second openings and engagement in Vietnamese beauty TikTok videos. It extends the Vietnamese cosmetics benchmark of Hoang-Long Ung and Trong-Hop Do with aligned visual and acoustic measurements, hook-language projections, and creator-disjoint evaluation partitions. Version 1.0.0 contains 20,447 distinct posts from 80 creators. The cohort includes 4,716 promotional posts. A reference for the source benchmark is provided below.

The expanded release includes tables for 22,750 source posts from 82 creators. See the [dataset card](DATASET.md) for the schema, coverage, cleaning rules and joins.

## Data

- `data/posts.csv.gz` contains one row per post in matrix order. Post and creator IDs are release-specific integers. The target `er` is 100 times the sum of likes, comments, shares and saves divided by views at collection. Each training partition supplies its own clipping and rescaling thresholds. `is_ad` denotes benchmark promotional status.
- Numeric fields describe posting time and recent cadence, caption word, hashtag and emoji counts, face-frame fraction, motion, scene changes, mean audio energy, the speech-band spectral ratio and caption-to-hook-language Jaccard overlap. See `reference/feature_sets.csv` for the field names and feature-set membership. Missing numeric measurements are retained in the table.
- `data/fold_0.npz` through `fold_4.npz` contain all posts in table order, transformed using that fold's training creators. Select the archive corresponding to the held-out fold. Each contains seven blocks: metadata, caption, text_counts, visual_hook, audio_hook, combined and overlap. The caption block includes both caption and hashtag projections. The combined block represents deduplicated OCR and transcript text from the first five seconds. Component axes are specific to the training partition.
- `data/parameters.json` specifies the five learners' archived settings. The nominal cumulative widths are 6, 29 and 45. Fold 0 through 4 each hold out 16 creators.

## Reproduction

Use Python 3.11 from the repository root.

```sh
python -m pip install -r requirements.txt
python src/train.py
python src/factorial.py
python src/commercial.py
```

The first command after installation fits all five regressors on all three sets in five fixed folds. The other two analyses refit Ridge and CatBoost with the visual/acoustic and language blocks of the hook varied independently, then repeat these comparisons with promotional status available. Generated scores and predictions appear in `outputs/`. Corresponding archived metrics appear in `reference/`. Paired 95% intervals use 2,000 creator bootstrap samples within folds.

## Interpretation and scope

Set 3 includes visual, acoustic, OCR and transcript features from the same [0, 5) second hook. OCR and speech lack within-clip timestamps. Recognition accuracy has yet to be measured against independently annotated references. The spectral ratio includes music and background sounds in the speech band. Engagement is observational and depends on exposure. The public release supports refitting and evaluating models on the supplied folds. Learning text projections for different partitions or checking recognition against video requires separate access to source material. The distribution contains derived study features, with raw media, creator handles and verbatim post text omitted.

## Citation and provenance

Study manuscript: Thanh Truong-Cong-Hoang, Minh Vo-Le-Quang, Ha Do-Phuc-Vu and Nga Le-Thi-Thu. *ViBeautyHook: Do the First Five Seconds Help Rank Engagement on Vietnamese Beauty TikTok?*

Original benchmark: Hoang-Long Ung and Trong-Hop Do. *A Two-Tiered Vietnamese Benchmark Dataset for TikTok Engagement Prediction in the Cosmetics Sector*. RIVF 2025. [Paper](https://doi.org/10.1109/RIVF68649.2025.11365035) · [Original repository](https://github.com/UngHoangLong/A-Two-Tiered-Vietnamese-Benchmark-Dataset-for-TikTok-Engagement-Prediction-in-the-Cosmetics-Sector)

## Download fitted models and results

[Release v1.1.0](https://github.com/thanhkira16/ViBeautyHook/releases/tag/v1.1.0) includes two ZIP archives. The model archive contains 75 main fits (five learners, three sets, five folds) and 80 controlled ablation fits (Ridge and CatBoost, four arms, five folds, with and without PR). Each checkpoint records its feature blocks and test fold. Ridge includes its fitted training scaler. The results archive contains pseudonymous out-of-fold predictions for the three studies, fold scores, paired contrasts and the reference tables. The data and partitions are from v1.0.0.

After installing the dependencies above, download and extract the assets from the repository root:

```sh
gh release download v1.1.0 --repo thanhkira16/ViBeautyHook --pattern "ViBeautyHook-*.zip"
python -m zipfile -e ViBeautyHook-models.zip .
python -m zipfile -e ViBeautyHook-results.zip .
python src/predict.py models/main/ridge-3-fold0.joblib ridge_predictions.csv
```

The example returns post IDs and predicted engagement scores for fold 0. Select a different checkpoint under `models/main/`, `models/factorial/` or `models/commercial/` to evaluate its held-out rows. The score uses the training fold's engagement-rate scale described in the paper. Inputs are the published numerical feature matrices. Processing a new video requires separately constructing compatible features and text projections. Load joblib files only from a trusted source. The release also includes SHA-256 checksums.

For the main comparison, see [mean fold scores](reference/model_summary.csv) and [paired contrasts](reference/contrasts.csv). The reference folder also contains the simple baselines, repeated creator holdouts, exact-text sensitivity, grouped CatBoost explanations and creator-style results.
After extraction, run `python src/verify_models.py` to check every checkpoint against the released predictions.

[Complete public data and model feature dictionary](feature_dictionary.csv)
