# Pipeline Overview

The repository is organized as a script-first Spark data pipeline. The standard command is:

```bash
python scripts/run_all.py --config configs/default.yaml
```

For project motivation, dataset details, and findings, see `docs/project_context.md`.

## 1. Cleaning And Splitting

Entrypoint: `scripts/run_preprocessing.py`  
Reusable code: `src/kindle_review_pipeline/preprocessing.py`

Purpose:
- read the raw Kindle review CSV;
- drop unused source columns;
- remove incomplete rows;
- parse `reviewTime`;
- rename `asin` to `bookID`;
- keep books with more than 50 reviews;
- keep users with at least 10 reviews;
- write six random review chunks.

Expected input:
- `paths.raw_data`, defaulting to `data/raw/kindle_reviews.csv`.

Generated outputs:
- `data/interim/split_review_1`
- `data/interim/split_review_2`
- `data/interim/split_review_3`
- `data/interim/split_review_4`
- `data/interim/split_review_5`
- `data/interim/split_review_6`

`split_review_1` through `split_review_6` are random, roughly equal chunks of the cleaned K-core dataset. They are LLM-enrichment batches, not model train/test splits.

## 2. LLM Feature Generation

Entrypoint: `scripts/generate_features.py`  
Reusable code: `src/kindle_review_pipeline/features.py`

Purpose:
- read each `split_review_n` directory;
- validate whether `reviewText` is a book review;
- extract `clean_trope`;
- extract allowed `genres`;
- write enriched Spark CSV directories.

Expected inputs:
- `split_review_1` through `split_review_6`;
- `OPENAI_API_KEY`, or the configured `llm_feature_generation.api_key_env`.

Generated outputs:
- `data/interim/output_features_1.csv`
- `data/interim/output_features_2.csv`
- `data/interim/output_features_3.csv`
- `data/interim/output_features_4.csv`
- `data/interim/output_features_5.csv`
- `data/interim/output_features_6.csv`

`output_features_n.csv` is the LLM-enriched version of `split_review_n`. Despite the `.csv` suffix, each output is a Spark directory containing one or more `part-*.csv` files. These are row-level enriched records, not vectorized ML matrices.

## 3. Spark ML Feature Frames

Entrypoint: `scripts/generate_features.py`  
Reusable code: `src/kindle_review_pipeline/features.py` and `src/kindle_review_pipeline/pipelines.py`

Feature meanings:
- `genre_vector`: CountVectorizer encoding of comma-separated LLM genre labels.
- `tfidf_features`: HashingTF/IDF vector of `clean_trope` plus `genre_vector`.
- `reviewText_tfidf_features`: HashingTF/IDF vector of full `reviewText` plus `genre_vector`.
- `word2vec_features`: Word2Vec embedding of trope tokens plus `genre_vector`.

By default, these Spark ML frames are validated in memory. Set `feature_sets.spark_ml_features.write_outputs: true` to persist Parquet frames under `outputs/spark_ml_features`.

## 4. Training And Evaluation

Entrypoint: `scripts/train_models.py`  
Reusable code: `src/kindle_review_pipeline/training.py` and `src/kindle_review_pipeline/evaluation.py`

Purpose:
- load all six `output_features_*` directories;
- filter failed LLM records;
- create chronological per-user train/test splits;
- build ground truth from top-rated test interactions;
- train/evaluate content, Word2Vec, ALS, KNN, and hybrid recommenders.

Generated outputs:
- `outputs/results/full_test_results.json`
- `outputs/results/test_summary.csv`

## 5. Profile Testing

Entrypoint: `scripts/run_profile_testing.py`  
Reusable code: `src/kindle_review_pipeline/profiling.py`

Purpose:
- generate or load synthetic reader profiles;
- convert profile histories into feature-complete Spark rows;
- test recommender behavior on edge-case personas.

Generated outputs:
- `outputs/generated_profiles.json`
- `outputs/test_summary.csv`
- `outputs/full_test_results.json`

This stage is disabled by default in `configs/default.yaml`. Set `profile_testing.enabled: true` to include it in `scripts/run_all.py`.

## Artifact Policy

`data/`, `outputs/`, Spark metadata, model files, cache files, CSV, JSON, and Parquet artifacts are ignored by Git. They can be regenerated from raw data, config, and scripts.

Curated portfolio result artifacts are kept under `examples/results/` and summarized in `docs/results_summary.md`.
