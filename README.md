# Kindle Review Distributed Recommender Pipeline

An end-to-end data engineering and machine learning pipeline for Amazon Kindle reviews. The project uses Apache Spark to process review data at scale, enriches unstructured text with LLM-generated narrative signals, builds distributed ML features, and evaluates recommender models.

This repository is the portfolio-ready codebase for the group project **Empowering Digital Readers: An Agentic Big Data Pipeline for Trope-Based Book Discovery and Narrative Alignment**.

The main entrypoint is:

```bash
python scripts/run_all.py --config configs/default.yaml
```

## What The Pipeline Does

1. Loads raw Kindle review data from CSV.
2. Cleans reviews and applies K-core filtering to keep dense user/item interactions.
3. Writes six Spark CSV batch directories, `split_review_1` through `split_review_6`.
4. Enriches each batch with LLM-extracted book features:
   - `clean_trope`: a short narrative trope/theme from the review text;
   - `genres`: controlled genre labels.
5. Writes six enriched Spark CSV directories, `output_features_1.csv` through `output_features_6.csv`.
6. Builds Spark ML features from genres, extracted tropes, and review text.
7. Trains and evaluates recommender models.
8. Optionally runs synthetic profile tests for edge-case reader behavior.

The original dataset contains 982,619 Kindle review records and is approximately 701.88 MB. After Spark cleaning and K-core filtering, the modelling dataset contains 102,784 high-signal interactions.

## Data Engineering Focus

This repository is structured as a pipeline-first Spark project.

- **Distributed ETL:** cleaning, date parsing, filtering, and split generation run with PySpark DataFrames.
- **Batch processing:** expensive LLM enrichment is partitioned into six reproducible batch outputs.
- **Partition-aware LLM processing:** LLM clients are initialised per Spark partition and requests are batched asynchronously to respect API rate limits.
- **Spark-native feature engineering:** CountVectorizer, HashingTF, IDF, Word2Vec, VectorAssembler, ALS, Window functions, checkpointing, and Spark SQL scoring are used across the pipeline.
- **Config-driven execution:** paths, Spark runtime settings, LLM parameters, model lists, and output locations are defined in `configs/default.yaml`.
- **Fail-fast orchestration:** `scripts/run_all.py` validates required inputs before each stage.
- **Reusable modules:** pipeline logic lives under `src/kindle_review_pipeline/`.
- **Artifact hygiene:** raw data, generated outputs, Spark metadata, checkpoints, and model artifacts are kept out of Git.

## Tech Stack

- Python 3.10+
- Apache Spark / PySpark
- Spark MLlib
- LangChain, LangGraph, and OpenAI for structured LLM extraction
- PyYAML for configuration
- pytest for validation

## Concepts Demonstrated

- Distributed data cleaning and feature engineering
- Recommender-system K-core filtering
- Partitioned batch artifacts
- LLM-based enrichment of unstructured text
- Spark ML pipelines: CountVectorizer, HashingTF, IDF, Word2Vec, VectorAssembler
- Temporal train/test splitting by user
- Top-K recommender evaluation with Recall@K and NDCG@K
- ALS collaborative filtering
- Item/user KNN recommendation
- Hybrid popularity and recency scoring
- Reproducible command-line orchestration

## Key Findings

The project evaluation found that behavioural collaborative filtering was stronger than pure LLM-derived content features on this sparse Kindle subset:

- Best content-based model: Recall@50 = `0.0917`, NDCG@50 = `0.0379`
- Item-based CF with KNN: Recall@50 = `0.2688`, NDCG@50 = `0.1302`
- Item-based CF with popularity/recency boosting: Recall@50 = `0.2710`, NDCG@50 = `0.1316`
- ALS: Recall@50 = `0.0823`, NDCG@50 = `0.0297`
- Full hybrid model: Recall@50 = `0.1609`, NDCG@50 = `0.0752`

The main takeaway is that item co-occurrence provided the strongest ranking signal, while LLM-extracted tropes remained useful for cold-start and long-tail discovery where collaborative filtering has little interaction history.

## Project Structure

```text
configs/
  default.yaml                  # Paths, Spark settings, LLM params, model config

docs/
  project_context.md            # Project background, findings, and limitations
  pipeline_overview.md          # Stage-by-stage pipeline map
  profile_testing.md            # Synthetic profile testing docs
  results_summary.md            # Curated portfolio results summary

examples/
  results/                      # Lightweight portfolio result artifacts

scripts/
  run_all.py                    # End-to-end orchestrator
  run_preprocessing.py          # Clean raw data and generate split_review_*
  generate_features.py          # Generate output_features_* and Spark ML features
  train_models.py               # Train/evaluate recommenders
  run_profile_testing.py        # Optional synthetic profile tests

src/kindle_review_pipeline/
  data_io.py                    # Loading, writing, and path helpers
  preprocessing.py              # Cleaning and split generation
  features.py                   # LLM enrichment and Spark ML feature helpers
  pipelines.py                  # Shared feature-frame orchestration
  training.py                   # Model training functions
  evaluation.py                 # Metrics and result persistence
  profiling.py                  # Synthetic profile generation/testing
  spark_session.py              # Config-driven Spark session creation
  utils.py                      # Config helpers

tests/
  test_*.py                     # Unit tests
```

## Setup

Use Python 3.10+ with Java available for PySpark.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

LLM feature generation requires an OpenAI API key:

```bash
export OPENAI_API_KEY=...
```

Place the raw Kindle reviews CSV here:

```text
data/raw/kindle_reviews.csv
```

Dataset source: [Kaggle Kindle Reviews](https://www.kaggle.com/datasets/bharadwaj6/kindle-reviews)

Download the dataset, place the CSV at the path above, or update `paths.raw_data` in `configs/default.yaml`.

Check the local environment before running the expensive stages:

```bash
python scripts/check_setup.py --config configs/default.yaml
python scripts/check_setup.py --config configs/default.yaml --require-llm
```

## Running

Full pipeline:

```bash
python scripts/run_all.py --config configs/default.yaml
```

The full run expects:

- `data/raw/kindle_reviews.csv` to exist locally;
- Java to be available for Spark;
- Python dependencies installed from `requirements.txt`;
- `OPENAI_API_KEY` set for the LLM feature-generation stage.

Run individual stages:

```bash
python scripts/run_preprocessing.py --config configs/default.yaml
python scripts/generate_features.py --config configs/default.yaml
python scripts/train_models.py --config configs/default.yaml
python scripts/run_profile_testing.py --config configs/default.yaml
```

Stage controls:

```bash
python scripts/run_all.py --config configs/default.yaml --skip-preprocessing
python scripts/run_all.py --config configs/default.yaml --skip-features
python scripts/run_all.py --config configs/default.yaml --skip-training
python scripts/run_all.py --config configs/default.yaml --skip-profiling
```

Skip flags reuse existing artifacts. If a skipped stage's outputs are needed and missing, the pipeline fails fast with the missing paths.

Profile testing is disabled by default because it is an optional LLM-backed evaluation stage. To include it:

```yaml
profile_testing:
  enabled: true
```

## Expected End-To-End Outputs

After a successful full run, the main outputs are:

```text
data/interim/split_review_1 ... split_review_6
data/interim/output_features_1.csv ... output_features_6.csv
outputs/results/full_test_results.json
outputs/results/test_summary.csv
```

The `output_features_*.csv` paths are Spark CSV directories, not single files. This is expected Spark behavior.

## Generated Artifacts

Generated locally and ignored by Git:

- `data/interim/split_review_1` through `split_review_6`
- `data/interim/output_features_1.csv` through `output_features_6.csv`
- `outputs/results/full_test_results.json`
- `outputs/results/test_summary.csv`
- optional profile-testing outputs under `outputs/`
- Spark checkpoints, `_SUCCESS`, checksum files, warehouses, and caches

Raw data under `data/raw/` is also ignored by default because the source dataset can be large.

Do not commit generated artifacts. A clean portfolio push should include code, configs, tests, and docs, but not `data/interim/`, `outputs/`, Spark caches, or the raw CSV.

## Portfolio Results

Curated result artifacts are included under `examples/results/`:

- `test_summary.csv`
- `full_test_results.json`
- `generated_profiles.json`

See `docs/results_summary.md` for the metric summary and interpretation. These files are intentionally separated from runtime `outputs/` so reviewers can inspect representative results without rerunning the full LLM-backed pipeline.

This repository is the public-facing portfolio version of the group project pipeline. It focuses on the implementation, reproducible run path, and curated result artifacts.

## Project Context

This project was completed as part of a group project. For the project background, methodology, findings, and limitations, see `docs/project_context.md`.

## Verification

```bash
python scripts/check_setup.py --config configs/default.yaml
python -m compileall scripts src tests
python -m pytest
```

## Reviewer Entry Points

- Start with `scripts/run_all.py` for orchestration.
- Read `configs/default.yaml` for paths and runtime parameters.
- Read `src/kindle_review_pipeline/` for reusable pipeline logic.
- Read `docs/project_context.md` for project framing, findings, and limitations.
- Read `docs/pipeline_overview.md` for the stage-by-stage map.
