# Project Context

This repository is the portfolio-ready codebase for the group project:

**Empowering Digital Readers: An Agentic Big Data Pipeline for Trope-Based Book Discovery and Narrative Alignment**

The original project explored whether LLM-extracted narrative features could improve recommendation quality for Kindle books when traditional user-item interaction data is sparse.

## Problem

Kindle recommendation data has two major limitations:

- Star ratings show whether a reader liked a book, but not why.
- Broad metadata such as genre is too coarse to capture narrative preferences such as slow-burn romance, enemies-to-lovers, dystopian world-building, or character redemption arcs.

The project therefore combines behavioural recommendation signals with semantic features extracted from unstructured review text.

## Dataset

The project uses the UCSD Amazon Kindle review dataset:

- 982,619 raw review records
- 9 source columns
- approximately 701.88 MB
- review period spanning 1996 to 2014

After Spark cleaning and K-core filtering, the modelling dataset is reduced to:

- 102,784 high-signal interactions
- 5,174 users
- 2,836 books
- matrix density improved from roughly 0.04% to 0.70%

This filtering is intentional. It reduces noisy long-tail interactions and gives the recommender enough repeated user/book signal to evaluate collaborative filtering.

## Pipeline Design

The pipeline uses Spark for distributed preprocessing and model feature generation:

- Spark DataFrames for cleaning, date parsing, column pruning, and K-core filtering
- Spark `randomSplit` for six LLM-enrichment batches
- Spark Window functions for chronological user-level train/test splits
- Spark ML `CountVectorizer`, `HashingTF`, `IDF`, `Word2Vec`, and `VectorAssembler`
- Spark ML ALS and custom KNN-style collaborative filtering
- Spark checkpointing to avoid repeated DAG recomputation during iterative stages

The LLM layer uses LangGraph and structured Pydantic outputs:

- a validator node filters non-narrative or irrelevant reviews;
- an extractor node maps valid review text into controlled genres and a one-sentence trope;
- synthetic profile generation creates edge-case reader archetypes for stress testing.

## Distributed Computing Considerations

The most important engineering constraints were:

- LLM API calls are high-latency and rate-limited.
- Spark can parallelise data processing faster than external APIs can respond.
- Content-based recommendation requires expensive user-profile to item-catalogue scoring.

The pipeline addresses these constraints through:

- partition-level LLM client initialisation;
- asynchronous batching inside each Spark partition;
- configurable API throttling;
- Spark-native vector transformations;
- native SQL higher-order functions for cosine scoring where possible;
- broadcast joins and checkpointing for expensive recommendation stages.

This is a batch data engineering and ML pipeline. The repo is designed to demonstrate reproducible Spark pipeline structure, not online low-latency recommendation serving.

## Main Findings

The project evaluation found a gap between semantic and behavioural signals:

- Best content-based model: Recall@50 = 0.0917, NDCG@50 = 0.0379
- Item-based CF with KNN: Recall@50 = 0.2688, NDCG@50 = 0.1302
- Item-based CF with popularity/recency boosting: Recall@50 = 0.2710, NDCG@50 = 0.1316
- ALS: Recall@50 = 0.0823, NDCG@50 = 0.0297
- Full hybrid model: Recall@50 = 0.1609, NDCG@50 = 0.0752

The main interpretation is that item co-occurrence was stronger than extracted semantic tropes for this sparse Kindle subset. LLM tropes were still useful for cold-start and long-tail discovery, where collaborative filtering cannot rely on prior interaction history.

## Limitations

Key limitations:

- The source data lacks rich book metadata such as author, publisher, series, publication date, and canonical genre taxonomy.
- Extracted tropes can be too generic, causing content vectors to collapse around similar themes.
- LLM inference is expensive and slow at large scale.
- Content-based scoring can require large cross-join candidate spaces.
- The evaluation is batch/offline and does not represent an online serving architecture.

## Repository Scope

This repository focuses on the pipeline implementation:

- reproducible scripts;
- reusable package modules;
- config-driven paths and parameters;
- cleaned documentation;
- curated result artifacts under `examples/results/`;
- tests for deterministic helper logic.
