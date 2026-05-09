# Results Summary

This project includes a lightweight portfolio snapshot of recommendation results under `examples/results/`.

The results come from synthetic reader profile testing. Each generated profile represents a reader archetype such as mainstream, niche, eclectic, cold-start, power reviewer, trope-specific, or mixed-signal behavior. The evaluation compares recommendation quality across content-based and collaborative/hybrid signals.

For the population-level model evaluation, behavioural collaborative filtering outperformed pure semantic content filtering on the sparse Kindle subset:

| Model family | Recall@50 | NDCG@50 | Runtime |
| --- | ---: | ---: | ---: |
| Best content-based model | 0.0917 | 0.0379 | 30 min |
| ALS matrix factorisation | 0.0823 | 0.0297 | 8 min |
| Item-based CF with KNN | 0.2688 | 0.1302 | 3 min |
| User-based CF with KNN | 0.2371 | 0.1113 | 3 min |
| Item-based CF with popularity/recency boosting | 0.2710 | 0.1316 | 3 min |
| Full hybrid model | 0.1609 | 0.0752 | 6 min |

The interpretation is not that LLM features are useless. Rather, for this dataset, item co-occurrence was the strongest ranking signal, while LLM-derived tropes were more valuable for cold-start and long-tail recommendation cases.

## Included Artifacts

- `examples/results/test_summary.csv`: compact per-archetype metrics.
- `examples/results/full_test_results.json`: detailed recommendation results, diagnostics, and top recommendations.
- `examples/results/generated_profiles.json`: synthetic reader profiles used for profile testing.

These are curated portfolio artifacts. Full runtime outputs still belong under `outputs/` and are ignored by Git.

## Summary Metrics

From `examples/results/test_summary.csv`:

| Metric | Mean | Min | Max |
| --- | ---: | ---: | ---: |
| CBF similarity delta | 0.2146 | 0.1655 | 0.2828 |
| CF Recall@10 | 0.2429 | 0.0000 | 0.8750 |
| CF NDCG@10 | 0.2831 | 0.0000 | 0.9157 |
| CF Recall@50 | 0.8259 | 0.2500 | 1.0000 |
| CF NDCG@50 | 0.5124 | 0.0695 | 0.9776 |

The strongest profile in this run was the eclectic reader, with Recall@10 of `0.875` and Recall@50 of `1.0`.

## Interpretation

- The positive CBF delta across all archetypes indicates that content-based recommendations were more similar to profile preferences than random catalogue samples.
- Recall@50 is high for most archetypes, which suggests the hybrid collaborative candidate set can recover many relevant items when the recommendation list is allowed to be broader.
- Cold-start and negative-rater profiles are harder cases, as expected. They have limited or noisy positive preference history, which weakens collaborative filtering.
- These synthetic profile results complement the population-level finding: CF is stronger overall, but content signals remain useful when behavioural history is sparse.
- The profile-testing setup is best read as a behavioral stress test rather than a production benchmark.

## Group Project Note

This repository is the public-facing portfolio version of a group project pipeline. The codebase presents the pipeline implementation and curated result artifacts.
