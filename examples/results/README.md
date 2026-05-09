# Portfolio Result Artifacts

These files are lightweight example outputs from the recommender evaluation and synthetic profile testing flow.

- `test_summary.csv`: compact per-archetype summary table used for portfolio review.
- `full_test_results.json`: detailed profile-test metrics and recommendation diagnostics.
- `generated_profiles.json`: synthetic reader profiles used to stress-test recommendation behavior.

Runtime outputs are still written to `outputs/` and ignored by Git. This folder keeps a curated snapshot so reviewers can see representative results without rerunning the full LLM-backed pipeline.
