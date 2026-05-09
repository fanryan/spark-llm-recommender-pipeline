# Profile Testing

## What A Generated Profile Is

A generated profile is a synthetic Kindle reader used to stress-test the recommender. Each profile contains:

- a synthetic `reviewerID`;
- a persona and activity level;
- a reading history made from real catalogue `bookID` values;
- ratings for those books;
- genre labels and trope descriptions;
- an `edge_case_tested` explanation.

The default profile set contains eight archetypes: mainstream, niche, eclectic, negative rater, cold-start, power reviewer, trope-specific, and mixed-signal users.

## Required Inputs

The script requires:

- the six LLM-enriched review chunks: `output_features_1.csv` through `output_features_6.csv`;
- `configs/default.yaml`;
- a working Spark environment;
- `OPENAI_API_KEY` for generating new profiles, unless `profile_testing.api_key_env` is changed.

To skip LLM generation, pass an existing `generated_profiles.json` with `--use-existing-profiles`.

## Outputs

The profile testing flow creates:

- `generated_profiles.json`: synthetic user profiles;
- `test_summary.csv`: per-archetype summary metrics;
- `full_test_results.json`: full CBF/CF test details and diagnostics.

By default, outputs are written to `outputs/`. Set `profile_testing.copy_outputs_to_base_path: true` only if you need extra copies at `paths.base_path`.

## How To Run

Generate new profiles and run tests:

```bash
OPENAI_API_KEY=... python scripts/run_profile_testing.py --config configs/default.yaml
```

Reuse existing generated profiles:

```bash
python scripts/run_profile_testing.py \
  --config configs/default.yaml \
  --use-existing-profiles outputs/generated_profiles.json
```

Override the output directory:

```bash
python scripts/run_profile_testing.py \
  --config configs/default.yaml \
  --output-dir outputs/profile_testing
```
