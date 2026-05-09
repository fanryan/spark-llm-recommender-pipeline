"""Generate LLM-enriched and Spark ML feature artifacts for Kindle reviews."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from kindle_review_pipeline.data_io import (
    get_feature_output_paths,
    get_split_output_paths,
    read_review_split,
)
from kindle_review_pipeline.features import describe_feature_sets, generate_llm_enriched_features
from kindle_review_pipeline.pipelines import build_modeling_feature_frames
from kindle_review_pipeline.spark_session import build_spark_session
from kindle_review_pipeline.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate output_features_1.csv..output_features_6.csv and validate Spark ML features."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write train/test/ground-truth feature frames as Parquet using feature_sets.spark_ml_features.output_base_path.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Do not generate missing output_features_*.csv directories; only run Spark ML validation.",
    )
    parser.add_argument(
        "--overwrite-llm",
        action="store_true",
        help="Regenerate output_features_*.csv directories even if they already exist.",
    )
    parser.add_argument(
        "--skip-spark-ml-validation",
        action="store_true",
        help="Skip building/counting downstream Spark ML feature frames after output_features generation.",
    )
    parser.add_argument(
        "--skip-word2vec",
        action="store_true",
        help="Skip Word2Vec feature generation.",
    )
    return parser.parse_args()


def _missing(paths):
    return [Path(path) for path in paths if not Path(path).exists()]


def _validate_inputs(paths, label):
    missing = _missing(paths)
    if missing:
        formatted = "\n".join(f" - {path}" for path in missing)
        raise FileNotFoundError(f"Missing required {label} path(s):\n{formatted}")


def _ensure_api_key(llm_config: dict) -> None:
    env_name = llm_config.get("api_key_env", "OPENAI_API_KEY")
    if not os.environ.get(env_name):
        raise RuntimeError(
            f"{env_name} must be set to generate output_features_*.csv. "
            "Use --skip-llm only when those outputs already exist."
        )


def generate_missing_llm_outputs(spark, config: dict, overwrite: bool = False) -> None:
    """Generate the six LLM-enriched feature directories."""
    feature_set_config = config.get("feature_sets", {}).get("llm_enriched_review_features", {})
    llm_config = config.get("llm_feature_generation", {})
    split_paths = get_split_output_paths(config)
    feature_paths = get_feature_output_paths(config)

    _validate_inputs(split_paths, "split_review")

    should_generate = overwrite or feature_set_config.get("overwrite_outputs", False)
    missing_outputs = _missing(feature_paths)
    if not should_generate and not missing_outputs:
        print("All output_features_*.csv directories already exist; leaving them untouched.")
        return

    if not feature_set_config.get("generate_missing", True) and not should_generate:
        _validate_inputs(feature_paths, "output_features")
        return

    _ensure_api_key(llm_config)

    for index, (split_path, feature_path) in enumerate(zip(split_paths, feature_paths), start=1):
        exists = Path(feature_path).exists()
        if exists and not should_generate:
            print(f"Skipping existing output_features_{index}.csv: {feature_path}")
            continue

        print(f"Generating output_features_{index}.csv from {split_path}")
        split_df = read_review_split(spark, split_path)
        generated_df = generate_llm_enriched_features(
            split_df,
            output_path=feature_path,
            model=llm_config.get("model", "gpt-4o-mini"),
            temperature=llm_config.get("temperature", 0),
            batch_size=llm_config.get("batch_size", 10),
            sleep_seconds=llm_config.get("sleep_seconds", 5),
            total_partitions=llm_config.get("total_partitions", 4),
            allowed_genres=llm_config.get("allowed_genres"),
        )
        print(f" - wrote {feature_path} ({generated_df.count():,} rows)")


def main() -> None:
    args = parse_args()

    config = load_config(args.config)
    feature_config = config.get("feature_sets", {}).get("spark_ml_features", {})
    feature_paths = get_feature_output_paths(config)
    include_word2vec = feature_config.get("include_word2vec", True) and not args.skip_word2vec
    write_outputs = args.write or feature_config.get("write_outputs", False)

    if not args.skip_llm:
        feature_set_config = config.get("feature_sets", {}).get("llm_enriched_review_features", {})
        should_generate = args.overwrite_llm or feature_set_config.get("overwrite_outputs", False)
        missing_outputs = _missing(feature_paths)
        if should_generate or missing_outputs:
            _ensure_api_key(config.get("llm_feature_generation", {}))

    spark = build_spark_session(
        config,
        app_name="BT4221_Generate_Features",
        profile="llm_feature_generation",
        project_root=PROJECT_ROOT,
    )

    try:
        if not args.skip_llm:
            generate_missing_llm_outputs(spark, config, overwrite=args.overwrite_llm)
        _validate_inputs(feature_paths, "output_features")

        if args.skip_spark_ml_validation or not feature_config.get("validate_after_generation", True):
            print("\nSpark ML feature validation skipped.")
            return

        print("Input LLM-enriched feature chunks:")
        for feature_path in feature_paths:
            print(f" - {feature_path}")

        print("\nFeature set meanings:")
        for description in describe_feature_sets():
            print(f" - {description}")

        result = build_modeling_feature_frames(
            spark=spark,
            feature_paths=feature_paths,
            include_word2vec=include_word2vec,
        )

        print("\nGenerated Spark ML feature frames:")
        print(f" - df rows:       {result.df.count():,}")
        print(f" - df_train rows: {result.df_train.count():,}")
        print(f" - df_test rows:  {result.df_test.count():,}")
        print(f" - gt_df users:   {result.gt_df.count():,}")

        if write_outputs:
            output_base = feature_config.get("output_base_path")
            if not output_base:
                raise ValueError("feature_sets.spark_ml_features.output_base_path must be configured to write outputs.")
            result.df_train.write.mode("overwrite").parquet(str(Path(output_base) / "train"))
            result.df_test.write.mode("overwrite").parquet(str(Path(output_base) / "test"))
            result.gt_df.write.mode("overwrite").parquet(str(Path(output_base) / "ground_truth"))
            print(f"\nWrote Spark ML feature frames under: {output_base}")
        else:
            print("\nNo Parquet outputs written. Use --write to persist generated Spark ML feature frames.")
    finally:
        spark.stop()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[generate_features] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
