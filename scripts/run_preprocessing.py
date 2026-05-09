"""Generate cleaned Kindle review split outputs.

This script generates the preprocessing split artifacts:
``split_review_1`` through ``split_review_6``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from kindle_review_pipeline.data_io import get_split_output_prefix
from kindle_review_pipeline.preprocessing import generate_clean_review_splits
from kindle_review_pipeline.spark_session import build_spark_session
from kindle_review_pipeline.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate split_review_1..split_review_6 outputs.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--raw-data",
        default=None,
        help="Override raw Kindle reviews CSV path.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Override output prefix, for example /path/to/split_review_.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_config(args.config)

    raw_data_path = args.raw_data or config["paths"]["raw_data"]
    output_prefix = args.output_prefix or get_split_output_prefix(config)
    splitting_config = config.get("splitting", {})
    cleaning_config = config.get("cleaning", {})

    spark = build_spark_session(
        config,
        app_name="BT4221_Generate_Review_Splits",
        profile="default",
        project_root=PROJECT_ROOT,
    )

    try:
        df_final, output_paths = generate_clean_review_splits(
            spark=spark,
            raw_data_path=raw_data_path,
            output_prefix=output_prefix,
            num_splits=splitting_config.get("num_splits", 6),
            seed=splitting_config.get("seed", 123),
            coalesce_parts=splitting_config.get("coalesce_parts", 1),
            item_min_reviews_exclusive=cleaning_config.get("item_min_reviews_exclusive", 50),
            user_min_reviews=cleaning_config.get("user_min_reviews", 10),
        )
        print(f"Final K-Core dataset size: {df_final.count():,} rows")
        print("Wrote review splits:")
        for output_path in output_paths:
            print(f" - {output_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
