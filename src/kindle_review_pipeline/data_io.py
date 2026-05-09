"""Data loading and writing helpers for the Kindle review pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import List


def numbered_path(prefix: str, index: int, suffix: str = "") -> str:
    """Build a numbered path such as ``split_review_1``."""
    return f"{prefix}{index}{suffix}"


def path_from_base(base_path: str, name: str) -> str:
    """Join a base directory and child name as a string path."""
    return str(Path(base_path) / name)


def get_split_output_prefix(config: dict) -> str:
    """Return the configured split output prefix."""
    base_path = (
        config["paths"].get("split_base_path")
        or config["paths"].get("interim_path")
        or config["paths"].get("base_path", "")
    )
    split_prefix = config["paths"].get("split_output_prefix", "split_review_")
    if base_path:
        return path_from_base(base_path, split_prefix)
    return split_prefix


def get_split_input_path(config: dict, split_index: int | None = None) -> str:
    """Return the configured path for one ``split_review_n`` directory."""
    selected_index = split_index or config.get("preprocessing", {}).get("split_index", 4)
    return numbered_path(get_split_output_prefix(config), selected_index)


def get_split_output_paths(config: dict) -> List[str]:
    """Return configured paths for all ``split_review_n`` directories."""
    prefix = get_split_output_prefix(config)
    num_splits = config.get("splitting", {}).get("num_splits", 6)
    return [numbered_path(prefix, index) for index in range(1, num_splits + 1)]


def get_feature_output_path(config: dict, split_index: int | None = None) -> str:
    """Return the configured path for one ``output_features_n.csv`` directory."""
    selected_index = split_index or config.get("preprocessing", {}).get("split_index", 4)
    base_path = (
        config["paths"].get("feature_base_path")
        or config["paths"].get("interim_path")
        or config["paths"].get("base_path", "")
    )
    output_prefix = config["paths"].get("feature_output_prefix", "output_features_")
    output_suffix = config["paths"].get("feature_output_suffix", ".csv")
    if base_path:
        output_prefix = path_from_base(base_path, output_prefix)
    return numbered_path(output_prefix, selected_index, output_suffix)


def get_feature_output_paths(config: dict) -> List[str]:
    """Return configured paths for the six backward-compatible LLM feature chunks."""
    num_splits = config.get("splitting", {}).get("num_splits", 6)
    return [get_feature_output_path(config, split_index=index) for index in range(1, num_splits + 1)]


def read_kindle_reviews(spark, path: str):
    """Read the raw Kindle reviews CSV with multiline-safe Spark options.

    Parameters
    ----------
    spark:
        Active ``pyspark.sql.SparkSession``.
    path:
        Path to the raw Kindle reviews CSV.
    """
    return spark.read.csv(
        path,
        header=True,
        inferSchema=True,
        multiLine=True,
        escape='"',
        quote='"',
    )


def read_review_split(spark, path: str):
    """Read one split review Spark CSV directory."""
    return spark.read.csv(path, header=True)


def read_enriched_feature_chunks(spark, paths: List[str]):
    """Read LLM-enriched ``output_features_*.csv`` Spark CSV directories.

    These directories contain row-level extracted text features, not Spark ML vectors.
    """
    return (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("escape", '"')
        .csv(paths)
    )


def split_reviews(df, num_splits: int = 6, seed: int = 123):
    """Split a Spark DataFrame into equal random chunks."""
    weights = [1.0] * num_splits
    return df.randomSplit(weights, seed=seed)


def write_review_splits(
    df,
    output_prefix: str = "split_review_",
    num_splits: int = 6,
    seed: int = 123,
    coalesce_parts: int = 1,
) -> List[str]:
    """Write random review chunks as Spark CSV output directories.

    Each split is written as a Spark CSV directory named
    ``{output_prefix}{index}``, for example ``split_review_1``.
    """
    output_paths: List[str] = []
    for index, chunk in enumerate(split_reviews(df, num_splits=num_splits, seed=seed), start=1):
        output_path = f"{output_prefix}{index}"
        chunk.coalesce(coalesce_parts).write.csv(
            output_path,
            header=True,
            mode="overwrite",
        )
        output_paths.append(output_path)
    return output_paths


def write_enriched_features(df, output_path: str, genres_col: str = "genres") -> str:
    """Write an LLM-enriched feature DataFrame as a Spark CSV directory."""
    from pyspark.sql import functions as F

    export_df = df.withColumn(genres_col, F.concat_ws(", ", F.col(genres_col)))
    export_df.write.mode("overwrite").option("header", "true").csv(output_path)
    return output_path
