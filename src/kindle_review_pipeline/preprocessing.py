"""Cleaning and preprocessing helpers for Kindle review data."""

from __future__ import annotations

from typing import Iterable, Tuple


DEFAULT_COLUMNS_TO_DROP: Tuple[str, ...] = (
    "summary",
    "unixReviewTime",
    "_c0",
    "reviewerName",
)
DEFAULT_REVIEW_DATE_FORMAT = "MM d, yyyy"


def _spark_functions():
    from pyspark.sql import functions as F

    return F


def is_valid_review_text(value: object, min_length: int = 3) -> bool:
    """Return whether a review text passes the configured quality gate.

    This mirrors the deterministic part of the Spark condition:
    non-null, non-empty after trimming, and at least ``min_length`` characters.
    """
    if value is None:
        return False
    text = str(value)
    return text.strip() != "" and len(text) >= min_length


def filter_review_text_quality(df, text_col: str = "reviewText", min_length: int = 3):
    """Filter null, blank, and very short review text rows."""
    F = _spark_functions()
    return df.filter(
        F.col(text_col).isNotNull()
        & (F.trim(F.col(text_col)) != "")
        & (F.length(F.col(text_col)) >= min_length)
    )


def prune_review_columns(
    df,
    columns_to_drop: Iterable[str] = DEFAULT_COLUMNS_TO_DROP,
):
    """Drop source columns that are not used downstream."""
    return df.drop(*columns_to_drop)


def drop_incomplete_rows(df):
    """Apply the strict global ``dropna`` cleaning step."""
    return df.dropna()


def count_nulls(df):
    """Count nulls for each column using a single Spark aggregation."""
    F = _spark_functions()
    null_exprs = [F.count(F.when(F.col(column).isNull(), column)).alias(column) for column in df.columns]
    return df.select(null_exprs).collect()[0]


def standardize_review_time_and_book_id(
    df,
    date_col: str = "reviewTime",
    source_item_col: str = "asin",
    target_item_col: str = "bookID",
    date_format: str = DEFAULT_REVIEW_DATE_FORMAT,
):
    """Parse review dates and rename the source item identifier to ``bookID``."""
    F = _spark_functions()
    return (
        df.withColumn(date_col, F.to_date(F.col(date_col), date_format))
        .filter(F.col(date_col).isNotNull())
        .withColumnRenamed(source_item_col, target_item_col)
    )


def filter_books_by_review_count(
    df,
    item_col: str = "bookID",
    min_reviews_exclusive: int = 50,
):
    """Keep only books with more than ``min_reviews_exclusive`` reviews."""
    F = _spark_functions()
    keep_books = (
        df.groupBy(item_col)
        .count()
        .filter(F.col("count") > min_reviews_exclusive)
        .select(item_col)
    )
    return df.join(keep_books, on=item_col, how="inner")


def filter_users_by_review_count(
    df,
    user_col: str = "reviewerID",
    min_reviews: int = 10,
):
    """Keep only users with at least ``min_reviews`` reviews."""
    F = _spark_functions()
    keep_users = (
        df.groupBy(user_col)
        .count()
        .filter(F.col("count") >= min_reviews)
        .select(user_col)
    )
    return df.join(keep_users, on=user_col, how="inner")


def build_clean_review_dataset(
    df_raw,
    item_min_reviews_exclusive: int = 50,
    user_min_reviews: int = 10,
):
    """Build the cleaned K-core dataset used to generate review splits.

    Cleaning path: prune columns, drop incomplete rows, parse dates/rename item IDs, filter
    dense books, then filter dense users.
    """
    df_pruned = prune_review_columns(df_raw)
    df_cleaned = drop_incomplete_rows(df_pruned)
    df_temporal = standardize_review_time_and_book_id(df_cleaned)
    df_book_filtered = filter_books_by_review_count(
        df_temporal,
        min_reviews_exclusive=item_min_reviews_exclusive,
    )
    return filter_users_by_review_count(
        df_book_filtered,
        min_reviews=user_min_reviews,
    )


def generate_clean_review_splits(
    spark,
    raw_data_path: str,
    output_prefix: str = "split_review_",
    num_splits: int = 6,
    seed: int = 123,
    coalesce_parts: int = 1,
    item_min_reviews_exclusive: int = 50,
    user_min_reviews: int = 10,
):
    """Read raw reviews, clean them, and write configured split outputs."""
    from kindle_review_pipeline.data_io import read_kindle_reviews, write_review_splits

    df_raw = read_kindle_reviews(spark, raw_data_path)
    df_final = build_clean_review_dataset(
        df_raw,
        item_min_reviews_exclusive=item_min_reviews_exclusive,
        user_min_reviews=user_min_reviews,
    )
    df_final.cache()
    output_paths = write_review_splits(
        df_final,
        output_prefix=output_prefix,
        num_splits=num_splits,
        seed=seed,
        coalesce_parts=coalesce_parts,
    )
    return df_final, output_paths
