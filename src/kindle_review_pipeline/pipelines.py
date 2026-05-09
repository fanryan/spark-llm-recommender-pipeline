"""Reusable Spark pipeline orchestration for feature generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class FeaturePipelineResult:
    """Container for generated Spark ML feature DataFrames and fitted models."""

    df: object
    df_train: object
    df_test: object
    gt_df: object
    genre_model: object
    tfidf_model: object
    w2v_model: Optional[object] = None


def temporal_train_test_split(
    df,
    user_col: str = "reviewerID",
    time_col: str = "reviewTime",
    train_fraction: float = 0.8,
):
    """Split each user's interactions chronologically."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    user_rank_window = Window.partitionBy(user_col).orderBy(F.col(time_col))
    user_count_window = Window.partitionBy(user_col)

    df_ranked = (
        df.withColumn("temporal_rank", F.row_number().over(user_rank_window))
        .withColumn("total_reviews", F.count("*").over(user_count_window))
    )
    df_train = df_ranked.filter(
        F.col("temporal_rank") <= (F.col("total_reviews") * train_fraction).cast("int")
    ).drop("temporal_rank", "total_reviews")
    df_test = df_ranked.filter(
        F.col("temporal_rank") > (F.col("total_reviews") * train_fraction).cast("int")
    ).drop("temporal_rank", "total_reviews")
    return df_train, df_test


def build_ground_truth(
    df_test,
    user_col: str = "reviewerID",
    item_col: str = "bookID",
    rating_col: str = "overall",
    max_items_per_user: int = 50,
):
    """Build top-rated test-set ground truth for top-K recommendation metrics."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    window_gt = Window.partitionBy(user_col).orderBy(F.col(rating_col).desc())
    return (
        df_test.withColumn("rank", F.row_number().over(window_gt))
        .filter(F.col("rank") <= max_items_per_user)
        .groupBy(user_col)
        .agg(F.collect_list(item_col).alias("gt_list"))
    )


def load_feature_input(spark, feature_paths):
    """Load and filter the six LLM-enriched feature chunks for Spark ML."""
    from kindle_review_pipeline.data_io import read_enriched_feature_chunks
    from kindle_review_pipeline.features import filter_valid_enriched_reviews

    return filter_valid_enriched_reviews(read_enriched_feature_chunks(spark, feature_paths))


def build_modeling_feature_frames(
    spark,
    feature_paths,
    include_word2vec: bool = True,
):
    """Build reusable Spark ML feature frames consumed by training.

    This performs feature-frame generation only. It does not train recommenders, tune models, or evaluate ALS.
    """
    from kindle_review_pipeline.features import (
        add_genre_features,
        add_word2vec_features,
        fit_trope_tfidf_features,
    )

    df = load_feature_input(spark, feature_paths)
    df, genre_model = add_genre_features(df)
    df_train, df_test = temporal_train_test_split(df)
    gt_df = build_ground_truth(df_test).cache()
    tfidf_model, df_train, df_test = fit_trope_tfidf_features(df_train, df_test)

    w2v_model = None
    if include_word2vec:
        w2v_model, df_train = add_word2vec_features(df_train)

    return FeaturePipelineResult(
        df=df,
        df_train=df_train,
        df_test=df_test,
        gt_df=gt_df,
        genre_model=genre_model,
        tfidf_model=tfidf_model,
        w2v_model=w2v_model,
    )
