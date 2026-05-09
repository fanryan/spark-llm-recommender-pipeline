"""Training helpers for the Kindle review recommender experiments.

The functions here define reusable training boundaries for recommender
experiments without changing Spark ML parameters, split behavior, labels,
or top-K metrics.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping

from kindle_review_pipeline.evaluation import DEFAULT_K_VALUES, evaluate_recommendations


def load_features(spark, config: Mapping):
    """Load enriched chunks and build the shared train/test feature context."""
    from kindle_review_pipeline.data_io import get_feature_output_paths
    from kindle_review_pipeline.pipelines import build_modeling_feature_frames

    feature_paths = get_feature_output_paths(config)
    include_word2vec = (
        config.get("feature_sets", {})
        .get("spark_ml_features", {})
        .get("include_word2vec", True)
    )
    return build_modeling_feature_frames(
        spark=spark,
        feature_paths=feature_paths,
        include_word2vec=include_word2vec,
    )


def _spark_functions():
    from pyspark.sql import functions as F

    return F


def _pool_vectors(df, group_col: str, feature_col: str, output_col: str, pooling: str):
    from pyspark.ml.stat import Summarizer

    F = _spark_functions()
    if pooling == "mean":
        agg = Summarizer.mean(F.col(feature_col)).alias(output_col)
    elif pooling == "max":
        agg = Summarizer.max(F.col(feature_col)).alias(output_col)
    else:
        raise ValueError(f"Unsupported pooling: {pooling}")
    return df.groupBy(group_col).agg(agg).cache()


def _content_recommendations(
    spark,
    df_train,
    feature_col: str,
    book_pooling: str,
    user_pooling: str,
    positive_threshold: float = 4.0,
    top_n: int = 50,
):
    """Train a content profile model and return top-N recommendation lists."""
    from pyspark.ml.feature import Normalizer
    from pyspark.ml.functions import vector_to_array
    from pyspark.ml.linalg import Vectors
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    book_profiles_df = _pool_vectors(
        df_train,
        group_col="bookID",
        feature_col=feature_col,
        output_col="book_vector",
        pooling=book_pooling,
    )
    user_profiles_df = _pool_vectors(
        df_train.filter(F.col("overall") >= positive_threshold),
        group_col="reviewerID",
        feature_col=feature_col,
        output_col="user_vector",
        pooling=user_pooling,
    )

    books_data = book_profiles_df.select("bookID", "book_vector").collect()
    book_ids = [row.bookID for row in books_data]

    import numpy as np

    book_vecs = np.array([row.book_vector.toArray() for row in books_data])
    norms = np.linalg.norm(book_vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    book_vecs_norm = book_vecs / norms

    normalizer = Normalizer(inputCol="user_vector", outputCol="user_vector_norm", p=2.0)
    user_profiles_norm = normalizer.transform(user_profiles_df).select("reviewerID", "user_vector_norm")

    book_rows = [(book_ids[i], Vectors.dense(book_vecs_norm[i])) for i in range(len(book_ids))]
    book_df_norm = spark.createDataFrame(book_rows, ["bookID_cand", "book_vector_cand"])

    scored_recs = user_profiles_norm.hint("broadcast").join(book_df_norm.hint("broadcast"))
    scored_recs = scored_recs.withColumn("u_arr", vector_to_array("user_vector_norm")).withColumn(
        "b_arr", vector_to_array("book_vector_cand")
    )
    scored_recs = scored_recs.withColumn(
        "dot_product",
        F.expr("aggregate(zip_with(u_arr, b_arr, (x, y) -> x * y), 0.0D, (acc, x) -> acc + x)"),
    )

    rank_window = Window.partitionBy("reviewerID").orderBy(F.col("dot_product").desc())
    return (
        scored_recs.withColumn("rank", F.row_number().over(rank_window))
        .filter(F.col("rank") <= top_n)
        .groupBy("reviewerID")
        .agg(F.collect_list("bookID_cand").alias("rec_list"))
    )


def _review_text_tfidf_context(feature_context):
    from kindle_review_pipeline.features import fit_review_text_tfidf_features

    model, df_train, df_test = fit_review_text_tfidf_features(
        feature_context.df_train,
        feature_context.df_test,
    )
    return model, df_train, df_test


def _train_als(spark, feature_context, k_values: Iterable[int]):
    return _train_als_with_config(spark, feature_context, k_values, {})


def _train_als_with_config(spark, feature_context, k_values: Iterable[int], config: Mapping):
    from pyspark.ml import Pipeline
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.feature import StringIndexer
    from pyspark.ml.recommendation import ALS
    from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.sql.types import ArrayType, DoubleType

    indexer_user = StringIndexer(inputCol="reviewerID", outputCol="user_idx", handleInvalid="keep")
    indexer_book = StringIndexer(inputCol="bookID", outputCol="item_idx", handleInvalid="keep")
    indexing_pipeline = Pipeline(stages=[indexer_user, indexer_book])
    indexing_model = indexing_pipeline.fit(feature_context.df_train)

    train_indexed = indexing_model.transform(feature_context.df_train)
    test_indexed = indexing_model.transform(feature_context.df_test)

    train_indexed = train_indexed.checkpoint()
    test_indexed = test_indexed.checkpoint()

    als_config = config.get("als", {})

    als = ALS(
        maxIter=als_config.get("max_iter", 10),
        userCol="user_idx",
        itemCol="item_idx",
        ratingCol="overall",
        coldStartStrategy="drop",
        implicitPrefs=False,
    )
    als_evaluator = RegressionEvaluator(
        metricName="rmse",
        labelCol="overall",
        predictionCol="prediction",
    )
    als_grid = (
        ParamGridBuilder()
        .addGrid(als.rank, als_config.get("rank_values", [64, 128]))
        .addGrid(als.regParam, als_config.get("reg_param_values", [0.01, 0.1]))
        .build()
    )
    als_tvs = TrainValidationSplit(
        estimator=als,
        estimatorParamMaps=als_grid,
        evaluator=als_evaluator,
        trainRatio=als_config.get("train_ratio", 0.8),
    )
    als_tvs_model = als_tvs.fit(train_indexed)
    als_best = als_tvs_model.bestModel

    user_recs = als_best.recommendForAllUsers(als_config.get("recommendation_count", 50))
    window_gt = Window.partitionBy("user_idx").orderBy(F.col("overall").desc())
    gt_als = (
        test_indexed.withColumn("rank", F.row_number().over(window_gt))
        .filter(F.col("rank") <= 50)
        .groupBy("user_idx")
        .agg(F.collect_list("item_idx").alias("gt_list"))
    )

    @F.udf(returnType=ArrayType(DoubleType()))
    def extract_rec_ids(recs):
        return [float(row.item_idx) for row in recs]

    eval_als_df = user_recs.join(gt_als, "user_idx").withColumn(
        "rec_list", extract_rec_ids("recommendations")
    )
    metrics = evaluate_recommendations(
        eval_als_df,
        ground_truth_df=None,
        user_col="user_idx",
        k_values=k_values,
    )
    return {
        "model": als_best,
        "indexing_model": indexing_model,
        "metrics": metrics,
        "params": {
            "rank": als_best.rank,
            "regParam": als_best._java_obj.parent().getRegParam(),
        },
    }


def _evaluate_spark_knn(train_df, test_df, k_values, mode="item"):
    from pyspark.ml.feature import StringIndexer
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType

    import numpy as np

    indexer_user = StringIndexer(inputCol="reviewerID", outputCol="u_idx", handleInvalid="keep").fit(train_df)
    indexer_book = StringIndexer(inputCol="bookID", outputCol="i_idx", handleInvalid="keep").fit(train_df)

    train_idx = indexer_book.transform(indexer_user.transform(train_df))
    u_count = len(indexer_user.labelsArray[0])
    i_count = len(indexer_book.labelsArray[0])
    test_idx = indexer_book.transform(indexer_user.transform(test_df)).filter(
        (F.col("u_idx") < u_count) & (F.col("i_idx") < i_count)
    )

    if mode == "item":
        item_norms = train_idx.groupBy("i_idx").agg(F.sqrt(F.sum(F.pow("overall", 2))).alias("norm"))
        normalized = train_idx.join(item_norms, "i_idx").withColumn("rating_n", F.col("overall") / F.col("norm"))
        similarity = (
            normalized.alias("a")
            .join(normalized.alias("b"), F.col("a.u_idx") == F.col("b.u_idx"))
            .filter(F.col("a.i_idx") != F.col("b.i_idx"))
            .groupBy(F.col("a.i_idx").alias("i1"), F.col("b.i_idx").alias("i2"))
            .agg(F.sum(F.col("a.rating_n") * F.col("b.rating_n")).alias("sim"))
        )
        scores = (
            train_idx.alias("r")
            .join(similarity.alias("s"), F.col("r.i_idx") == F.col("s.i1"))
            .groupBy("u_idx", F.col("s.i2").alias("i_idx"))
            .agg(F.sum(F.col("r.overall") * F.col("s.sim")).alias("score"))
        )
    else:
        user_norms = train_idx.groupBy("u_idx").agg(F.sqrt(F.sum(F.pow("overall", 2))).alias("norm"))
        normalized = train_idx.join(user_norms, "u_idx").withColumn("rating_n", F.col("overall") / F.col("norm"))
        similarity = (
            normalized.alias("a")
            .join(normalized.alias("b"), F.col("a.i_idx") == F.col("b.i_idx"))
            .filter(F.col("a.u_idx") != F.col("b.u_idx"))
            .groupBy(F.col("a.u_idx").alias("u1"), F.col("b.u_idx").alias("u2"))
            .agg(F.sum(F.col("a.rating_n") * F.col("b.rating_n")).alias("sim"))
        )
        scores = (
            similarity.alias("s")
            .join(train_idx.alias("r"), F.col("s.u2") == F.col("r.u_idx"))
            .groupBy(F.col("s.u1").alias("u_idx"), F.col("r.i_idx").alias("i_idx"))
            .agg(F.sum(F.col("s.sim") * F.col("r.overall")).alias("score"))
        )

    scores = scores.join(train_idx.select("u_idx", "i_idx"), ["u_idx", "i_idx"], "left_anti")
    window = Window.partitionBy("u_idx").orderBy(F.desc("score"))
    ranked_preds = scores.withColumn("rank", F.row_number().over(window))
    ground_truth = test_idx.groupBy("u_idx").agg(F.collect_set("i_idx").alias("actual"))

    def calculate_ndcg(preds, actual, k_val):
        relevance = [1 if pred in actual else 0 for pred in preds]
        if not any(relevance):
            return 0.0
        dcg = sum(rel / np.log2(index + 2) for index, rel in enumerate(relevance))
        idcg = sum(1.0 / np.log2(index + 2) for index in range(min(len(actual), k_val)))
        return float(dcg / idcg)

    ndcg_udf = F.udf(calculate_ndcg, DoubleType())
    metrics = {}
    for k in k_values:
        top_k = (
            ranked_preds.filter(F.col("rank") <= k)
            .groupBy("u_idx")
            .agg(F.collect_list("i_idx").alias("preds"))
        )
        eval_df = top_k.join(ground_truth, "u_idx")
        row = (
            eval_df.select(
                (
                    F.size(F.array_intersect(F.array_distinct("preds"), "actual"))
                    / F.least(F.lit(k), F.size("actual"))
                ).alias("recall"),
                ndcg_udf("preds", "actual", F.lit(k)).alias("ndcg"),
            )
            .agg(F.mean("recall"), F.mean("ndcg"))
            .collect()[0]
        )
        metrics[str(k)] = {"recall": float(row[0] or 0.0), "ndcg": float(row[1] or 0.0)}
    return metrics


def _evaluate_spark_knn_hybrid(train_df, test_df, k_values, pop_w=0.1, rec_w=0.1):
    from pyspark.ml.feature import MinMaxScaler, StringIndexer, VectorAssembler
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType

    import numpy as np

    indexer_user = StringIndexer(inputCol="reviewerID", outputCol="u_idx", handleInvalid="keep").fit(train_df)
    indexer_book = StringIndexer(inputCol="bookID", outputCol="i_idx", handleInvalid="keep").fit(train_df)
    train_idx = indexer_book.transform(indexer_user.transform(train_df))

    date_regex = r"^\d{4}-\d{2}-\d{2}$"
    train_idx = train_idx.filter(F.col("reviewTime").rlike(date_regex))
    train_idx = train_idx.withColumn("ts", F.unix_timestamp(F.to_timestamp(F.col("reviewTime"), "yyyy-MM-dd")))
    train_idx = train_idx.filter(F.col("ts").isNotNull())

    u_count = len(indexer_user.labelsArray[0])
    i_count = len(indexer_book.labelsArray[0])
    test_idx = indexer_book.transform(indexer_user.transform(test_df)).filter(
        (F.col("u_idx") < u_count) & (F.col("i_idx") < i_count)
    )

    item_norms = train_idx.groupBy("i_idx").agg(F.sqrt(F.sum(F.pow("overall", 2))).alias("norm"))
    normalized = train_idx.join(item_norms, "i_idx").withColumn("rating_n", F.col("overall") / F.col("norm"))
    similarity = (
        normalized.alias("a")
        .join(normalized.alias("b"), F.col("a.u_idx") == F.col("b.u_idx"))
        .filter(F.col("a.i_idx") != F.col("b.i_idx"))
        .groupBy(F.col("a.i_idx").alias("i1"), F.col("b.i_idx").alias("i2"))
        .agg(F.sum(F.col("a.rating_n") * F.col("b.rating_n")).alias("sim"))
    )
    cf_scores = (
        train_idx.alias("r")
        .join(similarity.alias("s"), F.col("r.i_idx") == F.col("s.i1"))
        .groupBy("u_idx", F.col("s.i2").alias("i_idx"))
        .agg(F.sum(F.col("r.overall") * F.col("s.sim")).alias("cf_score"))
    )

    item_stats = train_idx.groupBy("i_idx").agg(F.count("*").alias("pop_raw"), F.avg("ts").alias("rec_raw"))
    assembler = VectorAssembler(inputCols=["pop_raw", "rec_raw"], outputCol="features", handleInvalid="keep")
    item_stats_vec = assembler.transform(item_stats)
    scaler = MinMaxScaler(inputCol="features", outputCol="scaled_features")
    item_stats_scaled = scaler.fit(item_stats_vec).transform(item_stats_vec)

    extract_udf = F.udf(lambda vector, index: float(vector[index]), DoubleType())
    item_boosts = (
        item_stats_scaled.withColumn("pop_boost", extract_udf("scaled_features", F.lit(0)))
        .withColumn("rec_boost", extract_udf("scaled_features", F.lit(1)))
        .select("i_idx", "pop_boost", "rec_boost")
    )
    final_scores = cf_scores.join(item_boosts, "i_idx").withColumn(
        "score", F.col("cf_score") + (pop_w * F.col("pop_boost")) + (rec_w * F.col("rec_boost"))
    )
    final_scores = final_scores.join(train_idx.select("u_idx", "i_idx"), ["u_idx", "i_idx"], "left_anti")
    window = Window.partitionBy("u_idx").orderBy(F.desc("score"))
    ranked_preds = final_scores.withColumn("rank", F.row_number().over(window))
    ground_truth = test_idx.groupBy("u_idx").agg(F.collect_set("i_idx").alias("actual"))

    def calculate_ndcg(preds, actual, k_val):
        relevance = [1 if pred in actual else 0 for pred in preds]
        if not any(relevance):
            return 0.0
        dcg = sum(rel / np.log2(index + 2) for index, rel in enumerate(relevance))
        idcg = sum(1.0 / np.log2(index + 2) for index in range(min(len(actual), k_val)))
        return float(dcg / idcg)

    ndcg_udf = F.udf(calculate_ndcg, DoubleType())
    metrics = {}
    for k in k_values:
        top_k = (
            ranked_preds.filter(F.col("rank") <= k)
            .groupBy("u_idx")
            .agg(F.collect_list("i_idx").alias("preds"))
        )
        eval_df = top_k.join(ground_truth, "u_idx")
        row = (
            eval_df.select(
                (
                    F.size(F.array_intersect(F.array_distinct("preds"), "actual"))
                    / F.least(F.lit(k), F.size("actual"))
                ).alias("recall"),
                ndcg_udf("preds", "actual", F.lit(k)).alias("ndcg"),
            )
            .agg(F.mean("recall"), F.mean("ndcg"))
            .collect()[0]
        )
        metrics[str(k)] = {"recall": float(row[0] or 0.0), "ndcg": float(row[1] or 0.0)}
    return metrics


def train_model(
    spark,
    model_name: str,
    feature_context,
    k_values: Iterable[int] = DEFAULT_K_VALUES,
    model_config: Mapping | None = None,
):
    """Train/evaluate one configured model family by name.

    Supported names:
    ``content_tfidf_mean``, ``content_tfidf_max``, ``review_text_tfidf``,
    ``word2vec_mean``, ``als``, ``knn_item``, ``knn_user``, and
    ``knn_hybrid``.
    """
    config = model_config or {}
    recommendation_count = config.get("recommendation_count", 50)
    positive_threshold = config.get("positive_threshold", 4.0)

    if model_name == "content_tfidf_mean":
        recs = _content_recommendations(
            spark,
            feature_context.df_train,
            feature_col="tfidf_features",
            book_pooling="mean",
            user_pooling="max",
            positive_threshold=positive_threshold,
            top_n=recommendation_count,
        )
        return {"recommendations": recs}

    if model_name == "content_tfidf_max":
        recs = _content_recommendations(
            spark,
            feature_context.df_train,
            feature_col="tfidf_features",
            book_pooling="max",
            user_pooling="max",
            positive_threshold=positive_threshold,
            top_n=recommendation_count,
        )
        return {"recommendations": recs}

    if model_name == "review_text_tfidf":
        _, df_train_review, _ = _review_text_tfidf_context(feature_context)
        recs = _content_recommendations(
            spark,
            df_train_review,
            feature_col="reviewText_tfidf_features",
            book_pooling="mean",
            user_pooling="mean",
            positive_threshold=positive_threshold,
            top_n=recommendation_count,
        )
        return {"recommendations": recs}

    if model_name == "word2vec_mean":
        recs = _content_recommendations(
            spark,
            feature_context.df_train,
            feature_col="word2vec_features",
            book_pooling="mean",
            user_pooling="mean",
            positive_threshold=positive_threshold,
            top_n=recommendation_count,
        )
        return {"recommendations": recs}

    if model_name == "als":
        return _train_als_with_config(spark, feature_context, k_values, config)

    if model_name == "knn_item":
        return {"metrics": _evaluate_spark_knn(feature_context.df_train, feature_context.df_test, k_values, mode="item")}

    if model_name == "knn_user":
        return {"metrics": _evaluate_spark_knn(feature_context.df_train, feature_context.df_test, k_values, mode="user")}

    if model_name == "knn_hybrid":
        hybrid_config = config.get("knn_hybrid", {})
        pop_w = hybrid_config.get("popularity_weight", 0.5)
        rec_w = hybrid_config.get("recency_weight", 0.5)
        return {
            "metrics": _evaluate_spark_knn_hybrid(
                feature_context.df_train,
                feature_context.df_test,
                k_values,
                pop_w=pop_w,
                rec_w=rec_w,
            ),
            "params": {"pop_w": pop_w, "rec_w": rec_w},
        }

    raise ValueError(f"Unsupported model_name: {model_name}")
