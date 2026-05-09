"""Evaluation and result persistence for Kindle review recommenders."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Mapping


DEFAULT_K_VALUES = (5, 10, 20, 50)


def recall_at_k(rec, gt, k: int) -> float:
    """Calculate Recall@K for Python lists."""
    if not rec or not gt:
        return 0.0
    rec_k = set(rec[:k])
    gt_set = set(gt)
    return float(len(rec_k.intersection(gt_set)) / len(gt_set))


def ndcg_at_k(rec, gt, k: int) -> float:
    """Calculate NDCG@K for Python lists using binary relevance."""
    import math

    if not rec or not gt:
        return 0.0
    rec_k = rec[:k]
    gt_set = set(gt)
    dcg = 0.0
    for index, item in enumerate(rec_k):
        if item in gt_set:
            dcg += 1.0 / math.log2(index + 2)
    actual_hits_possible = min(len(gt_set), k)
    if actual_hits_possible == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(index + 2) for index in range(actual_hits_possible))
    return float(dcg / idcg)


def recall_udf():
    """Return a Spark UDF for Recall@K."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType

    return F.udf(lambda rec, gt, k: recall_at_k(rec, gt, int(k)), DoubleType())


def ndcg_udf():
    """Return a Spark UDF for NDCG@K."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType

    return F.udf(lambda rec, gt, k: ndcg_at_k(rec, gt, int(k)), DoubleType())


def evaluate_recommendations(
    recommendations_df,
    ground_truth_df=None,
    user_col: str = "reviewerID",
    rec_col: str = "rec_list",
    gt_col: str = "gt_list",
    k_values: Iterable[int] = DEFAULT_K_VALUES,
) -> Dict[str, Dict[str, float]]:
    """Evaluate top-K recommendations with mean Recall and NDCG.

    If ``ground_truth_df`` is provided, recommendations are joined to it using
    ``user_col``. If not, ``recommendations_df`` is expected to already contain
    both ``rec_col`` and ``gt_col``.
    """
    from pyspark.sql import functions as F

    calculate_recall = recall_udf()
    calculate_ndcg = ndcg_udf()

    eval_df = recommendations_df
    if ground_truth_df is not None:
        eval_df = recommendations_df.join(ground_truth_df, user_col)
    eval_df = eval_df.filter(F.size(F.col(gt_col)) > 0).cache()

    metrics: Dict[str, Dict[str, float]] = {}
    for k in k_values:
        temp_eval = (
            eval_df.withColumn("recall_k", calculate_recall(F.col(rec_col), F.col(gt_col), F.lit(k)))
            .withColumn("ndcg_k", calculate_ndcg(F.col(rec_col), F.col(gt_col), F.lit(k)))
        )
        row = temp_eval.select(F.mean("recall_k"), F.mean("ndcg_k")).collect()[0]
        metrics[str(k)] = {
            "recall": float(row[0] or 0.0),
            "ndcg": float(row[1] or 0.0),
        }
    return metrics


def evaluate_model(model_result, ground_truth_df=None, k_values: Iterable[int] = DEFAULT_K_VALUES):
    """Evaluate a model result returned by ``training.train_model``."""
    if isinstance(model_result, Mapping) and "metrics" in model_result:
        return model_result["metrics"]
    if isinstance(model_result, Mapping) and "recommendations" in model_result:
        return evaluate_recommendations(
            model_result["recommendations"],
            ground_truth_df=ground_truth_df,
            k_values=k_values,
        )
    raise ValueError("model_result must contain either 'metrics' or 'recommendations'.")


def flatten_results_for_summary(results: Mapping[str, Mapping]) -> list[dict]:
    """Flatten nested metric results into CSV-friendly rows."""
    rows = []
    for model_name, payload in results.items():
        metrics = payload.get("metrics", payload)
        for k, values in metrics.items():
            rows.append(
                {
                    "model": model_name,
                    "k": int(k),
                    "recall": values.get("recall", 0.0),
                    "ndcg": values.get("ndcg", 0.0),
                }
            )
    return sorted(rows, key=lambda row: (row["model"], row["k"]))


def save_results(
    results: Mapping[str, Mapping],
    output_dir: str | Path = "outputs/results",
    full_json_name: str = "full_test_results.json",
    summary_csv_name: str = "test_summary.csv",
) -> tuple[Path, Path]:
    """Save full JSON results and flattened CSV summary.

    This preserves the requested output file names while moving model-training
    results under ``outputs/results``.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    full_json_path = output_path / full_json_name
    with full_json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, default=str)

    summary_csv_path = output_path / summary_csv_name
    rows = flatten_results_for_summary(results)
    with summary_csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["model", "k", "recall", "ndcg"])
        writer.writeheader()
        writer.writerows(rows)

    return full_json_path, summary_csv_path
