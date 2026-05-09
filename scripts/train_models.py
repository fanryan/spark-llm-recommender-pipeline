"""Train and evaluate Kindle recommender models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from kindle_review_pipeline.evaluation import evaluate_model, save_results
from kindle_review_pipeline.spark_session import build_spark_session
from kindle_review_pipeline.training import load_features, train_model
from kindle_review_pipeline.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Kindle recommender models.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional model list override. Defaults to training.models in config.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override result output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_config(args.config)
    training_config = config.get("training", {})
    model_names = args.models or training_config.get("models", ["content_tfidf_mean"])
    k_values = tuple(training_config.get("k_values", [5, 10, 20, 50]))
    output_dir = args.output_dir or training_config.get("output_dir", "outputs/results")

    spark = build_spark_session(
        config,
        app_name="BT4221_Train_Recommender_Models",
        profile="training",
        project_root=PROJECT_ROOT,
    )

    try:
        feature_context = load_features(spark, config)
        results = {}

        for model_name in model_names:
            print(f"\n=== Training/Evaluating: {model_name} ===")
            model_result = train_model(
                spark=spark,
                model_name=model_name,
                feature_context=feature_context,
                k_values=k_values,
                model_config=training_config,
            )
            metrics = evaluate_model(
                model_result,
                ground_truth_df=feature_context.gt_df,
                k_values=k_values,
            )
            results[model_name] = {
                "metrics": metrics,
                "params": model_result.get("params", {}),
            }
            for k, values in metrics.items():
                print(f"K={k} -> Mean Recall: {values['recall']:.4f}, Mean NDCG: {values['ndcg']:.4f}")

        full_json_path, summary_csv_path = save_results(results, output_dir=output_dir)
        print(f"\nFull results -> {full_json_path}")
        print(f"Summary CSV  -> {summary_csv_path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
