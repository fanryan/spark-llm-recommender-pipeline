"""Run synthetic user profile generation and edge-case recommender tests."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from kindle_review_pipeline.data_io import get_feature_output_paths
from kindle_review_pipeline.features import add_genre_features, build_trope_tfidf_pipeline
from kindle_review_pipeline.pipelines import load_feature_input, temporal_train_test_split
from kindle_review_pipeline.profiling import (
    ARCHETYPES,
    build_book_matrix,
    build_popularity_lookup,
    build_profile_feature_dfs,
    build_real_catalogue,
    build_summary_rows,
    copy_outputs_to_base,
    generate_all_profiles,
    run_all_tests,
    save_profile_test_outputs,
    save_profiles,
)
from kindle_review_pipeline.spark_session import build_spark_session
from kindle_review_pipeline.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run synthetic profile testing.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory for generated profile artifacts.",
    )
    parser.add_argument(
        "--use-existing-profiles",
        default=None,
        help="Path to an existing generated_profiles.json file. Skips LLM generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import json

    import numpy as np  # noqa: F401 - imported for parity with feature-vector operations

    config = load_config(args.config)
    profile_config = config.get("profile_testing", {})
    output_dir = Path(args.output_dir or profile_config.get("output_dir", "outputs"))
    base_path = Path(config["paths"]["base_path"])

    spark = build_spark_session(
        config,
        app_name="BT4221_UserProfileTesting",
        profile="profile_testing",
        project_root=PROJECT_ROOT,
    )

    try:
        paths = get_feature_output_paths(config)
        df = load_feature_input(spark, paths)
        df, cv_genre_model = add_genre_features(df)
        df_train, df_test = temporal_train_test_split(df)

        tfidf_pipeline_model = build_trope_tfidf_pipeline().fit(df_train)
        df_train = tfidf_pipeline_model.transform(df_train)
        df_test = tfidf_pipeline_model.transform(df_test)

        book_ids, book_vecs_norm, book_id_to_idx = build_book_matrix(df_train)
        pop_lookup = build_popularity_lookup(df_train)
        real_catalogue = build_real_catalogue(df_train)

        if args.use_existing_profiles:
            with Path(args.use_existing_profiles).open("r", encoding="utf-8") as file:
                generated_profiles = json.load(file)
        else:
            api_key_env = profile_config.get("api_key_env", "OPENAI_API_KEY")
            if not os.environ.get(api_key_env):
                raise RuntimeError(f"{api_key_env} must be set unless --use-existing-profiles is provided.")
            generated_profiles = generate_all_profiles(
                real_catalogue=real_catalogue,
                archetypes=ARCHETYPES,
                model=profile_config.get("profile_model", "gpt-4o-mini"),
                temperature=profile_config.get("profile_temperature", 0.7),
                batch_size=profile_config.get("batch_size", 2),
                sleep_seconds=profile_config.get("sleep_seconds", 5),
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        save_profiles(generated_profiles, output_dir / "generated_profiles.json")

        profile_dfs = build_profile_feature_dfs(
            spark,
            generated_profiles,
            ARCHETYPES,
            df_train,
            cv_genre_model,
            tfidf_pipeline_model,
        )
        all_results = run_all_tests(
            spark=spark,
            profiles=generated_profiles,
            profile_dfs=profile_dfs,
            archetypes=ARCHETYPES,
            df_train=df_train,
            book_ids=book_ids,
            book_vecs_norm=book_vecs_norm,
            book_id_to_idx=book_id_to_idx,
            pop_lookup=pop_lookup,
            ks=tuple(profile_config.get("ks", [10, 20, 50])),
        )
        summary_rows = build_summary_rows(all_results, ARCHETYPES)
        summary_csv, full_json = save_profile_test_outputs(all_results, summary_rows, output_dir)

        if profile_config.get("copy_outputs_to_base_path", False):
            copy_outputs_to_base(output_dir, base_path)

        print(f"Generated profiles -> {output_dir / 'generated_profiles.json'}")
        print(f"Summary CSV        -> {summary_csv}")
        print(f"Full results       -> {full_json}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
