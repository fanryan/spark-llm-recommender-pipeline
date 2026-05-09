"""Run the Kindle review pipeline end to end.

This orchestrates the repository's existing command-line entrypoints without
changing model behavior.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from kindle_review_pipeline.data_io import (
    get_feature_output_paths,
    get_split_output_paths,
)
from kindle_review_pipeline.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full Kindle review pipeline.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Skip raw loading, cleaning, and split_review generation.",
    )
    parser.add_argument(
        "--skip-features",
        action="store_true",
        help="Skip LLM-enriched output_features validation/generation stage.",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip model training and evaluation.",
    )
    parser.add_argument(
        "--skip-profiling",
        action="store_true",
        help="Skip synthetic profile generation/testing.",
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[run_all] {message}", flush=True)


def resolve_path(path_value: str | Path) -> Path:
    """Resolve a configured path relative to the project root when needed."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def existing_paths(paths: Iterable[str | Path]) -> List[Path]:
    return [resolve_path(path) for path in paths if resolve_path(path).exists()]


def missing_paths(paths: Iterable[str | Path]) -> List[Path]:
    return [resolve_path(path) for path in paths if not resolve_path(path).exists()]


def require_paths(paths: Iterable[str | Path], label: str) -> None:
    missing = missing_paths(paths)
    if missing:
        formatted = "\n".join(f" - {path}" for path in missing)
        raise FileNotFoundError(f"Missing required {label} path(s):\n{formatted}")


def expected_split_paths(config: dict) -> List[str]:
    return get_split_output_paths(config)


def run_command(args: List[str], stage_name: str) -> None:
    log(f"Starting: {stage_name}")
    log("Command: " + " ".join(args))
    subprocess.run(args, cwd=PROJECT_ROOT, check=True)
    log(f"Finished: {stage_name}")


def validate_raw_input(config: dict) -> None:
    raw_data = resolve_path(config["paths"]["raw_data"])
    if not raw_data.exists():
        raise FileNotFoundError(
            "Missing raw Kindle reviews input:\n"
            f" - {raw_data}\n"
            "Update paths.raw_data in configs/default.yaml or pass a config with the correct path."
        )


def validate_llm_feature_outputs(config: dict) -> None:
    feature_paths = get_feature_output_paths(config)
    missing = missing_paths(feature_paths)
    if missing:
        formatted = "\n".join(f" - {path}" for path in missing)
        raise FileNotFoundError(
            "Missing LLM-enriched output feature directories:\n"
            f"{formatted}\n\n"
            "These are the backward-compatible outputs named output_features_1.csv through "
            "output_features_6.csv. Run scripts/generate_features.py, or run this pipeline "
            "without --skip-features, to generate them from split_review_*."
        )
    log("Found all six LLM-enriched output_features directories.")


def validate_llm_generation_ready(config: dict) -> None:
    """Fail before costly stages when missing output features require LLM calls."""
    feature_config = config.get("feature_sets", {}).get("llm_enriched_review_features", {})
    feature_paths = get_feature_output_paths(config)
    needs_generation = (
        feature_config.get("overwrite_outputs", False)
        or feature_config.get("generate_missing", True)
        and bool(missing_paths(feature_paths))
    )
    if not needs_generation:
        return

    llm_config = config.get("llm_feature_generation", {})
    api_key_env = llm_config.get("api_key_env", "OPENAI_API_KEY")
    if not os.environ.get(api_key_env):
        raise RuntimeError(
            f"{api_key_env} is required to generate output_features_*.csv. "
            "Set the environment variable, or use --skip-features only when "
            "output_features_1.csv through output_features_6.csv already exist."
        )


def maybe_run_preprocessing(config_path: str, config: dict, skip: bool) -> None:
    if skip:
        log("Skipping preprocessing by request.")
        require_paths(expected_split_paths(config), "split_review")
        return

    log("Step 1/6: Load raw Kindle reviews.")
    validate_raw_input(config)
    log("Step 2/6: Clean data.")
    log("Step 3/6: Generate split_review_1 to split_review_6.")
    run_command(
        [sys.executable, "scripts/run_preprocessing.py", "--config", config_path],
        "preprocessing and split generation",
    )
    require_paths(expected_split_paths(config), "split_review")


def maybe_run_feature_stage(config_path: str, config: dict, skip: bool) -> None:
    if skip:
        log("Skipping output_features stage by request; later stages will reuse existing outputs.")
        return
    log("Step 4/6: Generate output_features_1.csv to output_features_6.csv.")
    run_command(
        [sys.executable, "scripts/generate_features.py", "--config", config_path],
        "LLM-enriched feature generation and Spark ML validation",
    )
    validate_llm_feature_outputs(config)


def maybe_run_training(config_path: str, config: dict, skip: bool) -> None:
    if skip:
        log("Skipping training by request.")
        return
    log("Step 5/6: Train/evaluate models.")
    validate_llm_feature_outputs(config)
    run_command(
        [sys.executable, "scripts/train_models.py", "--config", config_path],
        "model training/evaluation",
    )


def maybe_run_profiling(config_path: str, config: dict, skip: bool) -> None:
    profile_config = config.get("profile_testing", {})
    if skip or not profile_config or not profile_config.get("enabled", False):
        log("Skipping profiling by request or because profile_testing config is absent.")
        return
    log("Step 6/6: Generate profiles/test summaries if configured.")
    validate_llm_feature_outputs(config)
    command = [sys.executable, "scripts/run_profile_testing.py", "--config", config_path]
    existing_profiles = profile_config.get("use_existing_profiles")
    if existing_profiles:
        command.extend(["--use-existing-profiles", str(resolve_path(existing_profiles))])
    elif not os.environ.get(profile_config.get("api_key_env", "OPENAI_API_KEY")):
        raise RuntimeError(
            f"{profile_config.get('api_key_env', 'OPENAI_API_KEY')} is required for profile generation. "
            "Use --skip-profiling, set profile_testing.enabled=false, or configure "
            "profile_testing.use_existing_profiles."
        )
    run_command(command, "profile generation/testing")


def main() -> None:
    args = parse_args()
    config_path = str(resolve_path(args.config))
    config = load_config(config_path)

    log(f"Using config: {config_path}")
    if not args.skip_features:
        validate_llm_generation_ready(config)
    maybe_run_preprocessing(config_path, config, args.skip_preprocessing)
    maybe_run_feature_stage(config_path, config, args.skip_features)
    maybe_run_training(config_path, config, args.skip_training)
    maybe_run_profiling(config_path, config, args.skip_profiling)
    log("Pipeline complete.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"ERROR: {exc}")
        sys.exit(1)
