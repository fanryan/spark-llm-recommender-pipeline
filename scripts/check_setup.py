"""Preflight checks for running the Kindle review pipeline."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from kindle_review_pipeline.data_io import get_feature_output_paths, get_split_output_paths
from kindle_review_pipeline.utils import load_config


REQUIRED_IMPORTS = (
    "pyspark",
    "yaml",
    "numpy",
    "pandas",
    "pydantic",
)

LLM_IMPORTS = (
    "langchain_openai",
    "langgraph",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check whether the pipeline environment is ready to run.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--require-llm",
        action="store_true",
        help="Also require LLM dependencies and the configured API key.",
    )
    return parser.parse_args()


def resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def check_import(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def status(label: str, ok: bool, detail: str = "") -> None:
    marker = "OK" if ok else "MISSING"
    suffix = f" - {detail}" if detail else ""
    print(f"[{marker}] {label}{suffix}")


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    checks_failed = False

    status("config", config_path.exists(), str(config_path))
    if not config_path.exists():
        raise SystemExit(1)

    config = load_config(config_path)

    java_ok = shutil.which("java") is not None
    status("java executable", java_ok)
    checks_failed = checks_failed or not java_ok

    for module_name in REQUIRED_IMPORTS:
        ok = check_import(module_name)
        status(f"python import: {module_name}", ok)
        checks_failed = checks_failed or not ok

    raw_path = resolve_path(config["paths"]["raw_data"])
    raw_ok = raw_path.exists()
    status("raw data", raw_ok, str(raw_path))
    checks_failed = checks_failed or not raw_ok

    print("\nExpected generated paths:")
    for path in get_split_output_paths(config):
        print(f" - {resolve_path(path)}")
    for path in get_feature_output_paths(config):
        print(f" - {resolve_path(path)}")

    if args.require_llm:
        llm_config = config.get("llm_feature_generation", {})
        for module_name in LLM_IMPORTS:
            ok = check_import(module_name)
            status(f"python import: {module_name}", ok)
            checks_failed = checks_failed or not ok

        api_key_env = llm_config.get("api_key_env", "OPENAI_API_KEY")
        api_key_ok = bool(os.environ.get(api_key_env))
        status(f"environment variable: {api_key_env}", api_key_ok)
        checks_failed = checks_failed or not api_key_ok

    if checks_failed:
        raise SystemExit(1)

    print("\nPreflight checks passed.")


if __name__ == "__main__":
    main()
