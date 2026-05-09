"""Spark session helpers shared by pipeline scripts."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Mapping


def configure_python_environment(project_root: str | Path | None = None) -> None:
    """Make the local ``src`` package visible to PySpark workers."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    if project_root is None:
        return

    src_path = Path(project_root) / "src"
    if not src_path.exists():
        return

    current = os.environ.get("PYTHONPATH", "")
    parts = [part for part in current.split(os.pathsep) if part]
    if str(src_path) not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([str(src_path), *parts])


def build_spark_session(
    config: Mapping,
    app_name: str,
    profile: str = "default",
    project_root: str | Path | None = None,
):
    """Build a Spark session from ``configs/default.yaml`` settings.

    The ``spark.default`` config applies to all sessions. A named profile such
    as ``training`` or ``llm_feature_generation`` may override or extend it.
    """
    from pyspark.sql import SparkSession

    configure_python_environment(project_root)

    spark_config = config.get("spark", {})
    default_config = spark_config.get("default", {})
    profile_config = spark_config.get(profile, {})

    master = profile_config.get("master") or default_config.get("master")
    builder = SparkSession.builder.appName(app_name)
    if master:
        builder = builder.master(master)

    merged_options = {}
    merged_options.update(default_config.get("config", {}))
    merged_options.update(profile_config.get("config", {}))
    for key, value in merged_options.items():
        builder = builder.config(key, str(value))

    spark = builder.getOrCreate()
    checkpoint_dir = profile_config.get("checkpoint_dir") or default_config.get("checkpoint_dir")
    if checkpoint_dir:
        spark.sparkContext.setCheckpointDir(str(checkpoint_dir))
    return spark
