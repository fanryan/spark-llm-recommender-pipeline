from kindle_review_pipeline.data_io import (
    get_feature_output_path,
    get_split_input_path,
    get_split_output_prefix,
    numbered_path,
)


def test_numbered_path_builds_expected_name():
    assert numbered_path("split_review_", 3) == "split_review_3"
    assert numbered_path("output_features_", 3, ".csv") == "output_features_3.csv"


def test_configured_split_and_feature_paths_preserve_default_names():
    config = {
        "paths": {
            "base_path": "/content/drive/MyDrive/BT4221",
            "split_output_prefix": "split_review_",
            "feature_output_prefix": "output_features_",
            "feature_output_suffix": ".csv",
        },
        "preprocessing": {"split_index": 4},
    }

    assert get_split_output_prefix(config) == "/content/drive/MyDrive/BT4221/split_review_"
    assert get_split_input_path(config) == "/content/drive/MyDrive/BT4221/split_review_4"
    assert get_feature_output_path(config) == "/content/drive/MyDrive/BT4221/output_features_4.csv"


def test_interim_path_takes_precedence_for_pipeline_artifacts():
    config = {
        "paths": {
            "base_path": ".",
            "interim_path": "data/interim",
            "split_output_prefix": "split_review_",
            "feature_output_prefix": "output_features_",
            "feature_output_suffix": ".csv",
        },
        "preprocessing": {"split_index": 2},
        "splitting": {"num_splits": 6},
    }

    assert get_split_input_path(config) == "data/interim/split_review_2"
    assert get_feature_output_path(config) == "data/interim/output_features_2.csv"
