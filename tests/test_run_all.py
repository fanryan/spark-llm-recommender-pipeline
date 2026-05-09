from scripts.run_all import expected_split_paths, resolve_path


def test_expected_split_paths_use_configured_prefix_and_count():
    config = {
        "paths": {"base_path": "", "split_output_prefix": "split_review_"},
        "splitting": {"num_splits": 3},
    }
    assert expected_split_paths(config) == ["split_review_1", "split_review_2", "split_review_3"]


def test_resolve_path_keeps_absolute_paths():
    assert str(resolve_path("/tmp/example")).endswith("/tmp/example")
