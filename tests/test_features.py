from kindle_review_pipeline.features import describe_feature_sets
from kindle_review_pipeline.evaluation import ndcg_at_k, recall_at_k


def test_describe_feature_sets_documents_existing_and_ml_features():
    descriptions = describe_feature_sets()

    assert any("output_features_1.csv..output_features_6.csv" in item for item in descriptions)
    assert any("tfidf_features" in item for item in descriptions)
    assert any("word2vec_features" in item for item in descriptions)


def test_python_ranking_metrics_match_expected_values():
    rec = ["b", "a", "c"]
    gt = ["a", "d"]

    assert recall_at_k(rec, gt, 1) == 0.0
    assert recall_at_k(rec, gt, 2) == 0.5
    assert round(ndcg_at_k(rec, gt, 2), 4) == 0.3869
