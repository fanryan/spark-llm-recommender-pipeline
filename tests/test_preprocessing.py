from kindle_review_pipeline.preprocessing import (
    DEFAULT_COLUMNS_TO_DROP,
    is_valid_review_text,
)


def test_is_valid_review_text_rejects_missing_blank_and_short_values():
    assert is_valid_review_text(None) is False
    assert is_valid_review_text("") is False
    assert is_valid_review_text("   ") is False
    assert is_valid_review_text("ab") is False


def test_is_valid_review_text_accepts_three_or_more_characters():
    assert is_valid_review_text("abc") is True
    assert is_valid_review_text("  a") is True


def test_default_columns_to_drop_match_cleaning_pipeline():
    assert DEFAULT_COLUMNS_TO_DROP == (
        "summary",
        "unixReviewTime",
        "_c0",
        "reviewerName",
    )
