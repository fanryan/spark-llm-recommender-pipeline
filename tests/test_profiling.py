from kindle_review_pipeline.profiling import ARCHETYPES, build_summary_rows


def test_archetypes_include_expected_default_profiles():
    archetype_ids = {archetype["id"] for archetype in ARCHETYPES}
    assert {"mainstream", "niche", "diverse", "negative", "cold", "poweruser", "trope", "mixed"} <= archetype_ids


def test_build_summary_rows_handles_generation_error():
    rows = build_summary_rows({"mainstream": {"error": "failed"}}, [ARCHETYPES[0]])
    assert rows[0]["Archetype"] == "Mainstream reader"
    assert rows[0]["CBF status"] == "generation failed"
