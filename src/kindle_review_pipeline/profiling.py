"""Synthetic user profile generation and edge-case recommender testing.

This module generates synthetic reader profiles and preserves three pipeline artifacts:

- ``generated_profiles.json``
- ``test_summary.csv``
- ``full_test_results.json``
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
from itertools import islice
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, TypedDict


SYNTHETIC_REVIEW_TIME = "2013-06-15"

ARCHETYPES: List[Dict[str, Any]] = [
    {
        "id": "mainstream",
        "label": "Mainstream reader",
        "genre_filter": ["Romance", "Thriller", "Mystery"],
        "desc": (
            "High-activity user who reads popular genres (Romance, Thriller, Mystery). "
            "12 books rated mostly 4-5 stars. Tests whether the system correctly surfaces "
            "popular items via CF item co-occurrence and the popularity boost."
        ),
        "book_count": 12,
        "n_positive": 11,
        "n_negative": 0,
    },
    {
        "id": "niche",
        "label": "Niche reader",
        "genre_filter": ["Dystopian", "Poetry", "Western", "Literary Fiction"],
        "desc": (
            "Low-activity user interested only in obscure subgenres: Dystopian, Poetry, "
            "Western, Literary Fiction. 7 books, all rated 4+. Tests CBF discrimination "
            "in sparse catalogue regions and whether TF-IDF tropes can find thematically similar books."
        ),
        "book_count": 7,
        "n_positive": 7,
        "n_negative": 0,
    },
    {
        "id": "diverse",
        "label": "Eclectic reader",
        "genre_filter": ["Horror", "Self-Help", "Romance", "Sci-Fi", "Memoir"],
        "desc": (
            "Medium-activity user with wildly different genre interests spanning Horror, "
            "Self-Help, Romance, Sci-Fi, and Memoir. 10 books rated 3-5 stars. Tests centroid dilution."
        ),
        "book_count": 10,
        "n_positive": 7,
        "n_negative": 0,
    },
    {
        "id": "negative",
        "label": "Negative rater",
        "genre_filter": None,
        "desc": (
            "User who has read many books but mostly gives 1-3 star ratings. Exactly 2 books "
            "rated 4 or above, the rest rated 1-3 stars. Tests sparse positive preference profiles."
        ),
        "book_count": 10,
        "n_positive": 2,
        "n_negative": 8,
    },
    {
        "id": "cold",
        "label": "Cold-start user",
        "genre_filter": None,
        "desc": (
            "User with only 5 book interactions total, below the K=10 user-level K-core filter. "
            "Tests the pure cold-user boundary condition at inference time."
        ),
        "book_count": 5,
        "n_positive": 4,
        "n_negative": 0,
    },
    {
        "id": "poweruser",
        "label": "Power reviewer",
        "genre_filter": ["Fantasy", "Adventure"],
        "desc": (
            "Extremely active user with 15 books all rated 4-5 stars, all in Fantasy and Adventure. "
            "Tests stable, dense, consistent user profile aggregation."
        ),
        "book_count": 15,
        "n_positive": 15,
        "n_negative": 0,
    },
    {
        "id": "trope",
        "label": "Trope-specific reader",
        "genre_filter": ["Romance", "Contemporary", "New Adult"],
        "desc": (
            "User who reads exclusively enemies-to-lovers romance trope books, all rated 5 stars. "
            "Tests TF-IDF content filtering precision for a narrow narrative trope."
        ),
        "book_count": 8,
        "n_positive": 8,
        "n_negative": 0,
    },
    {
        "id": "mixed",
        "label": "Mixed signal user",
        "genre_filter": ["Thriller", "Mystery"],
        "desc": (
            "User who rates Thriller books inconsistently and Mystery books positively. "
            "Tests noise robustness under contradictory same-genre signals."
        ),
        "book_count": 10,
        "n_positive": 5,
        "n_negative": 0,
    },
]


def build_real_catalogue(df_train, sample_size: int = 300, seed: int = 42) -> List[Dict[str, str]]:
    """Collect a compact real-book catalogue for profile generation prompts."""
    from pyspark.sql import functions as F

    book_meta_df = (
        df_train.groupBy("bookID", "genres")
        .agg(F.first("clean_trope").alias("sample_trope"))
        .orderBy(F.rand(seed=seed))
        .limit(sample_size)
    )
    return [
        {
            "bookID": row.bookID,
            "genres": row.genres if row.genres else "",
            "trope": row.sample_trope[:80] if row.sample_trope else "",
        }
        for row in book_meta_df.collect()
    ]


def build_catalogue_subset(real_catalogue: List[Dict[str, Any]], genre_filter, n: int = 120) -> str:
    """Return a JSON catalogue subset filtered by genre where possible."""
    sorted_catalogue = sorted(real_catalogue, key=lambda item: item.get("review_count", 0), reverse=True)
    if genre_filter:
        filtered = [
            book
            for book in sorted_catalogue
            if any(genre in (book.get("genres") or "") for genre in genre_filter)
        ]
        if len(filtered) < n:
            others = [book for book in sorted_catalogue if book not in filtered]
            filtered = filtered + others[: n - len(filtered)]
    else:
        filtered = sorted_catalogue
    return json.dumps(filtered[:n], indent=None)


class ProfileGenState(TypedDict):
    archetype_id: str
    archetype_label: str
    archetype_desc: str
    book_count_hint: int
    n_positive_hint: int
    n_negative_hint: int
    catalogue_sample: str
    raw_json: Optional[str]
    profile: Optional[dict]
    validation_error: Optional[str]
    retry_count: int


SYSTEM_PROMPT = """You generate synthetic test-user profiles for a Kindle book recommendation system.
The system uses Content-Based Filtering (TF-IDF on narrative tropes) and
Collaborative Filtering (Item-based KNN with popularity/recency boosting).

CRITICAL RULES:
1. Every bookID in reading_history MUST be taken EXACTLY from the provided catalogue_sample JSON.
2. Include EXACTLY the number of books specified in the prompt.
3. Each bookID must be unique.
4. Honour the requested rating distribution.
5. edge_case_tested must be a specific sentence of at least 10 words.

Output ONLY a valid JSON object with reviewerID, name, persona, activity_level,
reading_history, dominant_taste, expected_recommendations, and edge_case_tested.
"""


def _build_profile_agent(llm):
    """Build the LangGraph profile-generation agent."""
    from langgraph.graph import END, StateGraph
    from pydantic import BaseModel, Field, ValidationError, field_validator

    class BookInteraction(BaseModel):
        bookID: str = Field(description="Must be a real ASIN from the provided catalogue list")
        title: str
        overall: float = Field(ge=1.0, le=5.0)
        genres: List[str]
        trope: str

        @field_validator("genres", mode="before")
        @classmethod
        def coerce_genres_to_list(cls, value):
            if isinstance(value, str):
                return [genre.strip() for genre in value.split(",") if genre.strip()]
            return value

    class UserProfile(BaseModel):
        reviewerID: str
        name: str
        persona: str
        activity_level: str = Field(pattern="^(low|medium|high)$")
        reading_history: List[BookInteraction]
        dominant_taste: str
        expected_recommendations: str
        edge_case_tested: str

    def generate_profile_node(state: ProfileGenState) -> ProfileGenState:
        retry_note = ""
        if state.get("validation_error"):
            retry_note = (
                f"\n\nPrevious attempt rejected. Fix this issue:\n{state['validation_error']}"
                "\n\nRemember: bookIDs MUST come from the catalogue. Do not invent new IDs."
            )

        if state["n_negative_hint"] > 0:
            rating_instruction = (
                f"\nRATING DISTRIBUTION (MANDATORY): EXACTLY {state['n_positive_hint']} book(s) "
                f"must have overall >= 4.0, and EXACTLY {state['n_negative_hint']} book(s) "
                "must have overall < 4.0."
            )
        else:
            rating_instruction = (
                f"\nRATING DISTRIBUTION: at least {state['n_positive_hint']} books should "
                f"have overall >= 4.0 to match the {state['archetype_label']} persona."
            )

        user_prompt = (
            f"Archetype: {state['archetype_label']}\n"
            f"Description: {state['archetype_desc']}\n"
            f"Include exactly {state['book_count_hint']} books in reading_history.\n"
            f"The reviewerID must be exactly: TEST_{state['archetype_id'].upper()}_001\n"
            f"{rating_instruction}\n\n"
            f"Real book catalogue to choose from:\n{state['catalogue_sample']}"
            f"{retry_note}"
        )
        response = llm.invoke([("system", SYSTEM_PROMPT), ("human", user_prompt)])
        raw = re.sub(r"```(?:json)?", "", response.content.strip()).strip().rstrip("`").strip()
        return {**state, "raw_json": raw}

    def validate_profile_node(state: ProfileGenState) -> ProfileGenState:
        valid_book_ids = set(book["bookID"] for book in json.loads(state.get("catalogue_sample", "[]")))
        expected_count = state["book_count_hint"]
        try:
            data = json.loads(state["raw_json"] or "{}")
            profile = UserProfile(**data)
            actual_count = len(profile.reading_history)
            if actual_count != expected_count:
                raise ValueError(f"reading_history has {actual_count} books but must have exactly {expected_count}.")
            bad_ids = [book.bookID for book in profile.reading_history if book.bookID not in valid_book_ids]
            if bad_ids:
                raise ValueError(f"BookIDs not in catalogue: {bad_ids}")
            book_ids = [book.bookID for book in profile.reading_history]
            duplicates = sorted({book_id for book_id in book_ids if book_ids.count(book_id) > 1})
            if duplicates:
                raise ValueError(f"Duplicate bookIDs found: {duplicates}")
            if state.get("n_negative_hint", 0) > 0:
                actual_pos = sum(1 for book in profile.reading_history if book.overall >= 4.0)
                if actual_pos != state["n_positive_hint"]:
                    raise ValueError(
                        f"Need exactly {state['n_positive_hint']} positive books but got {actual_pos}."
                    )
            return {**state, "profile": profile.model_dump(), "validation_error": None}
        except (json.JSONDecodeError, ValidationError, Exception) as exc:
            return {
                **state,
                "profile": None,
                "validation_error": str(exc)[:700],
                "retry_count": state.get("retry_count", 0) + 1,
            }

    async def route_after_validate(state: ProfileGenState) -> str:
        if state["profile"] is not None:
            return "done"
        if state.get("retry_count", 0) >= 5:
            return "done"
        return "retry"

    workflow = StateGraph(ProfileGenState)
    workflow.add_node("generate_profile", generate_profile_node)
    workflow.add_node("validate_profile", validate_profile_node)
    workflow.set_entry_point("generate_profile")
    workflow.add_edge("generate_profile", "validate_profile")
    workflow.add_conditional_edges("validate_profile", route_after_validate, {"done": END, "retry": "generate_profile"})
    return workflow.compile()


def _batch_iterator(items: Iterable, size: int):
    iterator = iter(items)
    while True:
        batch = list(islice(iterator, size))
        if not batch:
            break
        yield batch


async def _process_archetype_batch(batch, profile_agent, real_catalogue):
    tasks = []
    for archetype in batch:
        initial_state = {
            "archetype_id": archetype["id"],
            "archetype_label": archetype["label"],
            "archetype_desc": archetype["desc"],
            "book_count_hint": archetype["book_count"],
            "n_positive_hint": archetype["n_positive"],
            "n_negative_hint": archetype["n_negative"],
            "catalogue_sample": build_catalogue_subset(real_catalogue, archetype.get("genre_filter"), n=120),
            "raw_json": None,
            "profile": None,
            "validation_error": None,
            "retry_count": 0,
        }
        tasks.append(profile_agent.ainvoke(initial_state))
    return await asyncio.gather(*tasks)


async def generate_all_profiles_async(
    real_catalogue: List[Dict[str, Any]],
    archetypes: List[Dict[str, Any]] = ARCHETYPES,
    model: str = "gpt-4o-mini",
    temperature: float = 0.7,
    batch_size: int = 2,
    sleep_seconds: int = 5,
) -> Dict[str, dict]:
    """Generate synthetic profiles for all configured archetypes."""
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=model, temperature=temperature)
    profile_agent = _build_profile_agent(llm)
    results: Dict[str, dict] = {}
    for batch in _batch_iterator(archetypes, batch_size):
        batch_outcomes = await _process_archetype_batch(batch, profile_agent, real_catalogue)
        for outcome in batch_outcomes:
            archetype_id = outcome["archetype_id"]
            if outcome["profile"]:
                results[archetype_id] = outcome["profile"]
            else:
                results[archetype_id] = {"error": outcome.get("validation_error", "Unknown failure")}
        await asyncio.sleep(sleep_seconds)
    return results


def generate_all_profiles(
    real_catalogue: List[Dict[str, Any]],
    archetypes: List[Dict[str, Any]] = ARCHETYPES,
    model: str = "gpt-4o-mini",
    temperature: float = 0.7,
    batch_size: int = 2,
    sleep_seconds: int = 5,
) -> Dict[str, dict]:
    """Synchronous wrapper for synthetic profile generation."""
    return asyncio.run(
        generate_all_profiles_async(
            real_catalogue=real_catalogue,
            archetypes=archetypes,
            model=model,
            temperature=temperature,
            batch_size=batch_size,
            sleep_seconds=sleep_seconds,
        )
    )


def make_features_df(
    spark,
    books: list,
    reviewer_id: str,
    book_meta_map: Dict[str, Dict[str, str]],
    cv_genre_model,
    tfidf_pipeline_model,
):
    """Build a feature-complete Spark DataFrame from generated profile books."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    rows = []
    for book in books:
        real_meta = book_meta_map.get(book["bookID"], {})
        trope = real_meta.get("clean_trope") or book.get("trope") or "narrative fiction"
        genres = real_meta.get("genres") or ", ".join(book.get("genres", []))
        rows.append(
            (
                reviewer_id,
                book["bookID"],
                "[0, 0]",
                float(book["overall"]),
                trope,
                genres,
                trope,
                SYNTHETIC_REVIEW_TIME,
            )
        )

    schema = StructType(
        [
            StructField("reviewerID", StringType(), True),
            StructField("bookID", StringType(), True),
            StructField("helpful", StringType(), True),
            StructField("overall", DoubleType(), True),
            StructField("clean_trope", StringType(), True),
            StructField("genres", StringType(), True),
            StructField("reviewText", StringType(), True),
            StructField("reviewTime", StringType(), True),
        ]
    )
    if not rows:
        return spark.createDataFrame([], schema=schema).withColumn("genres_array", F.array())
    df_raw = spark.createDataFrame(rows, schema=schema)
    df_raw = df_raw.withColumn(
        "genres_array",
        F.when(F.col("genres").isNull(), F.array()).otherwise(F.split(F.col("genres"), ",\\s*")),
    )
    return tfidf_pipeline_model.transform(cv_genre_model.transform(df_raw))


def build_profile_feature_dfs(spark, profiles, archetypes, df_train, cv_genre_model, tfidf_pipeline_model):
    """Build feature DataFrames for every generated profile."""
    book_meta_map = {
        row.bookID: {"clean_trope": row.clean_trope, "genres": row.genres}
        for row in df_train.select("bookID", "clean_trope", "genres").dropDuplicates(["bookID"]).collect()
    }
    profile_dfs = {}
    for archetype in archetypes:
        profile = profiles.get(archetype["id"], {})
        if "error" in profile:
            continue
        profile_dfs[archetype["id"]] = make_features_df(
            spark,
            profile["reading_history"],
            profile["reviewerID"],
            book_meta_map,
            cv_genre_model,
            tfidf_pipeline_model,
        )
    return profile_dfs


def build_book_matrix(df_train):
    """Build the mean-pooled TF-IDF book matrix used by profile CBF tests."""
    import numpy as np
    from pyspark.ml.stat import Summarizer
    from pyspark.sql import functions as F

    book_profiles_df = (
        df_train.groupBy("bookID").agg(Summarizer.mean(F.col("tfidf_features")).alias("book_vector")).cache()
    )
    books_data = book_profiles_df.select("bookID", "book_vector").collect()
    book_ids = [row.bookID for row in books_data]
    book_vecs_raw = np.array([row.book_vector.toArray() for row in books_data])
    book_norms = np.linalg.norm(book_vecs_raw, axis=1, keepdims=True)
    book_norms[book_norms == 0] = 1.0
    book_vecs_norm = book_vecs_raw / book_norms
    return book_ids, book_vecs_norm, {book_id: index for index, book_id in enumerate(book_ids)}


def build_popularity_lookup(df_train):
    """Build normalized average-rating popularity scores used by CBF tests."""
    from pyspark.sql import functions as F

    book_avg_ratings_df = df_train.groupBy("bookID").agg(F.avg("overall").alias("avg_overall_rating"))
    min_rating, max_rating = book_avg_ratings_df.select(
        F.min("avg_overall_rating"), F.max("avg_overall_rating")
    ).collect()[0]
    if max_rating == min_rating:
        book_avg_ratings_df = book_avg_ratings_df.withColumn("norm_pop", F.lit(0.5))
    else:
        book_avg_ratings_df = book_avg_ratings_df.withColumn(
            "norm_pop",
            (F.col("avg_overall_rating") - F.lit(min_rating)) / (F.lit(max_rating) - F.lit(min_rating)),
        )
    return {row.bookID: row.norm_pop for row in book_avg_ratings_df.select("bookID", "norm_pop").collect()}


def test_best_cbf(profile, book_ids, book_vecs_norm, book_id_to_idx, pop_lookup, top_k: int = 50) -> dict:
    """Run item-to-item CBF plus popularity boost for a synthetic profile."""
    import numpy as np

    liked_book_ids = [book["bookID"] for book in profile.get("reading_history", []) if book["overall"] >= 4]
    if not liked_book_ids:
        return {
            "status": "no_positive_interactions",
            "n_positive_books": 0,
            "n_catalogue_hits": 0,
            "recommendations": [],
            "avg_sim_top_k": None,
            "avg_sim_random": None,
            "delta": None,
            "model": "Item-to-Item + Popularity Boost",
        }

    candidate_scores: Dict[str, list] = {}
    for book_id in liked_book_ids:
        index = book_id_to_idx.get(book_id)
        if index is None:
            continue
        target_vec = book_vecs_norm[index]
        sims = book_vecs_norm @ target_vec
        sims[index] = -2.0
        for candidate_index in np.argsort(sims)[::-1][:50]:
            candidate_scores.setdefault(book_ids[candidate_index], []).append(float(sims[candidate_index]))

    if not candidate_scores:
        return {
            "status": "no_catalogue_matches",
            "n_positive_books": len(liked_book_ids),
            "n_catalogue_hits": 0,
            "recommendations": [],
            "avg_sim_top_k": None,
            "avg_sim_random": None,
            "delta": None,
            "model": "Item-to-Item + Popularity Boost",
        }

    avg_sims = {candidate_id: float(np.mean(scores)) for candidate_id, scores in candidate_scores.items()}
    hybrid_scores = {
        candidate_id: 0.5 * avg_sims[candidate_id] + 0.5 * pop_lookup.get(candidate_id, 0.5)
        for candidate_id in avg_sims
    }
    top_recs = sorted(hybrid_scores, key=hybrid_scores.get, reverse=True)[:top_k]
    top_sim_values = [avg_sims[book_id] for book_id in top_recs if book_id in avg_sims]
    avg_sim_top_k = float(np.mean(top_sim_values)) if top_sim_values else 0.0

    liked_indices = [book_id_to_idx[book_id] for book_id in liked_book_ids if book_id in book_id_to_idx]
    rng = np.random.default_rng(42)
    if liked_indices:
        user_vec = book_vecs_norm[liked_indices].mean(axis=0)
        user_norm = np.linalg.norm(user_vec)
        user_vec = user_vec / user_norm if user_norm > 0 else user_vec
        random_indices = rng.choice(len(book_ids), size=min(50, len(book_ids)), replace=False)
        avg_sim_random = float((book_vecs_norm[random_indices] @ user_vec).mean())
    else:
        avg_sim_random = 0.0

    return {
        "status": "ok",
        "n_positive_books": len(liked_book_ids),
        "n_catalogue_hits": sum(1 for book_id in liked_book_ids if book_id in book_id_to_idx),
        "recommendations": top_recs,
        "avg_sim_top_k": round(avg_sim_top_k, 4),
        "avg_sim_random": round(avg_sim_random, 4),
        "delta": round(avg_sim_top_k - avg_sim_random, 4),
        "model": "Item-to-Item + Popularity Boost",
    }


def test_best_cf(spark, df_train, profile, profile_df, ks=(10, 20, 50), pop_w=0.5, rec_w=0.5) -> dict:
    """Run synthetic-user item-KNN CF plus popularity/recency boost."""
    import numpy as np
    from pyspark.ml.feature import MinMaxScaler, StringIndexer, VectorAssembler
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, StringType

    df_train_aug = df_train.unionByName(profile_df.select(df_train.columns), allowMissingColumns=True)
    idx_user = StringIndexer(inputCol="reviewerID", outputCol="u_idx", handleInvalid="keep").fit(df_train_aug)
    idx_book = StringIndexer(inputCol="bookID", outputCol="i_idx", handleInvalid="keep").fit(df_train_aug)
    train_idx = idx_book.transform(idx_user.transform(df_train_aug))
    train_idx = (
        train_idx.filter(F.col("reviewTime").rlike(r"^\d{4}-\d{2}-\d{2}$"))
        .withColumn("ts", F.unix_timestamp(F.to_timestamp(F.col("reviewTime"), "yyyy-MM-dd")))
        .filter(F.col("ts").isNotNull())
    )

    synth_uid = profile["reviewerID"]
    synth_rows = idx_user.transform(spark.createDataFrame([(synth_uid,)], ["reviewerID"])).select("u_idx").collect()
    if not synth_rows:
        return {"status": "user_not_indexed", "metrics": {k: {"recall": 0.0, "ndcg": 0.0, "note": "user_not_indexed"} for k in ks}}
    synth_u_idx = int(synth_rows[0]["u_idx"])

    item_norms = train_idx.groupBy("i_idx").agg(F.sqrt(F.sum(F.pow("overall", 2))).alias("norm"))
    normalized = train_idx.join(item_norms, "i_idx").withColumn("rating_n", F.col("overall") / F.col("norm"))
    similarity = (
        normalized.alias("a")
        .join(normalized.alias("b"), F.col("a.u_idx") == F.col("b.u_idx"))
        .filter(F.col("a.i_idx") != F.col("b.i_idx"))
        .groupBy(F.col("a.i_idx").alias("i1"), F.col("b.i_idx").alias("i2"))
        .agg(F.sum(F.col("a.rating_n") * F.col("b.rating_n")).alias("sim"))
    )
    cf_scores = (
        train_idx.alias("r")
        .join(similarity.alias("s"), F.col("r.i_idx") == F.col("s.i1"))
        .groupBy("u_idx", F.col("s.i2").alias("i_idx"))
        .agg(F.sum(F.col("r.overall") * F.col("s.sim")).alias("cf_score"))
    )

    item_stats = train_idx.groupBy("i_idx").agg(F.count("*").alias("pop_raw"), F.avg("ts").alias("rec_raw"))
    assembler = VectorAssembler(inputCols=["pop_raw", "rec_raw"], outputCol="boost_feats", handleInvalid="keep")
    scaled = MinMaxScaler(inputCol="boost_feats", outputCol="scaled_boost_feats").fit(
        assembler.transform(item_stats)
    ).transform(assembler.transform(item_stats))
    extract = F.udf(lambda vector, index: float(vector[index]), DoubleType())
    boosts = (
        scaled.withColumn("pop_boost", extract("scaled_boost_feats", F.lit(0)))
        .withColumn("rec_boost", extract("scaled_boost_feats", F.lit(1)))
        .select("i_idx", "pop_boost", "rec_boost")
    )

    final_scores = (
        cf_scores.filter(F.col("u_idx") == synth_u_idx)
        .join(boosts, "i_idx")
        .withColumn("score", F.col("cf_score") + pop_w * F.col("pop_boost") + rec_w * F.col("rec_boost"))
    )
    n_candidates = final_scores.count()
    if n_candidates == 0:
        return {"status": "no_cf_candidates", "metrics": {k: {"recall": 0.0, "ndcg": 0.0, "note": "no_cf_candidates"} for k in ks}}

    ranked_preds = (
        final_scores.withColumn("rank", F.row_number().over(Window.partitionBy("u_idx").orderBy(F.desc("score"))))
        .filter(F.col("rank") <= max(ks))
    )
    idx_to_book = {float(index): book_id for index, book_id in enumerate(idx_book.labelsArray[0])}
    idx_to_book_br = spark.sparkContext.broadcast(idx_to_book)

    @F.udf(returnType=StringType())
    def idx_to_bid(index):
        return idx_to_book_br.value.get(float(index), None)

    pred_list = [
        row.pred_bookID
        for row in ranked_preds.withColumn("pred_bookID", idx_to_bid(F.col("i_idx")))
        .filter(F.col("pred_bookID").isNotNull())
        .orderBy("rank")
        .select("pred_bookID")
        .collect()
    ]
    liked_bids = [book["bookID"] for book in profile.get("reading_history", []) if book["overall"] >= 4]
    if not liked_bids:
        return {"status": "no_positive_interactions", "metrics": {k: {"recall": 0.0, "ndcg": 0.0, "note": "no_positives"} for k in ks}}

    gt_set = set(liked_bids)
    results = {}
    for k in ks:
        preds_k = pred_list[:k]
        hits = len(set(preds_k) & gt_set)
        recall = round(hits / len(gt_set), 4)
        dcg = sum(1.0 / math.log2(index + 2) for index, book_id in enumerate(preds_k) if book_id in gt_set)
        idcg = sum(1.0 / math.log2(index + 2) for index in range(min(len(gt_set), k)))
        ndcg = round(dcg / idcg, 4) if idcg > 0 else 0.0
        results[k] = {"recall": recall, "ndcg": ndcg, "note": "ok"}
    return {"status": "ok", "n_candidates": n_candidates, "metrics": results}


def run_all_tests(
    spark,
    profiles: dict,
    profile_dfs: dict,
    archetypes: List[Dict[str, Any]],
    df_train,
    book_ids,
    book_vecs_norm,
    book_id_to_idx,
    pop_lookup,
    ks=(10, 20, 50),
) -> dict:
    """Run CBF and CF tests for every generated profile."""
    results = {}
    for archetype in archetypes:
        archetype_id = archetype["id"]
        profile = profiles.get(archetype_id, {})
        if "error" in profile:
            results[archetype_id] = {"error": profile["error"]}
            continue
        profile_df = profile_dfs.get(archetype_id)
        cbf = test_best_cbf(profile, book_ids, book_vecs_norm, book_id_to_idx, pop_lookup, top_k=50)
        cf = test_best_cf(spark, df_train, profile, profile_df, ks=ks) if profile_df else {"status": "no_df", "metrics": {}}
        n_all = len(profile.get("reading_history", []))
        n_pos = sum(1 for book in profile["reading_history"] if book["overall"] >= 4)
        n_neg = n_all - n_pos
        genres = [genre for book in profile["reading_history"] for genre in book.get("genres", [])]
        n_real = sum(1 for book in profile["reading_history"] if book["bookID"] in book_id_to_idx)
        results[archetype_id] = {
            "profile_name": profile["name"],
            "edge_case": profile.get("edge_case_tested", ""),
            "cbf": cbf,
            "cf_hybrid": cf,
            "diagnostics": {
                "n_interactions": n_all,
                "n_positive": n_pos,
                "n_negative": n_neg,
                "pct_positive": round(n_pos / n_all * 100, 1) if n_all else 0,
                "genre_diversity": len(set(genres)),
                "unique_genres": sorted(set(genres)),
                "n_real_book_ids": n_real,
            },
        }
    return results


def build_summary_rows(all_results: dict, archetypes: List[Dict[str, Any]] = ARCHETYPES) -> list[dict]:
    """Build the profile-testing summary table rows."""
    rows = []
    for archetype in archetypes:
        archetype_id = archetype["id"]
        result = all_results.get(archetype_id, {})
        if "error" in result:
            rows.append(
                {
                    "Archetype": archetype["label"],
                    "N books": "-",
                    "% Positive": "-",
                    "Real IDs": "-",
                    "CBF status": "generation failed",
                    "CBF delta": "-",
                    "CF K=10 Recall": "-",
                    "CF K=10 NDCG": "-",
                    "CF K=50 Recall": "-",
                    "CF K=50 NDCG": "-",
                }
            )
            continue
        cbf = result.get("cbf", {})
        cf_metrics = result.get("cf_hybrid", {}).get("metrics", {})
        diagnostics = result.get("diagnostics", {})
        cf_k10 = cf_metrics.get(10, cf_metrics.get("10", {}))
        cf_k50 = cf_metrics.get(50, cf_metrics.get("50", {}))
        rows.append(
            {
                "Archetype": archetype["label"],
                "N books": diagnostics.get("n_interactions", "-"),
                "% Positive": diagnostics.get("pct_positive", "-"),
                "Real IDs": diagnostics.get("n_real_book_ids", "-"),
                "CBF status": cbf.get("status", "-"),
                "CBF delta": cbf.get("delta", "-"),
                "CF K=10 Recall": cf_k10.get("recall", "-"),
                "CF K=10 NDCG": cf_k10.get("ndcg", "-"),
                "CF K=50 Recall": cf_k50.get("recall", "-"),
                "CF K=50 NDCG": cf_k50.get("ndcg", "-"),
            }
        )
    return rows


def save_profiles(profiles: dict, output_path: str | Path) -> Path:
    """Save generated profiles to ``generated_profiles.json``."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(profiles, file, indent=2)
    return output_path


def save_profile_test_outputs(all_results: dict, summary_rows: list[dict], output_dir: str | Path) -> tuple[Path, Path]:
    """Save ``test_summary.csv`` and ``full_test_results.json``."""
    import csv

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = output_dir / "test_summary.csv"
    full_json = output_dir / "full_test_results.json"
    fieldnames = [
        "Archetype",
        "N books",
        "% Positive",
        "Real IDs",
        "CBF status",
        "CBF delta",
        "CF K=10 Recall",
        "CF K=10 NDCG",
        "CF K=50 Recall",
        "CF K=50 NDCG",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    with full_json.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=2, default=str)
    return summary_csv, full_json


def copy_outputs_to_base(output_dir: str | Path, base_path: str | Path):
    """Copy profile-test artifacts to a configured base path."""
    output_dir = Path(output_dir)
    base_path = Path(base_path)
    base_path.mkdir(parents=True, exist_ok=True)
    for filename in ["generated_profiles.json", "test_summary.csv", "full_test_results.json"]:
        source = output_dir / filename
        if source.exists():
            shutil.copy(source, base_path / filename)
