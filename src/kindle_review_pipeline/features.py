"""Spark ML feature engineering helpers for Kindle review recommenders.

The six ``output_features_*.csv`` paths are LLM-enriched review chunks.
The functions here generate row-level LLM features and Spark ML vectors
consumed by downstream training.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple


DEFAULT_ALLOWED_GENRES: Tuple[str, ...] = (
    "Fantasy",
    "Sci-Fi",
    "Romance",
    "Thriller",
    "Mystery",
    "Horror",
    "Historical Fiction",
    "Contemporary",
    "Dystopian",
    "Memoir",
    "Biography",
    "Self-Help",
    "True Crime",
    "Graphic Novel",
    "Young Adult",
    "New Adult",
    "Western",
    "Literary Fiction",
    "Poetry",
    "Adventure",
)


def _spark_functions():
    from pyspark.sql import functions as F

    return F


def filter_valid_enriched_reviews(df):
    """Filter invalid LLM-enriched rows before Spark ML feature generation.

    Kept rows have a non-null ``clean_trope``, are not marked
    ``Invalid/Failed``, do not start with ``Error:``, and have core fields
    required by downstream models.
    """
    F = _spark_functions()
    return (
        df.filter(F.col("clean_trope").isNotNull())
        .filter(F.col("clean_trope") != "Invalid/Failed")
        .filter(~F.col("clean_trope").startswith("Error:"))
        .dropna(subset=["reviewText", "overall", "reviewerID", "bookID"])
    )


def build_enriched_feature_schema(input_schema):
    """Append LLM feature columns to a review split schema."""
    from pyspark.sql.types import ArrayType, StringType, StructField

    return (
        input_schema
        .add(StructField("clean_trope", StringType(), True))
        .add(StructField("genres", ArrayType(StringType()), True))
    )


def process_llm_feature_partition(
    iterator,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    batch_size: int = 10,
    sleep_seconds: float = 5.0,
    allowed_genres: Sequence[str] = DEFAULT_ALLOWED_GENRES,
):
    """Extract clean tropes and genres for one Spark partition.

    This Spark partition worker runs the LangGraph LLM extraction flow: validate each review as a book
    review, extract a one-sentence trope and allowed genres with structured
    output, write ``Invalid/Failed`` when validation or extraction fails, and
    sleep between batches for rate limiting.
    """
    import asyncio
    from itertools import islice
    import time
    from typing import List, Optional, TypedDict

    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, StateGraph
    from pydantic import BaseModel, Field

    class BookState(BaseModel):
        genre: List[str] = Field(description="List of applicable genres from the allowed list.")
        trope: str = Field(description="The overarching plot trope. Give it in 1 short sentence.")

    class AgentState(TypedDict):
        raw_review: str
        book_features: Optional[BookState]
        is_valid: bool

    llm = ChatOpenAI(model=model, temperature=temperature)

    async def validate_input(state: AgentState):
        prompt = f"Is this text a book review? Answer only YES or NO: {state['raw_review']}"
        try:
            response = await llm.ainvoke(prompt)
            is_valid = "YES" in response.content.upper()
        except Exception:
            is_valid = False
        return {"is_valid": is_valid}

    async def extract_book_features(state: AgentState):
        if not state.get("is_valid"):
            return {"book_features": None}

        structured_llm = llm.with_structured_output(BookState)
        system_msg = f"Extract genres and tropes. Allowed genres: {', '.join(allowed_genres)}"
        try:
            features = await structured_llm.ainvoke(
                [("system", system_msg), ("human", state["raw_review"])]
            )
            return {"book_features": features}
        except Exception:
            return {"book_features": None}

    workflow = StateGraph(AgentState)
    workflow.add_node("validator", validate_input)
    workflow.add_node("extractor", extract_book_features)
    workflow.set_entry_point("validator")
    workflow.add_edge("validator", "extractor")
    workflow.add_edge("extractor", END)
    app = workflow.compile()

    def batch_iterator(rows, size):
        while True:
            batch = list(islice(rows, size))
            if not batch:
                break
            yield batch

    async def process_batch(batch_rows):
        tasks = [app.ainvoke({"raw_review": row["reviewText"] or ""}) for row in batch_rows]
        return await asyncio.gather(*tasks, return_exceptions=True)

    for batch in batch_iterator(iterator, size=batch_size):
        loop = asyncio.new_event_loop()
        try:
            results = loop.run_until_complete(process_batch(batch))
        finally:
            loop.close()

        for row, result in zip(batch, results):
            if isinstance(result, Exception):
                yield (*tuple(row), f"Error: {result}", [])
            elif result.get("is_valid") and result.get("book_features"):
                features = result["book_features"]
                yield (*tuple(row), str(features.trope), list(features.genre))
            else:
                yield (*tuple(row), "Invalid/Failed", [])

        time.sleep(sleep_seconds)


def generate_llm_enriched_features(
    df,
    output_path: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    batch_size: int = 10,
    sleep_seconds: float = 5.0,
    total_partitions: int = 4,
    allowed_genres: Sequence[str] | None = DEFAULT_ALLOWED_GENRES,
):
    """Generate one backward-compatible ``output_features_n.csv`` directory.

    Feature set meaning:
    each output row is the original split-review row plus ``clean_trope`` and
    ``genres`` extracted from ``reviewText`` by the LLM workflow.
    The output path remains a Spark CSV directory for compatibility with
    downstream scripts.
    """
    from kindle_review_pipeline.data_io import write_enriched_features

    selected_genres = tuple(allowed_genres or DEFAULT_ALLOWED_GENRES)
    output_schema = build_enriched_feature_schema(df.schema)
    extracted_df = (
        df.repartition(total_partitions)
        .rdd
        .mapPartitions(
            lambda iterator: process_llm_feature_partition(
                iterator,
                model=model,
                temperature=temperature,
                batch_size=batch_size,
                sleep_seconds=sleep_seconds,
                allowed_genres=selected_genres,
            )
        )
        .toDF(output_schema)
    )
    extracted_df.cache()
    write_enriched_features(extracted_df, output_path)
    return extracted_df


def add_genres_array(
    df,
    input_col: str = "genres",
    output_col: str = "genres_array",
    split_pattern: str = ",\\s*",
):
    """Convert comma-separated LLM genre labels into an array column.

    Missing genres become an
    empty Spark array before CountVectorizer is fitted.
    """
    F = _spark_functions()
    return df.withColumn(
        output_col,
        F.when(F.col(input_col).isNull(), F.array()).otherwise(
            F.split(F.col(input_col), split_pattern)
        ),
    )


def fit_genre_vectorizer(
    df,
    input_col: str = "genres_array",
    output_col: str = "genre_vector",
):
    """Fit the CountVectorizer for LLM genre labels.

    Only ``inputCol`` and ``outputCol`` are set; other parameters use Spark defaults.
    """
    from pyspark.ml.feature import CountVectorizer

    return CountVectorizer(inputCol=input_col, outputCol=output_col).fit(df)


def add_genre_features(
    df,
    genres_col: str = "genres",
    genres_array_col: str = "genres_array",
    genre_vector_col: str = "genre_vector",
):
    """Parse genre labels and add CountVectorizer genre vectors.

    Returns
    -------
    tuple
        ``(transformed_df, fitted_count_vectorizer_model)``.
    """
    df_with_genres = add_genres_array(
        df,
        input_col=genres_col,
        output_col=genres_array_col,
    )
    model = fit_genre_vectorizer(
        df_with_genres,
        input_col=genres_array_col,
        output_col=genre_vector_col,
    )
    return model.transform(df_with_genres), model


def build_trope_tfidf_pipeline(
    input_col: str = "clean_trope",
    genre_vector_col: str = "genre_vector",
    output_col: str = "tfidf_features",
    hashing_num_features: int = 512,
    idf_min_doc_freq: int = 2,
):
    """Build the trope TF-IDF + genre Spark ML pipeline.

    Feature set meaning:
    ``tfidf_features`` represents LLM-extracted narrative trope text encoded
    with Tokenizer -> StopWordsRemover -> HashingTF -> IDF, concatenated with
    the CountVectorizer genre vector.

    Default parameters used by the recommender feature pipeline:
    - Tokenizer: ``clean_trope`` -> ``words_trope``
    - StopWordsRemover: ``words_trope`` -> ``filtered_trope``
    - HashingTF: ``numFeatures=512``
    - IDF: ``minDocFreq=2``
    - VectorAssembler: ``[tfidf_trope, genre_vector]`` -> ``tfidf_features``
    """
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import HashingTF, IDF, StopWordsRemover, Tokenizer, VectorAssembler

    tok_trope = Tokenizer(inputCol=input_col, outputCol="words_trope")
    sw_trope = StopWordsRemover(inputCol="words_trope", outputCol="filtered_trope")
    htf_trope = HashingTF(
        inputCol="filtered_trope",
        outputCol="tf_trope",
        numFeatures=hashing_num_features,
    )
    idf_trope = IDF(
        inputCol="tf_trope",
        outputCol="tfidf_trope",
        minDocFreq=idf_min_doc_freq,
    )
    assembler = VectorAssembler(
        inputCols=["tfidf_trope", genre_vector_col],
        outputCol=output_col,
    )
    return Pipeline(stages=[tok_trope, sw_trope, htf_trope, idf_trope, assembler])


def fit_trope_tfidf_features(df_train, df_test=None):
    """Fit trope TF-IDF features on train data and transform train/test data.

    Supports transforming both train and test frames by accepting an optional ``df_test``.
    """
    pipeline = build_trope_tfidf_pipeline()
    model = pipeline.fit(df_train)
    transformed_train = model.transform(df_train)
    transformed_test = model.transform(df_test) if df_test is not None else None
    return model, transformed_train, transformed_test


def build_review_text_tfidf_pipeline(
    input_col: str = "reviewText",
    genre_vector_col: str = "genre_vector",
    output_col: str = "reviewText_tfidf_features",
    hashing_num_features: int = 2048,
    idf_min_doc_freq: int = 5,
):
    """Build the full-review-text TF-IDF + genre Spark ML pipeline.

    Feature set meaning:
    ``reviewText_tfidf_features`` represents the original review text encoded
    with Tokenizer -> StopWordsRemover -> HashingTF -> IDF, concatenated with
    the CountVectorizer genre vector.

    Default parameters used by the full-review-text feature pipeline:
    - HashingTF: ``numFeatures=2048``
    - IDF: ``minDocFreq=5``
    """
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import HashingTF, IDF, StopWordsRemover, Tokenizer, VectorAssembler

    tok_review = Tokenizer(inputCol=input_col, outputCol="words_review")
    sw_review = StopWordsRemover(inputCol="words_review", outputCol="filtered_review")
    htf_review = HashingTF(
        inputCol="filtered_review",
        outputCol="tf_review",
        numFeatures=hashing_num_features,
    )
    idf_review = IDF(
        inputCol="tf_review",
        outputCol="tfidf_review",
        minDocFreq=idf_min_doc_freq,
    )
    assembler = VectorAssembler(
        inputCols=["tfidf_review", genre_vector_col],
        outputCol=output_col,
    )
    return Pipeline(stages=[tok_review, sw_review, htf_review, idf_review, assembler])


def fit_review_text_tfidf_features(df_train, df_test=None):
    """Fit full-review-text TF-IDF features on train data."""
    pipeline = build_review_text_tfidf_pipeline()
    model = pipeline.fit(df_train)
    transformed_train = model.transform(df_train)
    transformed_test = model.transform(df_test) if df_test is not None else None
    return model, transformed_train, transformed_test


def add_word2vec_features(
    df_train,
    words_col: str = "words_trope",
    genre_vector_col: str = "genre_vector",
    word2vec_col: str = "trope_w2v",
    output_col: str = "word2vec_features",
    vector_size: int = 512,
):
    """Fit Word2Vec trope embeddings and assemble them with genre vectors.

    Feature set meaning:
    ``word2vec_features`` represents dense Word2Vec embeddings learned from
    tokenized LLM tropes, concatenated with the genre vector.

    Default parameters used by the Word2Vec feature pipeline:
    - Word2Vec: ``vectorSize=512``
    - input column: ``words_trope``
    - output column: ``trope_w2v``
    - VectorAssembler: ``[trope_w2v, genre_vector]`` -> ``word2vec_features``
    """
    from pyspark.ml.feature import VectorAssembler, Word2Vec

    word2vec = Word2Vec(vectorSize=vector_size, inputCol=words_col, outputCol=word2vec_col)
    w2v_model = word2vec.fit(df_train)
    transformed_train = w2v_model.transform(df_train)
    assembler_w2v = VectorAssembler(
        inputCols=[word2vec_col, genre_vector_col],
        outputCol=output_col,
    )
    return w2v_model, assembler_w2v.transform(transformed_train)


def describe_feature_sets() -> Tuple[str, ...]:
    """Return human-readable descriptions of generated Spark ML feature sets."""
    return (
        "output_features_1.csv..output_features_6.csv: LLM-enriched review chunks with clean_trope and genres.",
        "genre_vector: CountVectorizer encoding of comma-separated LLM genre labels.",
        "tfidf_features: HashingTF/IDF vector of clean_trope concatenated with genre_vector.",
        "reviewText_tfidf_features: HashingTF/IDF vector of full reviewText concatenated with genre_vector.",
        "word2vec_features: Word2Vec embedding of words_trope concatenated with genre_vector.",
    )
