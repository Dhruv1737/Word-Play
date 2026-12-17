
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from gensim.models import KeyedVectors
from sklearn.decomposition import PCA


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Word Relationship Explorer",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Word Relationship Explorer")

st.write(
    "Explore semantic relationships between words "
    "using Word2Vec embeddings."
)

st.caption(
    "Trained using the Brown Corpus with CBOW and Skip-gram."
)


# --------------------------------
# MODEL LOADING
# --------------------------------

BASE_DIR = Path(__file__).parent

MODEL_PATHS = {
    "CBOW": BASE_DIR / "models" / "cbow_vectors.kv",
    "Skip-gram": BASE_DIR / "models" / "skipgram_vectors.kv"
}


@st.cache_resource
def load_vectors(model_path):

    return KeyedVectors.load(str(model_path))


# --------------------------------
# MODEL SELECTION
# --------------------------------

st.sidebar.title("Model Settings")

model_name = st.sidebar.selectbox(
    "Choose Word2Vec architecture",
    ["CBOW", "Skip-gram"]
)

model_path = MODEL_PATHS[model_name]

if not model_path.exists():

    st.error(f"Model file not found: {model_path}")

    st.stop()

vectors = load_vectors(model_path)

st.sidebar.metric(
    "Vocabulary Size",
    len(vectors)
)

st.sidebar.metric(
    "Embedding Dimensions",
    vectors.vector_size
)


# --------------------------------
# FEATURES
# --------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "Similar Words",
    "Word Similarity",
    "Word Analogy",
    "Embedding Visualization"
])


# =================================
# TAB 1: SIMILAR WORDS
# =================================

with tab1:

    st.subheader("Find Similar Words")

    word = st.text_input(
        "Enter a word",
        value="king",
        key="similar_word"
    ).strip().lower()

    topn = st.slider(
        "Number of similar words",
        1,
        20,
        5,
        key="similar_topn"
    )

    if st.button("Find Similar Words"):

        if word not in vectors:

            st.warning(
                f"'{word}' is not present in the vocabulary."
            )

        else:

            results = vectors.most_similar(
                word,
                topn=topn
            )

            df = pd.DataFrame(
                results,
                columns=["Word", "Cosine Similarity"]
            )

            st.success(f"Similar words for '{word}'")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )


# =================================
# TAB 2: WORD SIMILARITY
# =================================

with tab2:

    st.subheader("Compare Two Words")

    col1, col2 = st.columns(2)

    with col1:

        word1 = st.text_input(
            "First word",
            value="king"
        ).strip().lower()

    with col2:

        word2 = st.text_input(
            "Second word",
            value="queen"
        ).strip().lower()

    if st.button("Calculate Similarity"):

        if word1 not in vectors:

            st.error(f"'{word1}' is not in vocabulary.")

        elif word2 not in vectors:

            st.error(f"'{word2}' is not in vocabulary.")

        else:

            score = vectors.similarity(
                word1,
                word2
            )

            st.metric(
                "Cosine Similarity",
                f"{score:.4f}"
            )

            st.write(
                f"Similarity between **{word1}** and **{word2}**"
            )


# =================================
# TAB 3: WORD ANALOGY
# =================================

with tab3:

    st.subheader("Word Analogy")

    st.write(
        "Example: king - man + woman ≈ queen"
    )

    positive_text = st.text_input(
        "Positive words (comma separated)",
        value="king, woman"
    )

    negative_text = st.text_input(
        "Negative words (comma separated)",
        value="man"
    )

    analogy_topn = st.slider(
        "Number of results",
        1,
        10,
        5,
        key="analogy_topn"
    )

    if st.button("Find Analogy"):

        positive = [
            w.strip().lower()
            for w in positive_text.split(",")
            if w.strip()
        ]

        negative = [
            w.strip().lower()
            for w in negative_text.split(",")
            if w.strip()
        ]

        all_words = positive + negative

        missing_words = [
            w for w in all_words
            if w not in vectors
        ]

        if not positive or not negative:

            st.warning(
                "Provide at least one positive and one negative word."
            )

        elif missing_words:

            st.error(
                f"Words missing from vocabulary: {missing_words}"
            )

        else:

            results = vectors.most_similar(
                positive=positive,
                negative=negative,
                topn=analogy_topn
            )

            df = pd.DataFrame(
                results,
                columns=["Predicted Word", "Similarity"]
            )

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )


# =================================
# TAB 4: EMBEDDING VISUALIZATION
# =================================

with tab4:

    st.subheader("Visualize Word Embeddings")

    st.write(
        "Explore a word and its nearest neighbours "
        "in a two-dimensional PCA projection."
    )

    query_word = st.text_input(
        "Enter a word to visualize",
        value="king",
        key="visual_word"
    ).strip().lower()

    number_of_neighbours = st.slider(
        "Number of neighbours to display",
        3,
        15,
        8
    )

    if st.button("Visualize Embeddings"):

        if query_word not in vectors:

            st.error(
                f"'{query_word}' is not present in vocabulary."
            )

        else:

            neighbours = vectors.most_similar(
                query_word,
                topn=number_of_neighbours
            )

            words = [
                query_word
            ] + [
                word for word, score in neighbours
            ]

            word_matrix = np.vstack([
                vectors[word]
                for word in words
            ])

            pca = PCA(
                n_components=2,
                random_state=42
            )

            reduced_vectors = pca.fit_transform(
                word_matrix
            )

            fig, ax = plt.subplots(figsize=(10, 6))

            ax.scatter(
                reduced_vectors[:, 0],
                reduced_vectors[:, 1]
            )

            for i, word in enumerate(words):

                ax.annotate(
                    word,
                    (
                        reduced_vectors[i, 0],
                        reduced_vectors[i, 1]
                    )
                )

            ax.set_title(
                f"PCA Visualization: {query_word}"
            )

            ax.set_xlabel("Principal Component 1")
            ax.set_ylabel("Principal Component 2")

            ax.grid(True)

            st.pyplot(fig)

            plt.close(fig)

            st.caption(
                "This is a local 2D projection of the selected "
                "word and its nearest neighbours. PCA may distort "
                "the original high-dimensional distances."
            )


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "Word Relationship Explorer | Built using Gensim, "
    "Scikit-learn and Streamlit"
)
