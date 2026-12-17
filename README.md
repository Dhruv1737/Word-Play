# Word Relationship Explorer

An interactive NLP application that explores word relationships using **Word2Vec embeddings**. It lets you compare two Word2Vec training architectures—**CBOW** and **Skip-gram**—and inspect their learned word vectors through similarity search, vector arithmetic, and a 2D PCA projection.

**Live app:** https://word-play-py.streamlit.app/  
**GitHub:** https://github.com/Dhruv1737/Word-Play

---

## Features

- **Model selection:** Switch between the trained CBOW and Skip-gram embeddings.
- **Similar-word search:** Enter a word and retrieve its nearest neighbours by cosine similarity.
- **Word similarity:** Calculate cosine similarity between two words.
- **Word analogy:** Explore vector arithmetic, such as `king + woman - man`.
- **Embedding visualization:** Project a query word and its nearest neighbours into two dimensions using PCA.
- **Model information:** View the selected model's vocabulary size and embedding dimension.

## Demo

Try the deployed application: **[Word Relationship Explorer](https://word-play-py.streamlit.app/)**

## Dataset and training

The embeddings were trained in Google Colab using the **Brown Corpus**, accessed through NLTK. The corpus was lowercased and filtered to retain alphabetic tokens. After preprocessing, the training data contained:

| Corpus statistic | Value |
|---|---:|
| Sentences | 55,820 |
| Word occurrences | 980,770 |
| Vocabulary retained by each model | 13,344 |

Both architectures were trained with the same main configuration to make their outputs easier to compare:

| Parameter | Value |
|---|---:|
| Embedding dimensions | 100 |
| Context window | 5 |
| Minimum word frequency (`min_count`) | 5 |
| Training epochs | 10 |

- **CBOW:** predicts a target word from surrounding context words (`sg=0`).
- **Skip-gram:** predicts surrounding context words from a target word (`sg=1`).

The trained word vectors are saved as Gensim `KeyedVectors` files. The Streamlit app loads these files directly; it does **not** retrain Word2Vec when a user opens the app.

## Tech stack

- **Python 3.12**
- **Gensim** — Word2Vec embeddings and similarity operations
- **Streamlit** — interactive web application
- **NumPy / Pandas** — numerical operations and tabular results
- **Scikit-learn** — PCA dimensionality reduction
- **Matplotlib** — embedding visualization
- **Google Colab** — corpus preparation and model training

## Repository structure

```text
Word-Play/
├── app.py
├── requirements.txt
└── models/
    ├── cbow_vectors.kv
    └── skipgram_vectors.kv
```

Keep the `models/` directory and both `.kv` files in this structure. The application loads them using paths relative to `app.py`.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Dhruv1737/Word-Play.git
cd Word-Play
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the app

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) in the terminal.

## Deploy on Streamlit Community Cloud

1. Make sure the repository contains `app.py`, `requirements.txt`, and the complete `models/` directory.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
3. Create an app and select this repository.
4. Set the branch to `main` and the main file path to `app.py`.
5. In the deployment's advanced settings, select **Python 3.12**.
6. Deploy the app.

Python 3.12 is specified because the deployed environment previously attempted to build Gensim under Python 3.14 and failed while compiling its native extensions.

## How the app works

1. The user selects CBOW or Skip-gram in the sidebar.
2. Streamlit loads the corresponding `.kv` file using Gensim's `KeyedVectors` and caches the loaded vectors.
3. The selected feature calls the vector operations:
   - `most_similar()` for nearest neighbours and analogy results.
   - `similarity()` for cosine similarity between two words.
   - PCA for a two-dimensional projection of the query word and its nearest neighbours.

## Limitations

- **Static embeddings:** Each word has one learned vector, regardless of its meaning in a particular sentence. For example, different senses of `bank` are not represented separately.
- **Corpus dependence:** Similarity results reflect word co-occurrence patterns in the Brown Corpus. They are contextual associations, not dictionary definitions or guaranteed synonyms.
- **Vocabulary coverage:** Words that were not retained during training cannot be queried.
- **Analogy quality:** Vector arithmetic is exploratory; the result is not guaranteed to match the expected answer.
- **PCA projection:** The 2D plot is a reduced view of high-dimensional vectors and may distort distances and neighbourhood relationships.

## Future improvements

- Evaluate CBOW and Skip-gram on standard word-similarity and analogy benchmarks.
- Experiment with larger or domain-specific corpora and different training parameters.
- Add FastText to handle out-of-vocabulary and morphologically related words.
- Compare static Word2Vec embeddings with contextual embeddings from Transformer models.

---

## Author

**Dhruv Sharma**  
GitHub: [@Dhruv1737](https://github.com/Dhruv1737)
