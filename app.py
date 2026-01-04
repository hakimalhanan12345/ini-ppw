import gradio as gr
import pymupdf
import nltk
import networkx as nx
import pandas as pd
import numpy as np
import unicodedata
from collections import defaultdict, Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ======================
# NLTK SETUP
# ======================
nltk.download("punkt")
nltk.download("stopwords")

stop_words = set(stopwords.words("indonesian"))

# ======================
# CORE FUNCTION
# ======================
def keyword_graph_pagerank(pdf_file):

    # === PDF TO TEXT ===
    doc = pymupdf.open(pdf_file.name)
    text = ""
    for page in doc:
        text += page.get_text()

    # === PREPROCESSING ===
    def normalize(token):
        return unicodedata.normalize("NFKD", token)\
            .encode("ascii", "ignore")\
            .decode("utf-8")

    tokens = [
        normalize(w)
        for w in word_tokenize(text.lower())
        if w.isalpha() and w not in stop_words and len(w) > 3
    ]

    # === UNIGRAM + BIGRAM ===
    all_tokens = []
    for i in range(len(tokens) - 1):
        all_tokens.append(tokens[i])
        all_tokens.append(tokens[i] + " " + tokens[i+1])

    # === CO-OCCURRENCE ===
    window = 3
    co = defaultdict(Counter)

    for i, token in enumerate(all_tokens):
        for j in range(max(0, i-window), min(len(all_tokens), i+window)):
            if i != j:
                co[token][all_tokens[j]] += 1

    # === GRAPH ===
    vocab = list(set(all_tokens))
    idx = {v: i for i, v in enumerate(vocab)}
    matrix = np.zeros((len(vocab), len(vocab)))

    for t, neighbors in co.items():
        for n, c in neighbors.items():
            matrix[idx[t]][idx[n]] = c

    df = pd.DataFrame(matrix, index=vocab, columns=vocab)
    G = nx.from_pandas_adjacency(df)

    # === PAGERANK (PURE PYTHON) ===
    pagerank = nx.pagerank(G, alpha=0.85)

    result = (
        pd.DataFrame(pagerank.items(), columns=["Keyword", "PageRank"])
        .sort_values("PageRank", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    return result

# ======================
# GRADIO UI
# ======================
demo = gr.Interface(
    fn=keyword_graph_pagerank,
    inputs=gr.File(file_types=[".pdf"], label="Upload PDF Dokumen"),
    outputs=gr.Dataframe(label="Top 20 Keyword (PageRank)"),
    title="Ekstraksi Keyword Berbasis Graph PageRank",
    description="Menggunakan Graph Co-occurrence + PageRank tanpa SciPy (Pure NetworkX)"
)

demo.launch()
