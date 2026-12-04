"""Sentence embeddings.

Default: a multilingual sentence-transformers model (paraphrases land close together).
Fallback: hashed character n-grams, so the pipeline still runs offline. The fallback
catches copy-paste and light edits but NOT real paraphrasing; use it only for testing.
"""
import warnings

import numpy as np


class HashingEncoder:
    name = "hashing"
    dim = 384

    def __init__(self):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.v = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=self.dim,
                                   alternate_sign=False, norm="l2", lowercase=True)

    def encode(self, texts, batch_size=None):
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.v.transform(list(texts)).toarray().astype(np.float32)


class SentenceEncoder:
    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)
        self.name = name
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts, batch_size=64):
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 2000).astype(np.float32)


_CACHE = {}


def get_encoder(name="paraphrase-multilingual-MiniLM-L12-v2", allow_fallback=True):
    if name in _CACHE:
        return _CACHE[name]
    enc = None
    if name and name != "hashing":
        try:
            enc = SentenceEncoder(name)
        except Exception as e:  # missing package, no internet for the first download, ...
            if not allow_fallback:
                raise
            warnings.warn(f"Sentence model '{name}' unavailable ({type(e).__name__}: {e}). "
                          "Using the hashing fallback; paraphrase detection will be weak.")
    enc = enc or HashingEncoder()
    _CACHE[name] = enc
    return enc


def mean_pairwise_cosine(E):
    """Average cosine similarity over all pairs, in O(n*d)."""
    n = len(E)
    if n < 2:
        return 0.0
    s = E.sum(0)
    return float((s @ s - (E * E).sum()) / (n * (n - 1)))


def centrality(E):
    """Each post's mean similarity to the others (non-neural evidence ranking)."""
    n = len(E)
    if n < 2:
        return np.ones(n, dtype=np.float32)
    return ((E @ E.sum(0)) - (E * E).sum(1)) / (n - 1)
