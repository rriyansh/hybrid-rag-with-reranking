"""Keyword retrieval helpers for small and multilingual PDF collections."""
from unicodedata import category, normalize

from rank_bm25 import BM25Plus

def tokenize(text):
    words = []
    word = []
    for char in normalize("NFKC", text).casefold():
        kind = category(char)[0]
        if kind in "LN" or (kind == "M" and word):
            word.append(char)
        elif word:
            words.append("".join(word))
            word.clear()
    if word:
        words.append("".join(word))
    return words


def build_keyword_index(texts):
    corpus = [tokenize(text) for text in texts]
    # A punctuation-only collection has no lexical matches. It can still
    # participate in vector search without constructing a zero-length index.
    return BM25Plus(corpus, delta=0) if any(corpus) else None


def keyword_hits(index, query, limit):
    terms = list(dict.fromkeys(tokenize(query)))
    if index is None or not terms:
        return []
    scores = index.get_scores(terms)
    matched = (i for i, score in enumerate(scores) if score > 0)
    return sorted(matched, key=lambda i: (-scores[i], i))[:limit]
