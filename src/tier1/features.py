"""Multi-view stylometric features, prompt clustering, and within-prompt centering."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from scipy.sparse import csr_matrix, diags, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

FUNCTION_WORDS = frozenset(
    [
        "a", "an", "the", "and", "or", "but", "if", "while", "although", "because", "as", "so",
        "than", "that", "which", "who", "whom", "whose", "this", "these", "those", "it", "its",
        "they", "them", "their", "theirs", "he", "him", "his", "she", "her", "hers", "we", "us",
        "our", "ours", "you", "your", "yours", "i", "me", "my", "mine", "in", "on", "at", "to",
        "from", "with", "without", "for", "of", "by", "over", "under", "between", "through",
        "into", "about", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might",
        "must", "not", "no", "nor", "all", "any", "some", "each", "every", "both", "either",
        "neither", "other", "another", "such", "only", "also", "just", "very", "too", "more",
        "most", "less", "least", "here", "there", "when", "where", "why", "how", "what",
        "whether", "then", "now", "still", "yet", "even", "much", "many", "few", "little",
    ]
)

# 4-view stylometric TF-IDF specs inspired by top public Kaggle sparse models (svc4 / ntl660).
DEFAULT_VIEW_SPECS: tuple[tuple[str, int, int, int, float], ...] = (
    ("char", 3, 5, 250_000, 1.0),
    ("word", 1, 3, 180_000, 0.7),
    ("shape", 2, 6, 60_000, 0.5),
    ("function", 1, 3, 50_000, 0.5),
)

TYPOGRAPHY_MARKS: tuple[str, ...] = (
    " — ",
    "—",
    "–",
    "’",
    "‘",
    "“",
    "”",
    "«",
    "»",
    '"',
    ";",
    ":",
    "(",
    ")",
    "[",
    "]",
    "**",
    "`",
    "…",
    "•",
    "\n",
    "\n\n",
    "e.g.",
    "i.e.",
    "However,",
    "Overall,",
    "In conclusion",
    "Therefore,",
    "Moreover,",
    "\t",
    " - ",
    " = ",
    "\n- ",
    "\n1.",
    "###",
    "```",
    "> ",
)

STYLE_MARKERS: tuple[str, ...] = (
    ",",
    ".",
    ";",
    ":",
    "!",
    "?",
    "—",
    " — ",
    "–",
    "’",
    "‘",
    "“",
    "”",
    "'",
    '"',
    "(",
    ")",
    "[",
    "]",
    "*",
    "**",
    " - ",
    "  ",
)

STYLE_FUNCTIONS: tuple[str, ...] = (
    "the",
    "and",
    "but",
    "which",
    "however",
    "therefore",
    "moreover",
    "because",
    "perhaps",
    "might",
    "would",
    "could",
    "should",
    "also",
    "although",
    "overall",
    "finally",
    "we",
    "you",
    "i",
)

_WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_SHAPE_RE = re.compile(r"[^\W\d_]+")
_SENT_RE = re.compile(r"[.!?]+")


def transform_text_view(texts: Sequence[str], view: str) -> list[str]:
    """Transform texts into topic-agnostic shape or function-word views."""
    if view in ("char", "word"):
        return [t if isinstance(t, str) else str(t) for t in texts]
    if view == "shape":
        return [
            _SHAPE_RE.sub(lambda m: "X" if m[0].isupper() else "x", str(t))
            for t in texts
        ]
    if view == "function":
        out = []
        for t in texts:
            toks = _TOKEN_RE.findall(str(t))
            out.append(
                " ".join(
                    w.lower() if (w.lower() in FUNCTION_WORDS or not w.isalnum()) else "CONTENT"
                    for w in toks
                )
            )
        return out
    raise ValueError(f"Unknown text view: {view}")


class MultiViewTfidf:
    """Weighted multi-view TF-IDF vectorizer (char, word, shape, function)."""

    def __init__(
        self,
        view_specs: Sequence[tuple[str, int, int, int, float]] = DEFAULT_VIEW_SPECS,
        min_df: int = 2,
    ) -> None:
        self.view_specs = tuple(view_specs)
        self.min_df = min_df
        self.vectorizers_: list[tuple[str, float, TfidfVectorizer]] = []

    def fit_transform(self, texts: Sequence[str]) -> csr_matrix:
        self.vectorizers_ = []
        blocks = []
        for view, lo, hi, max_feat, weight in self.view_specs:
            analyzer = "char" if view == "shape" else ("word" if view == "function" else view)
            kwargs: dict = {
                "analyzer": analyzer,
                "ngram_range": (lo, hi),
                "lowercase": False,
                "sublinear_tf": True,
                "min_df": self.min_df,
                "max_features": max_feat,
                "dtype": np.float32,
            }
            if analyzer == "word":
                kwargs["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
            vec = TfidfVectorizer(**kwargs)
            prepared = transform_text_view(texts, view)
            try:
                mat = vec.fit_transform(prepared)
            except ValueError:
                # Fallback if tiny synthetic dataset has empty vocab at min_df > 1
                kwargs["min_df"] = 1
                vec = TfidfVectorizer(**kwargs)
                mat = vec.fit_transform(prepared)
            if weight != 1.0:
                mat = mat * np.float32(weight)
            self.vectorizers_.append((view, weight, vec))
            blocks.append(mat)
        return hstack(blocks, format="csr", dtype=np.float32)

    def transform(self, texts: Sequence[str]) -> csr_matrix:
        blocks = []
        for view, weight, vec in self.vectorizers_:
            mat = vec.transform(transform_text_view(texts, view))
            if weight != 1.0:
                mat = mat * np.float32(weight)
            blocks.append(mat)
        return hstack(blocks, format="csr", dtype=np.float32)


def extract_stylometric_features(texts: Sequence[str]) -> np.ndarray:
    """Extract dense topic-agnostic stylometric and punctuation rhythm features."""
    rows = []
    for raw in texts:
        text = raw if isinstance(raw, str) else str(raw)
        tokens = _WORD_RE.findall(text)
        n_tok = max(1, len(tokens))
        n_char = max(1, len(text))
        lower = [t.lower() for t in tokens]
        lengths = np.array([len(t) for t in tokens], dtype=np.float64) if tokens else np.zeros(1)
        n_sent = max(1, len(_SENT_RE.findall(text)))

        shape_feats = [
            np.log1p(len(tokens)),
            np.log1p(len(text)),
            n_char / n_tok,
            len(set(lower)) / n_tok,
            float(lengths.mean()),
            float(lengths.std()),
            float((lengths >= 9).mean()),
            n_tok / n_sent,
            n_sent * 1000.0 / n_char,
            sum(c.isupper() for c in text) / n_char,
            sum(c.isdigit() for c in text) / n_char,
            sum(ord(c) > 127 for c in text) / n_char,
            sum(c.isspace() for c in text) / n_char,
        ]
        marker_counts = np.array([text.count(m) for m in STYLE_MARKERS], dtype=np.float64)
        marker_per_tok = marker_counts / n_tok
        marker_per_1k = marker_counts * (1000.0 / n_char)
        func_rates = np.array([lower.count(w) / n_tok for w in STYLE_FUNCTIONS], dtype=np.float64)
        rows.append(np.concatenate([shape_feats, marker_per_tok, marker_per_1k, func_rates]))
    return np.asarray(rows, dtype=np.float64)


def capped_agglo(similarity: np.ndarray, cap: int = 18, thr: float = 0.15) -> np.ndarray:
    """Average-linkage agglomerative clustering capped at `cap` items per cluster."""
    count = len(similarity)
    rows = np.arange(count)
    labels = rows.copy()
    if count <= 1 or cap < 2:
        return labels

    scores = similarity.astype(np.float32, copy=True)
    np.fill_diagonal(scores, -np.inf)
    sizes = np.ones(count, dtype=np.int32)
    active = np.ones(count, dtype=bool)
    best_neighbor = scores.argmax(axis=1)
    best_score = scores[rows, best_neighbor].copy()

    while True:
        left = int(best_score.argmax())
        if not np.isfinite(best_score[left]) or best_score[left] < thr:
            break
        right = int(best_neighbor[left])
        merged_size = sizes[left] + sizes[right]
        scores[left] = (sizes[left] * scores[left] + sizes[right] * scores[right]) / merged_size
        scores[:, left] = scores[left]
        scores[left, left] = -np.inf
        scores[right, :] = -np.inf
        scores[:, right] = -np.inf
        active[right] = False
        best_score[right] = -np.inf
        sizes[left] = merged_size
        labels[labels == right] = left

        needs_search = (best_neighbor == left) | (best_neighbor == right) | (rows == left)
        for row in np.flatnonzero(active & needs_search):
            eligible = np.where(sizes[row] + sizes <= cap, scores[row], -np.inf)
            best_neighbor[row] = int(eligible.argmax())
            best_score[row] = eligible[best_neighbor[row]]

        candidate = scores[:, left]
        preferred = (candidate > best_score) | ((candidate == best_score) & (left < best_neighbor))
        improves = active & (sizes + merged_size <= cap) & np.isfinite(candidate) & preferred
        best_neighbor[improves] = left
        best_score[improves] = candidate[improves]

    _, compact = np.unique(labels, return_inverse=True)
    return compact


def infer_prompt_groups(
    texts: Sequence[str],
    cap: int = 18,
    thr: float = 0.15,
    max_df: float = 0.05,
) -> np.ndarray:
    """Cluster texts into inferred prompt groups using content-word TF-IDF cosine similarity."""
    n = len(texts)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    eff_max_df = max_df if (n * max_df >= 2.0) else 0.5
    try:
        vec = TfidfVectorizer(
            sublinear_tf=True,
            stop_words="english",
            min_df=2,
            max_df=eff_max_df,
            dtype=np.float32,
        )
        Xc = vec.fit_transform(texts)
        if Xc.shape[1] == 0:
            return np.arange(n, dtype=np.int64)
        sim = (Xc @ Xc.T).toarray()
        return capped_agglo(sim, cap=cap, thr=thr)
    except ValueError:
        return np.arange(n, dtype=np.int64)


def sparse_group_centre(
    X: csr_matrix,
    groups: Sequence | np.ndarray,
    lo: int = 2,
    hi: int = 18,
) -> csr_matrix:
    """Subtract within-prompt group mean from a sparse feature matrix."""
    X_csr = csr_matrix(X)
    _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    keep = np.flatnonzero((cnt >= lo) & (cnt <= hi))
    if not len(keep):
        return X_csr.copy()
    col = np.full(len(cnt), -1, dtype=np.int64)
    col[keep] = np.arange(len(keep), dtype=np.int64)
    rows = np.flatnonzero(col[inv] >= 0)
    M = csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, col[inv][rows])),
        shape=(X_csr.shape[0], len(keep)),
        dtype=np.float32,
    )
    means = diags((1.0 / cnt[keep]).astype(np.float32)) @ (M.T @ X_csr)
    return (X_csr - M @ means).tocsr()


def dense_group_centre(
    X: np.ndarray,
    groups: Sequence | np.ndarray,
    lo: int = 2,
    hi: int = 18,
) -> np.ndarray:
    """Subtract within-prompt group mean from a dense feature matrix."""
    out = np.asarray(X, dtype=np.float64).copy()
    _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    for g_id in np.flatnonzero((cnt >= lo) & (cnt <= hi)):
        mask = inv == g_id
        out[mask] -= out[mask].mean(axis=0, keepdims=True)
    return out
