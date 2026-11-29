"""TF-IDF vector space search, snippet extraction, and optional LSA semantic search."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brain.index import Index, IndexedDoc
from brain.tokenizer import stem_word, tokenize


@dataclass
class SearchResult:
    """Ranked search result item."""

    path: str
    title: str
    score: float
    snippet: str
    tags: list[str] = field(default_factory=list)
    highlights: list[tuple[int, int]] = field(default_factory=list)  # (start, end) offsets in snippet


_MD_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^[ \t]*>[ \t]?", re.MULTILINE), ""),  # > blockquote
    (re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+", re.MULTILINE), ""),  # list markers
    (re.compile(r"\[\[([^\]|]*)\|([^\]]*)\]\]"), r"\2"),  # [[target|label]] -> label
    (re.compile(r"\[\[([^\]]*)\]\]"), r"\1"),  # [[link]] -> link
    (re.compile(r"!?\[([^\]]*)\]\([^)]*\)"), r"\1"),  # [text](url) -> text
    (re.compile(r"`([^`\n]*)`"), r"\1"),  # `code`
    (re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1"), r"\2"),  # **bold** / __bold__
    (re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])"), r"\1"),  # *italic*
    (re.compile(r"(?<!\w)_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)"), r"\1"),  # _italic_ (not snake_case)
]
_DISPLAY_MATH = re.compile(r"\$\$[\s\S]*?\$\$")  # $$ ... $$ blocks: unreadable as prose
_INLINE_MATH = re.compile(r"\$([^$\n]+?)\$")
_LATEX_WRAPPER = re.compile(r"\\(?:text|mathbf|mathrm|mathit|operatorname)\{([^{}]*)\}")
_LATEX_COMMAND = re.compile(r"\\([A-Za-z]+)")


def _plain_math(m: re.Match[str]) -> str:
    """$\\lambda \\sum w_i^2$ -> 'lambda sum w_i^2'; $K$ -> 'K'."""
    expr = _LATEX_WRAPPER.sub(r"\1", m.group(1))
    return _LATEX_COMMAND.sub(r"\1", expr).replace("{", "").replace("}", "")


def _strip_inline_markdown(text: str) -> str:
    """Remove Markdown markup (emphasis, links, code ticks, math, list and quote
    markers) so snippets read as plain prose. Runs before match offsets are
    computed, so highlight spans stay aligned with the returned text."""
    text = _DISPLAY_MATH.sub(" ", text)
    for pattern, repl in _MD_RULES:
        text = pattern.sub(repl, text)
    return _INLINE_MATH.sub(_plain_math, text)


def extract_snippet(
    content: str,
    query_stems: set[str],
    raw_query_words: set[str],
    window_size: int = 150,
) -> tuple[str, list[tuple[int, int]]]:
    """Find the densest ~150 character window containing query terms and mark match spans.

    Returns:
        (snippet_text, highlight_spans_in_snippet)
    """
    if not content:
        return "", []

    # Clean markdown formatting for readability
    clean = re.sub(r"```[\s\S]*?```", " ", content)
    clean = re.sub(r"^---[\s\S]*?---\s*", "", clean)  # strip frontmatter
    clean = re.sub(r"^#{1,6}\s+", "", clean, flags=re.MULTILINE)  # strip # from headings
    clean = _strip_inline_markdown(clean)
    clean = re.sub(r"\s+", " ", clean).strip()

    if not clean:
        return "", []

    # Find word boundaries and match against query
    matches: list[tuple[int, int]] = []
    word_pattern = re.compile(r"\b[a-zA-Z0-9]+(?:'[a-zA-Z]+)?\b")

    for m in word_pattern.finditer(clean):
        word = m.group(0).lower()
        if word in raw_query_words or stem_word(word) in query_stems:
            matches.append((m.start(), m.end()))

    if not matches:
        # Fallback to first ~window_size chars
        snippet = clean[:window_size].strip()
        if len(clean) > window_size:
            snippet += "..."
        return snippet, []

    # Find the window containing maximum number of unique terms and total matches
    best_start = 0
    best_end = min(len(clean), window_size)
    best_score = -1

    for start_match_idx, (m_start, _) in enumerate(matches):
        target_end = m_start + window_size
        # Collect matches in [m_start, target_end]
        window_matches: list[tuple[int, int]] = []
        unique_stems: set[str] = set()

        for s, e in matches[start_match_idx:]:
            if s > target_end:
                break
            window_matches.append((s, e))
            w = clean[s:e].lower()
            unique_stems.add(stem_word(w))

        # Density score: unique terms weighted 100 + total matches
        score = len(unique_stems) * 100 + len(window_matches)
        if score > best_score:
            best_score = score
            best_start = m_start
            best_end = min(len(clean), target_end)

    # Expand boundaries slightly to nearest space
    actual_start = best_start
    if actual_start > 0:
        prev_space = clean.rfind(" ", max(0, actual_start - 20), actual_start)
        if prev_space != -1:
            actual_start = prev_space + 1

    actual_end = best_end
    if actual_end < len(clean):
        next_space = clean.find(" ", actual_end, min(len(clean), actual_end + 20))
        if next_space != -1:
            actual_end = next_space

    prefix = "..." if actual_start > 0 else ""
    suffix = "..." if actual_end < len(clean) else ""
    raw_snippet = clean[actual_start:actual_end]
    full_snippet = prefix + raw_snippet + suffix

    # Calculate highlight spans relative to full_snippet
    prefix_len = len(prefix)
    highlights: list[tuple[int, int]] = []
    for s, e in matches:
        if s >= actual_start and e <= actual_end:
            h_start = prefix_len + (s - actual_start)
            h_end = prefix_len + (e - actual_start)
            highlights.append((h_start, h_end))

    return full_snippet, highlights


# LSA rank selection: keep enough latent dimensions to explain LSA_ENERGY of the
# squared singular-value mass, within [LSA_MIN_RANK, LSA_MAX_RANK].
LSA_ENERGY = 0.80
LSA_MIN_RANK = 2
LSA_MAX_RANK = 100
SINGULAR_EPS = 1e-9
# Latent-space cosine scores at or below this are treated as noise and dropped.
MIN_SEMANTIC_SCORE = 0.01


def choose_lsa_rank(singular_values: Any) -> int:
    """Pick the LSA rank k from singular values (sorted descending).

    Dimensions with numerically zero singular values are never kept, so
    Sigma^-1 is always well defined. Among the rest, keep the smallest k that
    explains LSA_ENERGY of the total energy, clamped to [LSA_MIN_RANK, LSA_MAX_RANK].
    """
    positive = [float(v) for v in singular_values if float(v) > SINGULAR_EPS]
    rank = len(positive)
    if rank == 0:
        return 0

    total = sum(v * v for v in positive)
    running = 0.0
    k = rank
    for i, v in enumerate(positive, start=1):
        running += v * v
        if running / total >= LSA_ENERGY:
            k = i
            break

    k = max(k, LSA_MIN_RANK)
    k = min(k, LSA_MAX_RANK, rank)
    return k


# Tag boosting: each tag that the query matches multiplies the score by (1 + TAG_BOOST),
# counting at most MAX_BOOSTED_TAGS tags so heavily tagged notes cannot dominate.
TAG_BOOST = 0.25
MAX_BOOSTED_TAGS = 2


def count_matching_tags(tags: list[str], query_stems: set[str]) -> int:
    """Count tags whose every token appears in the query.

    Tags are tokenized like body text, so "#machine-learning" matches the query
    "machine learning" and "#transformers" matches "transformer".
    """
    if not query_stems:
        return 0
    matched = 0
    for tag in tags:
        tag_stems = set(tokenize(tag.replace("-", " ").replace("_", " "), stem=True))
        if tag_stems and tag_stems <= query_stems:
            matched += 1
    return matched


def tag_boost_factor(tags: list[str], query_stems: set[str]) -> float:
    """Multiplicative ranking boost for notes whose tags match the query."""
    matched = min(count_matching_tags(tags, query_stems), MAX_BOOSTED_TAGS)
    return 1.0 + TAG_BOOST * matched


class SearchEngine:
    """Ranked search engine supporting TF-IDF cosine similarity and optional LSA."""

    def __init__(self, index: Index) -> None:
        self.index = index

    def _build_query_vector(self, query_tokens: list[str]) -> tuple[dict[str, float], float]:
        """Build normalized TF-IDF vector for query tokens."""
        counts = Counter(query_tokens)
        weights: dict[str, float] = {}
        sum_sq = 0.0

        for term, count in counts.items():
            if term in self.index.idfs:
                tf = 1.0 + math.log(count)
                idf = self.index.idfs[term]
                w = tf * idf
                weights[term] = w
                sum_sq += w * w

        norm = math.sqrt(sum_sq)
        if norm == 0.0:
            return {}, 0.0

        normalized = {term: w / norm for term, w in weights.items()}
        return normalized, norm

    def search_keyword(
        self,
        query: str,
        k: int = 10,
        tag: str | None = None,
    ) -> list[SearchResult]:
        """Ranked cosine similarity search over TF-IDF vectors."""
        if not query.strip() or self.index.total_docs == 0:
            return []

        raw_query_words = set(re.findall(r"\b[a-zA-Z0-9]+(?:'[a-zA-Z]+)?\b", query.lower()))
        query_stems_list = tokenize(query, stem=True)
        query_stems_set = set(query_stems_list)

        q_vec, q_norm = self._build_query_vector(query_stems_list)
        if q_norm == 0.0:
            return []

        # Accumulate dot product scores using inverted index
        scores: dict[str, float] = defaultdict(float)
        for term, q_weight in q_vec.items():
            postings = self.index.inverted_index.get(term, {})
            for doc_path, doc_weight in postings.items():
                scores[doc_path] += q_weight * doc_weight

        # Filter by tag if requested
        tag_lower = tag.lower().lstrip("#") if tag else None

        candidates: list[tuple[str, float, IndexedDoc]] = []
        for doc_path, score in scores.items():
            if score <= 0.0:
                continue
            doc = self.index.docs.get(doc_path)
            if not doc:
                continue
            if tag_lower and tag_lower not in [t.lower() for t in doc.tags]:
                continue
            candidates.append((doc_path, score * tag_boost_factor(doc.tags, query_stems_set), doc))

        return self._top_k_with_snippets(candidates, k, query_stems_set, raw_query_words)

    def _top_k_with_snippets(
        self,
        candidates: list[tuple[str, float, IndexedDoc]],
        k: int,
        query_stems: set[str],
        raw_query_words: set[str],
    ) -> list[SearchResult]:
        """Rank candidates, then read files and build snippets only for the top k.

        Snippets never affect ranking, so extracting them for every match (as
        earlier versions did) wasted disk reads and stemming on results that
        were thrown away by the final [:k] slice.
        """
        # Sort by score desc, then by path asc for deterministic tie-breaking
        candidates.sort(key=lambda c: (-c[1], c[0]))

        results: list[SearchResult] = []
        for doc_path, score, doc in candidates[:k]:
            full_file = self.index.base_dir / doc_path
            content = ""
            if full_file.exists():
                try:
                    content = full_file.read_text(encoding="utf-8")
                except Exception:
                    content = ""

            snippet, highlights = extract_snippet(
                content=content,
                query_stems=query_stems,
                raw_query_words=raw_query_words,
            )
            results.append(
                SearchResult(
                    path=doc_path,
                    title=doc.title,
                    score=score,
                    snippet=snippet,
                    tags=doc.tags,
                    highlights=highlights,
                )
            )
        return results

    def _get_lsa_matrices(self) -> tuple[Any, Any, Any, list[str], list[str]]:
        """Compute or retrieve cached SVD matrices for Latent Semantic Analysis.

        Returns:
            (Uk, inv_Sigma_k, doc_vectors_k, vocab_list, doc_paths)
        """
        try:
            import numpy as np
        except ImportError as err:
            raise ImportError("numpy is required for semantic search: pip install numpy") from err

        if self.index.svd_cache is not None:
            cache = self.index.svd_cache
            return (
                cache["Uk"],
                cache["inv_Sigma_k"],
                cache["doc_vectors_k"],
                cache["vocab"],
                cache["doc_paths"],
            )

        doc_paths = sorted(self.index.docs.keys())
        vocab = sorted(self.index.doc_freqs.keys())
        m = len(vocab)
        n = len(doc_paths)

        if m == 0 or n == 0:
            raise ValueError("Index vocabulary or document set is empty")

        vocab_index = {term: i for i, term in enumerate(vocab)}
        A = np.zeros((m, n), dtype=np.float64)

        for j, p in enumerate(doc_paths):
            doc = self.index.docs[p]
            for term, weight in doc.weights.items():
                if term in vocab_index:
                    A[vocab_index[term], j] = weight

        # SVD: A = U * Sigma * V^T
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        k = choose_lsa_rank(s)
        if k == 0:
            raise ValueError("Index has no non-zero term weights for semantic search")

        Uk = U[:, :k]  # (m, k)
        sk = s[:k]  # (k,) -- all strictly positive by construction of choose_lsa_rank
        inv_sk = 1.0 / sk

        # Document representations in latent space: columns of Vt[:k, :]
        doc_vectors_k = Vt[:k, :]  # (k, n)
        # Normalize document vectors in latent space
        norms = np.linalg.norm(doc_vectors_k, axis=0, keepdims=True)
        norms = np.where(norms > 1e-9, norms, 1.0)
        doc_vectors_k = doc_vectors_k / norms

        self.index.svd_cache = {
            "Uk": Uk,
            "inv_Sigma_k": inv_sk,
            "doc_vectors_k": doc_vectors_k,
            "vocab": vocab,
            "doc_paths": doc_paths,
        }

        return Uk, inv_sk, doc_vectors_k, vocab, doc_paths

    def search_semantic(
        self,
        query: str,
        k: int = 10,
        tag: str | None = None,
    ) -> list[SearchResult]:
        """Latent Semantic Analysis search (LSA) projecting query via q_k = Sigma^-1 * U^T * q."""
        try:
            import numpy as np
        except ImportError as err:
            raise ImportError("numpy is required for semantic search: pip install numpy") from err

        if not query.strip() or self.index.total_docs == 0:
            return []

        try:
            Uk, inv_sk, doc_vectors_k, vocab, doc_paths = self._get_lsa_matrices()
        except ValueError:
            # Degenerate index (e.g. every note is only stopwords): nothing to rank.
            return []
        vocab_index = {term: i for i, term in enumerate(vocab)}

        query_stems_list = tokenize(query, stem=True)
        q_vec, q_norm = self._build_query_vector(query_stems_list)
        if q_norm == 0.0:
            return []

        # Vector q in vocabulary space
        q = np.zeros(len(vocab), dtype=np.float64)
        for term, w in q_vec.items():
            if term in vocab_index:
                q[vocab_index[term]] = w

        # Query projection (folding-in): q_k = Sigma^-1 * U^T * q
        qk = inv_sk * (Uk.T @ q)  # element-wise multiply with Sigma^-1
        qk_norm = np.linalg.norm(qk)
        if qk_norm > 1e-9:
            qk = qk / qk_norm
        else:
            return []

        # Cosine similarity in latent space: qk . d_j
        scores_arr = qk @ doc_vectors_k  # shape: (n,)

        raw_query_words = set(re.findall(r"\b[a-zA-Z0-9]+(?:'[a-zA-Z]+)?\b", query.lower()))
        query_stems_set = set(query_stems_list)
        tag_lower = tag.lower().lstrip("#") if tag else None

        candidates: list[tuple[str, float, IndexedDoc]] = []
        for j, score in enumerate(scores_arr):
            score_val = float(score)
            if score_val <= MIN_SEMANTIC_SCORE:
                continue
            doc_path = doc_paths[j]
            doc = self.index.docs.get(doc_path)
            if not doc:
                continue
            if tag_lower and tag_lower not in [t.lower() for t in doc.tags]:
                continue
            candidates.append((doc_path, score_val * tag_boost_factor(doc.tags, query_stems_set), doc))

        return self._top_k_with_snippets(candidates, k, query_stems_set, raw_query_words)

    def search(
        self,
        query: str,
        k: int = 10,
        tag: str | None = None,
        semantic: bool = False,
    ) -> list[SearchResult]:
        """Dispatch search to keyword or semantic mode."""
        if semantic:
            return self.search_semantic(query, k=k, tag=tag)
        return self.search_keyword(query, k=k, tag=tag)
