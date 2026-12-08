"""Deduplication.

- exact: `content_hash` - the same content gives the same hash, whatever the line endings or spacing;
  `exact_duplicates` picks the one copy of each hash that is kept, the others are dropped from the index;
- near: `near_duplicates` - pairs of documents whose word 5-shingles overlap above NEAR_DUP_JACCARD
  (versions of one policy, one template filled in for different people). Every pair is compared once:
  O(n^2) is fine for a folder; for millions of documents use MinHash + LSH.
  `superseded` decides which versions are outdated: they stay indexed (lineage, the access check) but are never
  retrieved for an answer.

Neither hides a current document behind one with another audience (country and access groups, which come from the
path): a copy or an older version is dropped only when everyone who could read it can read the one that is kept.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping
from itertools import combinations

from hr_compass.ingestion.domain.normalize import ZERO_WIDTH

logger = logging.getLogger(__name__)

SHINGLE_WORDS = 5
NEAR_DUP_JACCARD = 0.8      # shingle overlap above which two documents are near-duplicates


def canonical(text: str) -> str:
    """The form that is hashed: one Unicode form (NFKC), no invisible characters, every run of
    whitespace (spaces, tabs, line endings, blank lines, page breaks) as one space, no outer spaces.
    Case and punctuation are content, so they are kept."""
    text = ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))
    return re.sub(r"\s+", " ", text).strip()


def content_hash(text: str) -> str:
    """sha256 (hex) of the canonical form of the text."""
    return hashlib.sha256(canonical(text).encode("utf-8")).hexdigest()


def shingles(text: str, k: int = SHINGLE_WORDS) -> set[tuple[str, ...]]:
    """Every run of k consecutive words (case-folded, punctuation and markup ignored).
    A text shorter than k words is one shingle; a text without words has none."""
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    if not words:
        return set()
    return {tuple(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def jaccard(a: set, b: set) -> float:
    """|a & b| / |a | b|; 0.0 for two empty sets (nothing in common to speak of)."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def near_duplicates(docs: Mapping[str, str] | Iterable[tuple[str, str]], threshold: float = NEAR_DUP_JACCARD,
                    k: int = SHINGLE_WORDS) -> list[tuple[str, str, float]]:
    """Pairs (id_a, id_b, jaccard) of documents whose shingle sets overlap at least `threshold`,
    most similar first. Each pair is compared once; ids keep their input order within a pair."""
    items = list(docs.items() if isinstance(docs, Mapping) else docs)
    sets = [(doc_id, shingles(text, k)) for doc_id, text in items]
    pairs = []
    compared = skipped = 0
    for (id_a, a), (id_b, b) in combinations(sets, 2):
        if not a or not b or min(len(a), len(b)) / max(len(a), len(b)) < threshold:
            skipped += 1
            continue  # jaccard <= |small| / |large|: this pair cannot reach the threshold
        compared += 1
        score = jaccard(a, b)
        if score >= threshold:
            pairs.append((id_a, id_b, score))
    logger.debug("near_duplicates: docs=%d pairs compared=%d skipped by size bound=%d found=%d (k=%d, threshold=%s)",
                 len(sets), compared, skipped, len(pairs), k, threshold)
    return sorted(pairs, key=lambda p: -p[2])


def is_archived(source: str, archive_marker: str) -> bool:
    """The source path (relative to the input folder) is under the archive folder, also at the top: "Archive/x"."""
    return archive_marker in f"/{source}"


def exact_duplicates(doc_hashes: Mapping[str, str], archive_marker: str,
                     audience: Mapping[str, Hashable] | None = None) -> dict[str, str]:
    """{dropped source: kept source} for documents with the same content hash (one file saved as .docx and as a
    copy, the same template in two folders). Kept: a current copy over an archived one, then the shorter path,
    then the first in alphabetical order, so the choice does not depend on the order files are read in.

    `audience` ({source: who may read it, e.g. (country, access groups)}): copies with different audiences are all
    kept, since the same form under UA/ and under Usa/ is the only copy each country's employees can find."""
    audience = audience or {}
    by_key: dict[tuple[str, Hashable], list[str]] = defaultdict(list)
    for source, doc_hash in doc_hashes.items():
        by_key[(doc_hash, audience.get(source))].append(source)
    dropped: dict[str, str] = {}
    for sources in by_key.values():
        kept = min(sources, key=lambda s: (is_archived(s, archive_marker), len(s), s))
        dropped.update({s: kept for s in sources if s != kept})
    return dropped


def superseded(sources: Iterable[str], pairs: Iterable[tuple[str, str, float]], archive_marker: str,
               effective: Mapping[str, str | None],
               audience: Mapping[str, Hashable] | None = None) -> dict[str, str | None]:
    """{outdated source: the version that replaces it, or None when no current version was found}.

    - Every document under `archive_marker` is outdated. It is replaced by its most similar near-duplicate that is
      not archived (None if it has none: an archived document is outdated even without a successor).
    - Of two current near-duplicates with different effective dates (YYYY-MM-DD), the older one is replaced by the
      newer one; with several newer ones, by the most similar.
    - Current near-duplicates without dates, or with the same date, are both kept: the text cannot tell which one
      is in force, and dropping the wrong one would lose a rule.
    - A current document is only replaced by a newer one with the same `audience` ({source: e.g. (country, access
      groups)}): the 2026 US handbook does not make the 2025 Costa Rica one outdated, since Costa Rica employees
      cannot read it. (An archived one is outdated anyway; its successor is only a pointer, from any audience.)
    """
    audience = audience or {}
    archived = {s for s in sources if is_archived(s, archive_marker)}
    newer: dict[str, list[tuple[float, str]]] = defaultdict(list)   # source -> [(jaccard, a version replacing it)]
    for a, b, score in pairs:
        for old, new in ((a, b), (b, a)):
            if new in archived:
                continue
            if old in archived or (audience.get(old) == audience.get(new) and effective.get(old)
                                   and effective.get(new) and effective[old] < effective[new]):
                newer[old].append((score, new))
    result: dict[str, str | None] = {s: None for s in sorted(archived)}
    for old, candidates in newer.items():
        result[old] = max(candidates)[1]
    return result
