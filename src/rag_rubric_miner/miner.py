"""Stage 3: failure mining - embed critiques, cluster them, synthesise failure modes."""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Sequence
from itertools import zip_longest
from typing import Final, cast

from sklearn.cluster import AgglomerativeClustering

from rag_rubric_miner.llm_client import LlmClient
from rag_rubric_miner.schemas import FailureCluster, FailureItem, FailureSource, TraceAuditResult

logger = logging.getLogger(__name__)

DEFAULT_DISTANCE_THRESHOLD: Final[float] = 0.35
JUDGE_FAILING_SCORE: Final[int] = 2
MAX_REPRESENTATIVE_CRITIQUES: Final[int] = 3
MAX_SAMPLE_TRACE_IDS: Final[int] = 5
UNSPECIFIED_DET_TAG: Final[str] = "DETERMINISTIC_UNSPECIFIED"


_TagCopy = tuple[str, str, str]

# One (title, summary, recommended_fix) triple per known failure tag.
_TAG_PROFILES: Final[dict[str, _TagCopy]] = {
    "EMPTY_OR_SHORT": ("Empty or short answers", "Blank or too brief.", "Reject empty output."),
    "LENGTH_EXCEEDED": ("Overlong answers", "Overruns the length cap.", "Cap max tokens."),
    "INVALID_CITATION": ("Broken citations", "Cites unretrieved docs.", "Validate cited doc ids."),
    "TEMPLATE_LEAK": ("Prompt leakage", "Prompt text leaks out.", "Strip template markers."),
    "NON_ENGLISH_DRIFT": ("Non-English drift", "Drifts out of English.", "Force English only."),
    "faithfulness": ("Unsupported claims", "Claims lack support.", "Cite a chunk or abstain."),
    "completeness": ("Partial answers", "Only part is answered.", "Check each sub-question."),
    "abstention": ("Wrong abstention", "Guesses or over-refuses.", "Branch on answerability."),
}

_TAG_KEYWORDS: Final[dict[str, tuple[str, ...]]] = {
    "INVALID_CITATION": ("citation", "cite", "doc_id", "doc id"),
    "TEMPLATE_LEAK": ("template", "prompt", "system message"),
    "NON_ENGLISH_DRIFT": ("non-english", "english", "language", "translat"),
    "EMPTY_OR_SHORT": ("empty", "blank", "too short"),
    "LENGTH_EXCEEDED": ("too long", "length", "verbose"),
    "faithfulness": ("unsupported", "grounded", "faithful", "hallucinat"),
    "completeness": ("completeness", "partial", "missing"),
    "abstention": ("abstain", "refus"),
}


def extract_failures(results: Sequence[TraceAuditResult]) -> list[FailureItem]:
    """Return deterministic HARD_FAIL items plus every rubric criterion scored <= 2."""
    items: list[FailureItem] = []
    for result in results:
        items.extend(_deterministic_items(result))
        items.extend(_judge_items(result))
    return items


def embed_critiques(
    items: Sequence[FailureItem], *, client: LlmClient, rubric_version: str
) -> list[list[float]]:
    """Embed every critique through the cached client; questions never reach the model."""
    return [
        client.embed(text=item.critique_text, rubric_version=rubric_version).value for item in items
    ]


def cluster_vectors(
    vectors: Sequence[Sequence[float]],
    *,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
) -> list[list[int]]:
    """Group vector indices into deterministic cosine clusters; degeneracies stay offline."""
    if distance_threshold <= 0.0:
        raise ValueError(f"distance_threshold must be positive, got {distance_threshold}.")
    if len({len(vector) for vector in vectors}) > 1:
        raise ValueError("Every embedding vector must share the same dimension.")
    if not vectors:
        return []
    if len({tuple(vector) for vector in vectors}) == 1:
        return [list(range(len(vectors)))]
    norms = [math.hypot(*vector) for vector in vectors]
    groups = [[index] for index, norm in enumerate(norms) if norm == 0.0]
    nonzero = [index for index, norm in enumerate(norms) if norm > 0.0]
    if nonzero:
        labels = _agglomerative_labels([vectors[index] for index in nonzero], distance_threshold)
        merged: dict[int, list[int]] = {}
        for index, label in zip(nonzero, labels, strict=True):
            merged.setdefault(label, []).append(index)
        groups.extend(merged.values())
    return sorted(groups, key=lambda group: group[0])


def mine_failure_clusters(
    results: Sequence[TraceAuditResult],
    *,
    client: LlmClient,
    rubric_version: str,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
) -> list[FailureCluster]:
    """Extract, embed, cluster and summarise failures; clean traces cost no external call."""
    items = extract_failures(results)
    if not items:
        logger.info("No failures to mine in %d traces", len(results))
        return []
    vectors = embed_critiques(items, client=client, rubric_version=rubric_version)
    groups = cluster_vectors(vectors, distance_threshold=distance_threshold)
    ordered = sorted(groups, key=lambda group: (-len(group), group[0]))
    clusters = [
        _build_cluster(cluster_id=index, members=members, items=items, vectors=vectors)
        for index, members in enumerate(ordered)
    ]
    logger.info("Mined %d failure clusters from %d failure items", len(clusters), len(items))
    return clusters


def _item(trace_id: str, source: FailureSource, tag: str, detail: str) -> FailureItem:
    critique = f"[{tag}] {detail.strip() or 'no detail recorded'}"
    return FailureItem(trace_id=trace_id, source=source, failure_tag=tag, critique_text=critique)


def _deterministic_items(result: TraceAuditResult) -> list[FailureItem]:
    det = result.det_result
    if result.status != "HARD_FAIL" or not (det.error_codes or det.reasons):
        return []
    items: list[FailureItem] = []
    for code, reason in zip_longest(det.error_codes, det.reasons, fillvalue=None):
        tag = UNSPECIFIED_DET_TAG if code is None else str(code)
        detail = reason or f"deterministic check {tag} failed without a reason."
        items.append(_item(result.trace_id, FailureSource.DETERMINISTIC, tag, detail))
    return items


def _judge_items(result: TraceAuditResult) -> list[FailureItem]:
    verdict = result.judge_verdict
    judgements = () if verdict is None else verdict.judgements
    return [
        _item(result.trace_id, FailureSource.JUDGE, str(judgement.criterion), judgement.reasoning)
        for judgement in judgements
        if judgement.score <= JUDGE_FAILING_SCORE
    ]


def _agglomerative_labels(
    vectors: Sequence[Sequence[float]], distance_threshold: float
) -> list[int]:
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    labels = cast(Sequence[int], model.fit_predict([list(vector) for vector in vectors]))
    return [int(label) for label in labels]


def _build_cluster(
    *,
    cluster_id: int,
    members: Sequence[int],
    items: Sequence[FailureItem],
    vectors: Sequence[Sequence[float]],
) -> FailureCluster:
    chosen = [items[index] for index in members]
    vecs = [vectors[index] for index in members]
    counts = Counter(item.failure_tag for item in chosen)
    dominant_tag = min(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0]
    title, summary, fix = _profile_for(dominant_tag, [item.critique_text for item in chosen])
    centroid = [sum(column) / len(vecs) for column in zip(*vecs, strict=True)]
    ranked = sorted(
        zip(chosen, vecs, strict=True),
        key=lambda pair: -_cosine_similarity(pair[1], centroid),
    )
    ranked_critiques = [item.critique_text for item, _ in ranked]
    trace_ids = list(dict.fromkeys(item.trace_id for item, _ in ranked))
    return FailureCluster(
        cluster_id=cluster_id,
        title=title,
        summary=f"{len(chosen)} failure(s) dominated by '{dominant_tag}'. {summary}",
        recommended_fix=fix,
        size=len(chosen),
        sample_trace_ids=trace_ids[:MAX_SAMPLE_TRACE_IDS],
        representative_critiques=ranked_critiques[:MAX_REPRESENTATIVE_CRITIQUES],
    )


def _profile_for(tag: str, critiques: Sequence[str]) -> _TagCopy:
    profile = _TAG_PROFILES.get(tag)
    if profile is not None:
        return profile
    haystack = " ".join(critiques).lower()
    for candidate, keywords in _TAG_KEYWORDS.items():
        if any(keyword in haystack for keyword in keywords):
            return _TAG_PROFILES[candidate]
    return (
        f"Recurring {tag} failures",
        "Unclassified pattern.",
        "Read the representative critiques.",
    )


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    norm = math.hypot(*left) * math.hypot(*right)
    if norm == 0.0:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return dot / norm
