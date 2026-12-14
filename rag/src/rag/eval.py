"""Local evaluation harness for search relevance."""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import store
from .agent_search import agent_search
from .search import search as semantic_search


class StaleDatasetError(ValueError):
    """The dataset names relevance targets that no longer exist in the index."""

    def __init__(self, missing: list[dict]) -> None:
        self.missing = missing
        lines = [f"  {item['case']}: {item['target']}" for item in missing]
        super().__init__(
            f"{len(missing)} relevance target(s) are not in the index, so their cases "
            "would score as misses. Update the dataset, or pass allow_missing_targets "
            "(--allow-missing-targets) to run anyway:\n" + "\n".join(lines)
        )


def evaluate_file(
    path: str | Path,
    mode: str = "search",
    top_k: int | None = None,
    repeat: int = 1,
    allow_missing_targets: bool = False,
) -> dict:
    """Evaluate a JSON dataset of search queries.

    Raises StaleDatasetError when a case targets a book, heading or chunk that
    is not in the index (for example after a book was replaced by a new
    edition), unless allow_missing_targets is set.
    """
    cases = _load_cases(path)
    missing = find_missing_targets(cases)
    if missing and not allow_missing_targets:
        raise StaleDatasetError(missing)

    evaluated_cases = []
    hit_count = 0
    reciprocal_rank_sum = 0.0
    coverage_sum = 0.0
    precision_sum = 0.0
    latency_sum_ms = 0.0

    for index, case in enumerate(cases, start=1):
        result = _evaluate_case(case, index=index, mode=mode, top_k=top_k, repeat=repeat)
        evaluated_cases.append(result)
        hit_count += int(result["hit"])
        reciprocal_rank_sum += result["reciprocal_rank"]
        coverage_sum += result["coverage"]
        precision_sum += result["precision_at_k"]
        latency_sum_ms += result["latency_ms"]

    total = len(evaluated_cases)
    return {
        "mode": mode,
        "missing_targets": missing,
        "cases": evaluated_cases,
        "summary": {
            "total_cases": total,
            "hit_rate": (hit_count / total) if total else 0.0,
            "mrr": (reciprocal_rank_sum / total) if total else 0.0,
            "avg_coverage": (coverage_sum / total) if total else 0.0,
            "avg_precision_at_k": (precision_sum / total) if total else 0.0,
            "avg_latency_ms": (latency_sum_ms / total) if total else 0.0,
        },
    }


def compare_file(
    path: str | Path,
    baseline_mode: str,
    candidate_mode: str,
    top_k: int | None = None,
    repeat: int = 1,
    allow_missing_targets: bool = False,
) -> dict:
    """Run two evaluations on the same dataset and compute deltas."""
    baseline = evaluate_file(
        path, mode=baseline_mode, top_k=top_k, repeat=repeat,
        allow_missing_targets=allow_missing_targets,
    )
    candidate = evaluate_file(
        path, mode=candidate_mode, top_k=top_k, repeat=repeat,
        allow_missing_targets=allow_missing_targets,
    )

    baseline_cases = {case["index"]: case for case in baseline["cases"]}
    candidate_cases = {case["index"]: case for case in candidate["cases"]}

    comparisons = []
    for index in sorted(baseline_cases):
        left = baseline_cases[index]
        right = candidate_cases[index]
        comparisons.append({
            "index": index,
            "name": left["name"],
            "query": left["query"],
            "baseline": {
                "mode": baseline_mode,
                "hit": left["hit"],
                "rank": left["first_relevant_rank"],
                "coverage": left["coverage"],
                "precision_at_k": left["precision_at_k"],
                "latency_ms": left["latency_ms"],
            },
            "candidate": {
                "mode": candidate_mode,
                "hit": right["hit"],
                "rank": right["first_relevant_rank"],
                "coverage": right["coverage"],
                "precision_at_k": right["precision_at_k"],
                "latency_ms": right["latency_ms"],
            },
            "delta": {
                "coverage": right["coverage"] - left["coverage"],
                "precision_at_k": right["precision_at_k"] - left["precision_at_k"],
                "latency_ms": right["latency_ms"] - left["latency_ms"],
            },
        })

    return {
        "type": "compare",
        "baseline_mode": baseline_mode,
        "candidate_mode": candidate_mode,
        "baseline": baseline,
        "candidate": candidate,
        "case_deltas": comparisons,
        "summary_delta": _summary_delta(baseline["summary"], candidate["summary"]),
    }


def find_missing_targets(cases: list[dict]) -> list[dict]:
    """Return the relevance targets of cases that match nothing in the index."""
    present: set[str] = set()
    for doc_id, _, meta in store.iter_chunks():
        present.add(f"id:{doc_id}")
        present.update(_chunk_target_keys(meta))

    missing: list[dict] = []
    for case in cases:
        for key in sorted(_build_target_keys(case.get("relevant", {}))):
            if key not in present:
                missing.append({"case": case.get("name", case.get("query", "")), "target": key})
    return missing


def _chunk_target_keys(meta: dict) -> set[str]:
    """Every target key a chunk with this metadata can satisfy (ids excluded)."""
    keys: set[str] = set()
    source_stem = meta.get("source_stem") or ""
    book_title = meta.get("book_title") or ""
    section = (meta.get("section") or "").casefold()
    if source_stem:
        keys.add(f"book:{source_stem}")
    if book_title:
        keys.add(f"title:{book_title.casefold()}")
    for heading in _path_headings(meta):
        keys.add(_book_heading_key(book_title, heading))
    if section:
        keys.add(f"section:{section}")
        if source_stem:
            keys.add(f"book_section:{source_stem}::{section}")
    return keys


def _load_cases(path: str | Path) -> list[dict]:
    dataset_path = Path(path)
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = payload["cases"] if isinstance(payload, dict) else payload

    if not isinstance(cases, list):
        raise ValueError("Evaluation file must contain a list of cases or {'cases': [...]} ")
    return cases


def _evaluate_case(
    case: dict,
    index: int,
    mode: str,
    top_k: int | None,
    repeat: int,
) -> dict:
    query = case["query"]
    case_top_k = int(top_k or case.get("top_k", 5))
    book = case.get("book")

    if repeat < 1:
        raise ValueError("repeat must be >= 1")

    latency_samples: list[float] = []
    results: list[dict] = []
    for _ in range(repeat):
        started = time.perf_counter()
        if mode == "search":
            results = semantic_search(query, top_k=case_top_k, book=book, include_ids=True)
        elif mode == "agent-search":
            results = agent_search(query, book=book)[:case_top_k]
        else:
            raise ValueError(f"Unsupported eval mode: {mode}")
        latency_samples.append((time.perf_counter() - started) * 1000)
    latency_ms = sum(latency_samples) / len(latency_samples)

    target_keys = _build_target_keys(case.get("relevant", {}))
    matched_target_keys: set[str] = set()
    first_relevant_rank: int | None = None
    relevant_results = 0

    ranked = []
    for rank, result in enumerate(results, start=1):
        matched_keys = _match_result(result, target_keys)
        is_relevant = bool(matched_keys)
        if is_relevant:
            relevant_results += 1
            matched_target_keys.update(matched_keys)
            if first_relevant_rank is None:
                first_relevant_rank = rank

        ranked.append({
            "rank": rank,
            "id": result.get("id"),
            "source_stem": result["source_stem"],
            "book_title": result.get("book_title", ""),
            "section": result.get("section", ""),
            "score": float(result.get("score", 0.0)),
            "relevant": is_relevant,
            "matched_targets": sorted(matched_keys),
        })

    coverage = 0.0
    if target_keys:
        coverage = len(matched_target_keys) / len(target_keys)

    reciprocal_rank = 0.0
    if first_relevant_rank is not None:
        reciprocal_rank = 1.0 / first_relevant_rank

    return {
        "index": index,
        "name": case.get("name") or f"case-{index}",
        "query": query,
        "book": book,
        "top_k": case_top_k,
        "targets": sorted(target_keys),
        "hit": first_relevant_rank is not None,
        "first_relevant_rank": first_relevant_rank,
        "reciprocal_rank": reciprocal_rank,
        "coverage": coverage,
        "precision_at_k": (relevant_results / case_top_k) if case_top_k else 0.0,
        "latency_ms": latency_ms,
        "repeat": repeat,
        "results": ranked,
    }


def _build_target_keys(relevant: dict) -> set[str]:
    keys: set[str] = set()

    for doc_id in relevant.get("ids", []):
        keys.add(f"id:{doc_id}")
    for source_stem in relevant.get("source_stems", []):
        keys.add(f"book:{source_stem}")
    # Titles come from EPUB metadata and survive re-ingestion under a new
    # filename, unlike source_stem which is derived from the file name.
    for book_title in relevant.get("book_titles", []):
        keys.add(f"title:{book_title.casefold()}")
    for item in relevant.get("book_headings", []):
        keys.add(_book_heading_key(item["book_title"], item["heading"]))
    for section in relevant.get("sections", []):
        keys.add(f"section:{section.casefold()}")
    for item in relevant.get("book_sections", []):
        if not isinstance(item, dict):
            continue
        source_stem = item.get("source_stem")
        section = item.get("section")
        if source_stem and section:
            keys.add(f"book_section:{source_stem}::{section.casefold()}")

    return keys


def _match_result(result: dict, target_keys: set[str]) -> set[str]:
    matches: set[str] = set()

    doc_id = result.get("id")
    if doc_id and f"id:{doc_id}" in target_keys:
        matches.add(f"id:{doc_id}")

    source_stem = result.get("source_stem")
    if source_stem and f"book:{source_stem}" in target_keys:
        matches.add(f"book:{source_stem}")

    book_title = (result.get("book_title") or "").casefold()
    if book_title and f"title:{book_title}" in target_keys:
        matches.add(f"title:{book_title}")

    # A heading target matches any level of the chunk's heading path, so a
    # chunk under "Lazy Load > How It Works" counts for heading "Lazy Load".
    for heading in _path_headings(result):
        key = _book_heading_key(result.get("book_title") or "", heading)
        if key in target_keys:
            matches.add(key)

    section = (result.get("section") or "").casefold()
    if section and f"section:{section}" in target_keys:
        matches.add(f"section:{section}")

    if source_stem and section:
        key = f"book_section:{source_stem}::{section}"
        if key in target_keys:
            matches.add(key)

    return matches


def _book_heading_key(book_title: str, heading: str) -> str:
    return f"heading:{book_title.casefold()}::{' '.join(heading.split()).casefold()}"


def _path_headings(result: dict) -> list[str]:
    path = result.get("chapter_path") or result.get("section") or ""
    return [part for part in path.split(" > ") if part.strip()]


def format_text_report(report: dict, show_results: bool = False) -> str:
    """Render an evaluation report as plain text."""
    if report.get("type") == "compare":
        return format_compare_report(report)

    summary = report["summary"]
    lines = [
        f"Mode: {report['mode']}",
        f"Cases: {summary['total_cases']}",
        f"Hit rate: {summary['hit_rate']:.3f}",
        f"MRR: {summary['mrr']:.3f}",
        f"Avg coverage: {summary['avg_coverage']:.3f}",
        f"Avg precision@k: {summary['avg_precision_at_k']:.3f}",
        f"Avg latency: {summary['avg_latency_ms']:.1f} ms",
    ]
    missing = report.get("missing_targets") or []
    if missing:
        lines.append(f"Missing targets: {len(missing)} (scored as misses)")
        lines.extend(f"  {item['case']}: {item['target']}" for item in missing)

    for case in report["cases"]:
        lines.append("")
        lines.append(
            f"[{case['index']}] {case['name']} | hit={case['hit']} | "
            f"rank={case['first_relevant_rank']} | coverage={case['coverage']:.3f} | "
            f"latency={case['latency_ms']:.1f} ms"
        )
        lines.append(f"  query: {case['query']}")
        if case["book"]:
            lines.append(f"  book: {case['book']}")
        if case["targets"]:
            lines.append(f"  targets: {', '.join(case['targets'])}")
        if show_results:
            for result in case["results"]:
                lines.append(
                    f"  - #{result['rank']} {result['source_stem']} | "
                    f"{result['section']} | score={result['score']:.4f} | "
                    f"relevant={result['relevant']}"
                )

    return "\n".join(lines)


def format_compare_report(report: dict) -> str:
    """Render a compare evaluation report as plain text."""
    baseline = report["baseline"]
    candidate = report["candidate"]
    delta = report["summary_delta"]

    lines = [
        f"Compare: {report['baseline_mode']} -> {report['candidate_mode']}",
        "",
        _format_summary_line("Hit rate", baseline["summary"]["hit_rate"], candidate["summary"]["hit_rate"], delta["hit_rate"]),
        _format_summary_line("MRR", baseline["summary"]["mrr"], candidate["summary"]["mrr"], delta["mrr"]),
        _format_summary_line(
            "Avg coverage",
            baseline["summary"]["avg_coverage"],
            candidate["summary"]["avg_coverage"],
            delta["avg_coverage"],
        ),
        _format_summary_line(
            "Avg precision@k",
            baseline["summary"]["avg_precision_at_k"],
            candidate["summary"]["avg_precision_at_k"],
            delta["avg_precision_at_k"],
        ),
        _format_summary_line(
            "Avg latency ms",
            baseline["summary"]["avg_latency_ms"],
            candidate["summary"]["avg_latency_ms"],
            delta["avg_latency_ms"],
            digits=1,
        ),
    ]

    for case in report["case_deltas"]:
        lines.append("")
        lines.append(
            f"[{case['index']}] {case['name']} | "
            f"coverage {case['baseline']['coverage']:.3f}->{case['candidate']['coverage']:.3f} "
            f"({case['delta']['coverage']:+.3f}) | "
            f"precision {case['baseline']['precision_at_k']:.3f}->{case['candidate']['precision_at_k']:.3f} "
            f"({case['delta']['precision_at_k']:+.3f}) | "
            f"latency {case['baseline']['latency_ms']:.1f}->{case['candidate']['latency_ms']:.1f} ms "
            f"({case['delta']['latency_ms']:+.1f})"
        )
        lines.append(f"  query: {case['query']}")

    return "\n".join(lines)


def _summary_delta(baseline: dict, candidate: dict) -> dict:
    return {
        "hit_rate": candidate["hit_rate"] - baseline["hit_rate"],
        "mrr": candidate["mrr"] - baseline["mrr"],
        "avg_coverage": candidate["avg_coverage"] - baseline["avg_coverage"],
        "avg_precision_at_k": candidate["avg_precision_at_k"] - baseline["avg_precision_at_k"],
        "avg_latency_ms": candidate["avg_latency_ms"] - baseline["avg_latency_ms"],
    }


def _format_summary_line(label: str, baseline: float, candidate: float, delta: float, digits: int = 3) -> str:
    fmt = f"{{:.{digits}f}}"
    return f"{label}: {fmt.format(baseline)} -> {fmt.format(candidate)} ({delta:+.{digits}f})"
