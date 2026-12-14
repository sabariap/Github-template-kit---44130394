"""Grounded, approximately 40-word abstract summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from modules.classifier import (
    AIValidationError,
    MAX_BATCH_SIZE,
    validate_abstract_lengths,
)
from modules.data_loader import papers_with_abstracts
from modules.groq_client import generate_json

ProgressCallback = Callable[[int, int], None]


def validate_summaries(payload: dict, expected_ids: set[str]) -> dict[str, str]:
    """Check that summaries exist for exactly the requested papers and are concise."""
    entries = payload.get("summaries")
    if not isinstance(entries, list):
        raise AIValidationError("Summary response must contain a 'summaries' list.")
    result: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise AIValidationError("A summary result was not an object.")
        paper_id = str(entry.get("paper_id", "")).strip()
        summary = entry.get("summary")
        if paper_id not in expected_ids:
            raise AIValidationError(f"Summary included unknown paper ID: {paper_id!r}.")
        if paper_id in result or not isinstance(summary, str) or not summary.strip():
            raise AIValidationError(f"Paper {paper_id} has a missing or duplicate summary.")
        word_count = len(summary.split())
        if not 30 <= word_count <= 50:
            raise AIValidationError(
                f"Summary for {paper_id} has {word_count} words; expected approximately 40 (30–50)."
            )
        result[paper_id] = summary.strip()
    missing_ids = expected_ids - result.keys()
    if missing_ids:
        raise AIValidationError(
            f"Summary response omitted paper ID(s): {', '.join(sorted(missing_ids))}."
        )
    return result


def summarize_papers(
    frame,
    batch_size: int = 4,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, str]:
    """Summarize eligible abstracts in batches using only core paper fields."""
    papers = papers_with_abstracts(frame)
    if papers.empty:
        raise AIValidationError("No papers with both a paper_id and abstract can be summarized.")
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise AIValidationError(f"Batch size must be between 1 and {MAX_BATCH_SIZE}.")
    validate_abstract_lengths(papers)
    prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "summarization_prompt.txt"
    system_prompt = prompt_path.read_text(encoding="utf-8")
    summaries: dict[str, str] = {}
    for start in range(0, len(papers), batch_size):
        batch = papers.iloc[start : start + batch_size]
        payload = [
            {
                "paper_id": row.paper_id,
                "title": row.title,
                "abstract": row.abstract,
                "keywords": row.keywords,
            }
            for row in batch.itertuples(index=False)
        ]
        response = generate_json(system_prompt, json.dumps({"papers": payload}, ensure_ascii=False))
        summaries.update(validate_summaries(response, set(batch["paper_id"].tolist())))
        if progress_callback is not None:
            progress_callback(start + len(batch), len(papers))
    return summaries
