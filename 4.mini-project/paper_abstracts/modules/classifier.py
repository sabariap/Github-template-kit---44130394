"""Taxonomy-constrained abstract classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from modules.data_loader import papers_with_abstracts
from modules.groq_client import generate_json

DEFAULT_TOPICS = [
    "Artificial Intelligence",
    "Machine Learning",
    "Deep Learning",
    "Internet of Things",
    "Cybersecurity",
    "Computer Networks",
    "Healthcare Technology",
    "Renewable Energy",
    "Natural Language Processing",
    "Computer Vision",
]
MAX_ABSTRACT_CHARACTERS = 20_000
MAX_TAXONOMY_TOPICS = 50
MAX_BATCH_SIZE = 10
ProgressCallback = Callable[[int, int], None]


class AIValidationError(ValueError):
    """Raised when generated AI content violates the requested constraints."""


def validate_abstract_lengths(papers) -> None:
    """Reject unusually long abstracts before sending a request to Groq."""
    oversized = papers.loc[
        papers["abstract"].str.len().gt(MAX_ABSTRACT_CHARACTERS), "paper_id"
    ].tolist()
    if oversized:
        paper_ids = ", ".join(str(paper_id) for paper_id in oversized)
        raise AIValidationError(
            f"Abstract(s) for {paper_ids} exceed the {MAX_ABSTRACT_CHARACTERS:,}-character "
            "AI input limit. Shorten those abstracts and upload the CSV again."
        )


def validate_classification_response(
    payload: dict[str, Any], expected_ids: set[str], taxonomy: list[str]
) -> dict[str, list[str]]:
    """Validate IDs and exact taxonomy labels before exposing classifications."""
    entries = payload.get("papers")
    if not isinstance(entries, list):
        raise AIValidationError("Classification response must contain a 'papers' list.")

    allowed = {topic.casefold(): topic for topic in taxonomy}
    results: dict[str, list[str]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise AIValidationError("A classification result was not an object.")
        paper_id = str(entry.get("paper_id", "")).strip()
        if paper_id not in expected_ids:
            raise AIValidationError(f"Classification included unknown paper ID: {paper_id!r}.")
        if paper_id in results:
            raise AIValidationError(f"Classification repeated paper ID {paper_id!r}.")
        raw_tags = entry.get("topic_tags")
        if not isinstance(raw_tags, list):
            raise AIValidationError(f"Paper {paper_id} is missing its topic_tags list.")
        if not 1 <= len(raw_tags) <= 3:
            raise AIValidationError(
                f"Paper {paper_id} must have between one and three topic tags."
            )
        tags: list[str] = []
        for raw_tag in raw_tags:
            if not isinstance(raw_tag, str) or raw_tag.casefold() not in allowed:
                raise AIValidationError(
                    f"Paper {paper_id} received a topic outside the selected taxonomy."
                )
            normalized = allowed[raw_tag.casefold()]
            if normalized in tags:
                raise AIValidationError(f"Paper {paper_id} has a duplicate topic tag.")
            tags.append(normalized)
        results[paper_id] = tags

    missing_ids = expected_ids - results.keys()
    if missing_ids:
        missing = ", ".join(sorted(missing_ids))
        raise AIValidationError(f"Classification omitted paper ID(s): {missing}.")
    return results


def classify_papers(
    frame,
    taxonomy: list[str],
    batch_size: int = 5,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, list[str]]:
    """Classify eligible papers in batches without sending non-core CSV fields."""
    clean_taxonomy = [topic.strip() for topic in taxonomy if topic.strip()]
    if not clean_taxonomy:
        raise AIValidationError("Enter at least one topic in the taxonomy.")
    if len(clean_taxonomy) > MAX_TAXONOMY_TOPICS:
        raise AIValidationError(
            f"Use no more than {MAX_TAXONOMY_TOPICS} taxonomy topics per request."
        )
    if len({topic.casefold() for topic in clean_taxonomy}) != len(clean_taxonomy):
        raise AIValidationError("Taxonomy topics must be unique.")
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise AIValidationError(f"Batch size must be between 1 and {MAX_BATCH_SIZE}.")

    papers = papers_with_abstracts(frame)
    if papers.empty:
        raise AIValidationError("No papers with both a paper_id and abstract can be classified.")
    validate_abstract_lengths(papers)

    prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "classification_prompt.txt"
    system_prompt = prompt_path.read_text(encoding="utf-8")
    classifications: dict[str, list[str]] = {}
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
        response = generate_json(
            system_prompt,
            json.dumps(
                {"taxonomy": clean_taxonomy, "papers": payload},
                ensure_ascii=False,
            ),
        )
        classifications.update(
            validate_classification_response(
                response, set(batch["paper_id"].tolist()), clean_taxonomy
            )
        )
        if progress_callback is not None:
            progress_callback(start + len(batch), len(papers))
    return classifications
