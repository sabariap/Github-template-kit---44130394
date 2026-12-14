"""Literature survey generation with strict in-dataset citation validation."""

from __future__ import annotations

import json
import re
from pathlib import Path

from modules.classifier import AIValidationError
from modules.groq_client import generate_json

MAX_SURVEY_PAPERS = 12


def validate_survey(
    payload: dict, allowed_ids: set[str], relevant_ids: set[str]
) -> tuple[str, list[str]]:
    """Reject survey citations not present in the relevant uploaded papers."""
    paragraph = payload.get("paragraph")
    cited_ids = payload.get("cited_paper_ids")
    if not isinstance(paragraph, str) or not paragraph.strip():
        raise AIValidationError("Survey response is missing its paragraph.")
    if not isinstance(cited_ids, list) or not cited_ids:
        raise AIValidationError("Survey response must include cited_paper_ids.")

    cited = [str(paper_id).strip() for paper_id in cited_ids]
    unknown = set(cited) - allowed_ids
    if unknown:
        raise AIValidationError(
            f"Survey cited unknown paper ID(s): {', '.join(sorted(unknown))}."
        )
    irrelevant = set(cited) - relevant_ids
    if irrelevant:
        raise AIValidationError(
            f"Survey cited paper(s) not associated with this topic: {', '.join(sorted(irrelevant))}."
        )
    if len(cited) != len(set(cited)):
        raise AIValidationError("Survey response repeated a cited paper ID.")

    inline_citations = re.findall(r"\[([^\[\]]+)\]", paragraph)
    if not inline_citations:
        raise AIValidationError("Survey paragraph must cite papers as [paper_id].")
    inline_set = {citation.strip() for citation in inline_citations}
    if inline_set - allowed_ids:
        raise AIValidationError(
            f"Survey paragraph contains unknown citation(s): {', '.join(sorted(inline_set - allowed_ids))}."
        )
    if inline_set - relevant_ids:
        raise AIValidationError("Survey paragraph cites a paper unrelated to the selected topic.")
    if inline_set != set(cited):
        raise AIValidationError("Survey paragraph citations do not match cited_paper_ids.")
    return paragraph.strip(), cited


def generate_literature_survey(topic: str, papers) -> tuple[str, list[str]]:
    """Generate a survey paragraph only from the provided topic-relevant papers."""
    if papers.empty:
        raise AIValidationError("There are no classified papers for this topic.")
    if len(papers) > MAX_SURVEY_PAPERS:
        raise AIValidationError(
            f"This topic matches {len(papers)} papers; survey requests are limited to "
            f"{MAX_SURVEY_PAPERS} at a time. Upload or select a smaller set of papers."
        )
    prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "literature_survey_prompt.txt"
    system_prompt = prompt_path.read_text(encoding="utf-8")
    records = [
        {
            "paper_id": row.paper_id,
            "title": row.title,
            "abstract": row.abstract,
            "keywords": row.keywords,
        }
        for row in papers.itertuples(index=False)
    ]
    response = generate_json(
        system_prompt,
        json.dumps({"topic": topic, "papers": records}, ensure_ascii=False),
    )
    valid_ids = set(papers["paper_id"].tolist())
    return validate_survey(response, valid_ids, valid_ids)
