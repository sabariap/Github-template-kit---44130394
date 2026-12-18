
# Prompt Engineering Examples

## Introduction

This document demonstrates five prompt engineering exercises. Each exercise compares a basic prompt with an improved prompt and explains how the changes can improve AI responses.

---

## Prompt 1: Research Topic Classification

### Before
Classify this research abstract into a topic.

### After
You are an academic research classification assistant.

Read the research abstract and classify it using only the topic categories provided.

Instructions:
1. Identify the main research area.
2. Select between one and three relevant topic tags.
3. Do not create new categories.
4. Avoid unrelated tags.
5. Return the result in valid JSON format.

Research Abstract: [Insert abstract]

Available Categories: [Insert categories]

Expected Output:
{
  "paper_id": "P001",
  "tags": ["Machine Learning", "Computer Vision"]
}

**Self-review score:** Before: 2/5 | After: 5/5

**Improvement:** Added context, category restrictions, and a defined output format.

---

## Prompt 2: Research Abstract Summarization

### Before
Summarize this abstract.

### After
You are a research paper summarization assistant.

Read the supplied research abstract and produce a simple, understandable summary.

Requirements:
1. Keep the summary around 40 words.
2. Explain the research problem.
3. Mention the main approach.
4. Include the outcome if stated.
5. Do not introduce facts absent from the abstract.
6. Use plain language suitable for a student.

Abstract: [Insert abstract]

Return only the summary.

**Self-review score:** Before: 2/5 | After: 5/5

**Improvement:** Specified length, audience, content requirements, and factual constraints.

---

## Prompt 3: Literature Survey Generation

### Before
Write a literature survey about machine learning.

### After
You are an academic literature survey assistant.

Prepare a concise literature survey paragraph using only the research papers supplied below.

Requirements:
1. Identify common research themes.
2. Compare the approaches used by the supplied papers.
3. Mention important similarities and differences.
4. Cite papers using their supplied paper_id values only.
5. Never invent authors, titles, publication years, or citations.
6. Do not include papers that are not supplied.

Selected Topic: [Insert topic]

Available Research Papers: [Insert paper details]

Return a coherent academic paragraph followed by the paper IDs used.

**Self-review score:** Before: 1/5 | After: 5/5

**Improvement:** Added source restrictions and citation rules to reduce fabricated references.

---

## Prompt 4: Research Data Validation

### Before
Check whether the CSV data is correct.

### After
You are a research dataset validation assistant.

Review the supplied CSV data and identify potential data-quality issues.

Check:
1. Missing paper IDs.
2. Duplicate paper IDs.
3. Missing titles or abstracts.
4. Invalid year values.
5. Missing venue or keyword information.
6. Inconsistent data formats.

Do not invent missing information.

Return a structured report containing:
- Total records checked.
- Issues identified.
- Affected paper IDs.
- Suggested corrections.

CSV Data: [Insert sample data]

**Self-review score:** Before: 2/5 | After: 5/5

**Improvement:** Converted a vague instruction into a defined validation checklist.

---

## Prompt 5: Structured AI Output

### Before
Give me the classification and summary.

### After
You are an AI assistant that processes academic research abstracts.

For the supplied research paper, generate:
- Paper ID
- One to three topic tags
- A plain-language summary of approximately 40 words.

Follow these rules:
1. Use only the provided paper information.
2. Do not invent missing details.
3. Use valid JSON.
4. Do not include Markdown code fences.
5. Use the exact output keys shown below.

Expected JSON structure:

{
  "paper_id": "P001",
  "tags": ["Artificial Intelligence"],
  "summary": "A short explanation of the research paper."
}

Research Paper: [Insert paper information]

**Self-review score:** Before: 2/5 | After: 5/5

**Improvement:** Defined an exact output schema for consistent programmatic processing.

---

## Scoring Method

The scores are initial self-assessments of prompt quality, not measured AI accuracy results.

The following criteria were considered:
- Clarity of instructions.
- Relevant context.
- Specific constraints.
- Output format.
- Prevention of unsupported information.

## Conclusion

These exercises helped me understand that effective prompt engineering requires clear instructions, relevant context, specific constraints, and structured output formats.
