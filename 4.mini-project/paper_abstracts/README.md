# Research Abstract Topic Classifier

An AI-56 mini-project web application that helps students explore research
abstracts. Upload a CSV, classify papers against a custom topic taxonomy,
generate beginner-friendly summaries, visualize the dataset, and draft a
literature-survey paragraph grounded in uploaded papers.

## Problem statement

Reviewing a collection of papers manually makes it difficult to identify themes,
compare findings, and quickly locate relevant work. This application provides
an interactive starting point while keeping generated summaries and citations
bounded by the source data.

## Objectives

- Accept research-paper CSV files with required fields and additional columns.
- Classify eligible abstracts using only a user-provided topic taxonomy.
- Generate approximately 40-word summaries grounded in each abstract.
- Create topic-focused survey paragraphs with citations validated against the
  uploaded records.
- Explore, filter, visualize, and download the results.

## Technology stack

Python, Streamlit, Pandas, Plotly, Groq Python SDK, and python-dotenv.

## Dataset

The bundled `data/paper_abstracts.csv` contains 60 records and 150 columns.
Its required fields are `paper_id`, `title`, `year`, `venue`, `abstract`, and
`keywords`. The remaining columns are accepted in the source file but ignored
by the application. The original source file was provided with the project as
`research_abstracts_150_columns.csv`; an external source or license was not
specified.

For uploads, the app validates the six required columns and processes only
those fields. Empty abstracts remain visible but are skipped for AI processing.
Abstracts longer than 20,000 characters are rejected before an AI request so
the app does not silently truncate research content.

## Installation

From the project directory, create and activate a virtual environment if
desired, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Groq API configuration

1. Copy `.env.example` to `.env` (a blank `.env` is already included).
2. Replace the placeholder/blank value with your own Groq API key.
3. Keep `.env` private; it is excluded by `.gitignore`.

Alternatively, configure `GROQ_API_KEY` through Streamlit secrets. The key is
never displayed in the application. Optionally set `GROQ_MODEL` in `.env` or
Streamlit secrets to choose another supported model. The default is
`openai/gpt-oss-120b`. The official Groq Python SDK builds requests for
`https://api.groq.com/openai/v1`; the app relies on its default endpoint rather
than manually overriding the URL. Do not upload personal or confidential
research material.

## Run the application

```powershell
streamlit run app.py
```

The bundled dataset loads at startup. Use **Upload Dataset** to replace it with
another CSV.

## AI workflow

1. **Load data:** Pandas validates the six mandatory fields, normalizes missing
   values, and discards additional fields from application data.
2. **Classify:** eligible records are sent in small batches to Groq with only
   paper ID, title, abstract, and keywords. The AI must use exact labels from
   the chosen taxonomy. The application rejects unknown labels and IDs.
3. **Summarize:** Groq receives the same minimal fields and returns a summary
   for each paper. Summaries outside the 30–50 word validation range are not
   displayed.
4. **Survey:** papers associated with the selected topic are sent to Groq.
   Inline citations and the model's cited-ID list are checked against the
   relevant uploaded IDs before display or download.
5. **Explore:** Pandas performs filters and all counts/aggregations; Plotly
   renders interactive year, venue, topic, and topic-trend charts.

The model is configured centrally in `modules/groq_client.py` and optionally
overridden through `GROQ_MODEL`. The default is `openai/gpt-oss-120b`.
Structured JSON output is requested for every Groq operation. The Streamlit
process reuses a cached SDK client, but deliberately does not cache research
text or AI responses. Rate limits, connection errors,
server errors, and malformed JSON receive at most two retries; API and
validation errors are shown to the user. Per-batch progress is shown during
classification and summarization. Requests are bounded by batch size, abstract
length, taxonomy length, and a 12-paper literature-survey limit.

## Prompts

- `prompts/classification_prompt.txt`: exact taxonomy labels, one to three tags,
  and complete paper-ID coverage.
- `prompts/summarization_prompt.txt`: approximately 40 words and no claims
  absent from the source abstract.
- `prompts/literature_survey_prompt.txt`: theme synthesis with bracketed
  in-dataset citations only and no invented bibliographic details.

## Testing

Run the offline validation tests with:

```powershell
python -m unittest discover -s tests -v
```

The tests cover CSV validation, client configuration and reuse, connection
errors, long abstracts, taxonomy validation, summary length, and citation
validation. See [test-log.md](./test-log.md) for case-by-case results. Offline
tests never call Groq. Live tests first verify a basic chat completion, then run
classification, summarization, and survey generation. They require
`RUN_GROQ_INTEGRATION_TESTS=1`, a configured API key, and network access.
Invalid-key behavior can be checked with a one-time generated invalid
key using `RUN_GROQ_INVALID_KEY_TEST=1`; it makes a real authentication request
without using or storing a credential.

## Responsible AI

- AI output is a research aid, not a substitute for reading the source paper.
- Summaries and classifications are constrained and validated before display.
- Literature survey IDs must exist in the uploaded dataset and be associated
  with the selected topic.
- The application has no author or DOI source and instructs the model not to
  invent them.
- Do not upload personal, confidential, or otherwise restricted information.
- Review generated text before citing or relying on it academically.

## Deployment

Deploy the project to a Streamlit-compatible hosting service. Add the required
packages from `requirements.txt`, include `data/paper_abstracts.csv`, and set
`GROQ_API_KEY` in the host's secret manager (for Streamlit Community Cloud,
use the app's secrets configuration). Never publish `.env` or commit API keys.

## Known Limitations

- AI-based topic classification requires an active Groq API connection and sufficient token availability.
- AI-generated results may not be available when API usage limits are reached.
- The CSV upload and download features are available independently of AI classification.

- ## Application Screenshots

### Application Homepage
![Application Homepage](app-homepage.png)

### CSV Upload Section
![CSV Upload Section](csv-upload-section.png)

### Topic Classification Section
![Topic Classification](topic-classification-section.png)
