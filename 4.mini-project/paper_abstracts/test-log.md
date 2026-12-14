# Test Log

## Offline validation

Command:

```powershell
python -m unittest discover -s tests -v
```

| # | Test case | Result |
|---|---|---|
| 1 | Valid CSV with required fields and additional columns | Pass |
| 2 | Empty CSV upload | Pass |
| 3 | Missing mandatory columns | Pass |
| 4 | Empty abstract is retained but excluded from AI processing | Pass |
| 5 | Normal classification with an exact taxonomy label | Pass |
| 6 | Classification tag outside the taxonomy is rejected | Pass |
| 7 | Abstract with 30,000 characters is preserved for processing | Pass |
| 8 | Summary response in the 30–50 word range is accepted | Pass |
| 9 | Literature-survey paragraph with an uploaded paper ID is accepted | Pass |
| 10 | Unknown paper ID in survey citations is rejected | Pass |
| 11 | Header-only CSV with no records | Pass |
| 12 | Classification response with no supported tag is rejected | Pass |
| 13 | Short summary is rejected | Pass |
| 14 | Overlong abstract is flagged before any AI request | Pass |
| 15 | Topic distribution counts each assigned tag using Pandas | Pass |
| 16 | Topic trend chart groups counts by year and topic | Pass |
| 17 | API key read from environment without logging/display | Pass |
| 18 | Missing API key produces safe configuration error | Pass |
| 19 | Groq SDK client reused for same key/model | Pass |
| 20 | Local connection failure returns clear error | Pass |
| 21 | `.env` is listed in `.gitignore` | Pass |

These offline checks exercise data handling and output validation. They do not
pretend to verify live model quality.

## Live Groq integration checks

Three opt-in tests make actual classification, summary, and survey requests.
They were **Skipped** because no valid `GROQ_API_KEY` is configured. A separate
test sent an ephemeral, randomly generated invalid key to the actual Groq API;
authentication handling: **Pass**. Enable that test with
`RUN_GROQ_INVALID_KEY_TEST=1`. No mocked AI responses were used.

## UI and syntax checks

- Streamlit AppTest rendered all seven navigation pages: **Pass**.
- Streamlit health endpoint returned HTTP 200: **Pass**.
- Streamlit AppTest rendered all seven pages: **Pass**.
- Python bytecode compilation (`python -m compileall -q app.py modules tests`):
  **Pass**.
- Pylance workspace diagnostics: **No errors reported**.
- Installed dependencies (`pip check`): **Pass**.
- API key configured in this workspace: **No**. The key value was not printed
  or logged; live AI-generation tests therefore remain unverified.

## Prompt improvement and retest

The classification prompt was improved to require exact taxonomy labels and
one to three relevant tags, while explicitly avoiding invented justifications.
The offline retest `test_classification_without_a_supported_tag_is_rejected`
passed, confirming unsupported/empty output is flagged instead of being
silently treated as a successful classification.
