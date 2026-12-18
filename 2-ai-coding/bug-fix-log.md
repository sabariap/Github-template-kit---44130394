
# AI-Assisted Coding and Debugging

## Introduction

During the development of my Research Abstract Topic Classifier, I used AI coding assistance to understand errors, improve code, and troubleshoot application issues.

## Example 1: Groq API Endpoint Error

### Problem

During API integration, the application returned an HTTP 404 error.

The request URL contained a duplicated API path:

`/openai/v1/openai/v1/chat/completions`

### Cause

The API endpoint was configured incorrectly, resulting in a duplicated path.

### AI Assistance

I used AI assistance to identify the incorrect endpoint configuration and understand how the Groq API client should be initialized.

### Corrected Approach

When using the official Groq Python SDK, initialize the client using the API key:

```python
from groq import Groq
import os

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key)
```

### Learning

I learned that API endpoint configuration must be handled carefully to avoid request failures.

---

## Example 2: Missing Python Dependency

### Problem

During testing, an import error occurred:

`ModuleNotFoundError: No module named 'dotenv'`

### Cause

The required python-dotenv package was missing from the Python environment.

### Correction

The dependency list was updated to include:

`python-dotenv`

### Learning

I learned the importance of maintaining the correct requirements.txt file for application deployment.

---

## Testing Evidence

The portfolio evaluation reported:

- 26 tests passed.
- 0 tests failed.
- Application opened without errors.

- 
---

## Example 3: Groq API Token Rate Limit

### Problem

During AI processing, the application returned an HTTP 429 rate-limit error.

The error indicated that the token-per-minute limit had been exceeded.

### Cause

The API requests were consuming more tokens than the available rate limit allowed within the time window.

### AI Assistance

I used AI assistance to investigate the issue and explore possible ways to reduce token consumption.

### Troubleshooting Approaches

- Reduce the amount of text sent in API requests.
- Limit the number of simultaneous API requests.
- Introduce delays between requests.
- Implement retry handling.
- Avoid unnecessary repeated AI requests.

### Outcome

The rate-limit issue was investigated, and possible optimization approaches were identified. However, the issue was not fully resolved during development.

### Learning

I learned about API usage limits, token consumption, rate limiting, and the importance of optimizing AI requests.


## Conclusion

AI-assisted coding helped me understand error messages, investigate their causes, and improve my debugging skills. I also learned that AI-generated suggestions should always be reviewed and tested.
