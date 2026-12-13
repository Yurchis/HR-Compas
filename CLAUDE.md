# HR Compass — project context for Claude

## What it is
**HR Compass** is an HR bot, an assistant for employees that knows the answers to questions
about the company. The source documents and many employee questions are in Ukrainian.

## Repository conventions
### What the repository contains
- the service code and a diagram;
- a `prompts/` folder with versions and a changelog;
- `data/` with texts and a golden set;
- `evals/` with the test sets and the model outputs;
- `REPORT.md` with the comparison report;
- `README.md`: how to run it and what to install.

### Technical constraints
- Python 3.11+, a cloud provider through OpenRouter **+ local models** (embeddings, rerank).
- Keys live in `.env`; only `.env.example` goes into the repository.
- Run with one command (`make run` or `python main.py`).
- Running cost stays small: free tiers or a few dollars of API; the local models must
  run on an ordinary laptop.
