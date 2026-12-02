# LLM Evaluation

A Python project for evaluating Ollama language models hosted on a remote machine using `lm-eval`, aggregating the results, and generating visualizations and an evaluation report.

## What Was Done

- Implemented an interactive CLI (`src/cli/terminal.py`, `src/main.py`) to fetch models installed on a remote Ollama instance via an ngrok tunnel (`src/evaluation/config.py`, `src/evaluation/models.py`), select a benchmark (`gsm8k`, `drop`, `triviaqa`), configure `num_fewshot` and `limit`, and run evaluations via `lm-eval` (`local-chat-completions`).
- Built benchmark-specific parsers (`src/evaluation/evaluation.py`) to store `raw.json`, `evaluation.json`, and `samples.json` per run under `evaluations/`.
- Added unit tests (`tests/test_evaluation.py`, `tests/test_ollama_models.py`) covering model parsing, API listing, and evaluation/sample parsing.
- Evaluated four models (`apriel:latest`, `glm-4.7-flash:latest`, `llama3:latest`, `qwen3.5:9b`) across `gsm8k`, `drop`, and `triviaqa` (5-shot, 30 samples each).
- Created an analysis notebook (`notebooks/01_evaluation.ipynb`) that aggregates all runs into `output/evaluations.csv` and generates summary charts in `output/charts/`.
- Compiled a Serbian evaluation report in `reports/report_srb.md`.

## Setup and Running

The evaluation runner connects to a remote computer running Ollama and its installed models over an ngrok tunnel with HTTP Basic Authentication.

1. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

2. Create a `.env` file in the project root with the ngrok connection details for the remote Ollama instance:

```env
NGROK_BASE_URL=https://your-ngrok-url.ngrok-free.dev
NGROK_USERNAME=your_username
NGROK_PASSWORD=your_password
```

3. Run the interactive CLI from the project root:

```bash
python -m src.main
```

4. Run the test suite:

```bash
pytest
```

## Project Structure

```text
llm-evaluation/
├── evaluations/
│   ├── apriel_latest/
│   ├── glm-4.7-flash_latest/
│   ├── llama3_latest/
│   └── qwen3.5_9b/
│       └── <timestamp>/
│           ├── evaluation.json
│           ├── raw.json
│           └── samples.json
├── notebooks/
│   └── 01_evaluation.ipynb
├── output/
│   ├── charts/
│   │   ├── accuracy.png
│   │   ├── accuracy_time.png
│   │   ├── empty_responses.png
│   │   ├── exact_match.png
│   │   ├── f1.png
│   │   └── time.png
│   └── evaluations.csv
├── reports/
│   └── izvjestaj_evaluacije.md
├── src/
│   ├── cli/
│   │   ├── __init__.py
│   │   └── terminal.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── evaluation.py
│   │   └── models.py
│   ├── __init__.py
│   └── main.py
├── tests/
│   ├── __init__.py
│   ├── test_evaluation.py
│   └── test_ollama_models.py
├── .gitignore
├── README.md
└── requirements.txt
```
