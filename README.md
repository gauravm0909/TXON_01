# TXON_01 — Basic Prompting & Text Summarizer API

A beginner-friendly Python CLI tool that reads short articles from console input or `.txt` files and generates a clean overview plus **3 concise bullet-point takeaways** using **OpenAI API**, **Hugging Face Inference API**, or an offline local extractive fallback.

## Features

- **System & User Prompts**: Structured prompting template (`SYSTEM_PROMPT` + `USER_PROMPT_TEMPLATE`) ensuring consistent 1–2 sentence overviews and 3 bullet takeaways.
- **Dual API Support**: Connects to OpenAI (`gpt-4o-mini`) or Hugging Face Inference API (`Qwen/Qwen2.5-7B-Instruct` via `huggingface_hub.InferenceClient`), plus an automatic/explicit local extractive mode when no API key is configured.
- **Flexible File I/O**: Accepts console text input or `.txt` files (`--file`), prints formatted summaries in the terminal, and saves outputs (`--output`) cleanly.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env  # Add OPENAI_API_KEY or HF_TOKEN (optional)
```

## Usage

### 1. Interactive Terminal Mode
```bash
python summarizer.py
```

### 2. Summarize a Local `.txt` File and Save Output
```bash
python summarizer.py --file samples/ai_healthcare_article.txt --output outputs/healthcare_summary.txt
```

### 3. Summarize Inline Text with a Specific Provider
```bash
python summarizer.py --text "Your article text here..." --provider openai
python summarizer.py --file samples/renewable_energy_article.txt --provider huggingface
python summarizer.py --file samples/renewable_energy_article.txt --provider local
```

## Code Flow

1. `load_env_file()` & `resolve_provider()` detect `OPENAI_API_KEY` or `HF_TOKEN` (or select local fallback).
2. `build_messages()` pairs the 3-bullet `SYSTEM_PROMPT` with the `USER_PROMPT_TEMPLATE`.
3. `summarize_with_openai()` / `summarize_with_huggingface()` / `summarize_locally()` generates the summary.
4. `format_summary_output()` renders the formatted summary and `save_summary_file()` optionally writes it to disk.

## Running Tests

```bash
python -m unittest discover -s tests -v
```
