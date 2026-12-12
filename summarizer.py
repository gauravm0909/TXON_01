"""TXON Task 01: Basic Prompting & Text Summarizer API.

Summarizes user console input or local `.txt` articles into a clean overview
and exactly 3 concise bullet-point takeaways using OpenAI API, Hugging Face
Inference API, or a clearly labeled local extractive fallback.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import requests

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SYSTEM_PROMPT = (
    "You are an expert technical editor. Summarize the provided text clearly "
    "and accurately using only information present in the text. Format your "
    "response in two sections:\n"
    "Overview: <1-2 concise sentences summarizing the main idea>\n\n"
    "Key Takeaways:\n"
    "- <concise bullet point 1>\n"
    "- <concise bullet point 2>\n"
    "- <concise bullet point 3>\n"
    "Provide exactly 3 bullet points under Key Takeaways."
)

USER_PROMPT_TEMPLATE = (
    "Please summarize the following text into a brief overview and exactly "
    "3 concise bullet-point takeaways:\n\n"
    "\"\"\"\n{text}\n\"\"\""
)

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
        "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "their", "them", "they", "this", "to", "was", "were", "will",
        "with", "which", "while", "into", "can", "also", "more", "most", "such",
        "than", "then", "there", "these", "those", "about", "after", "over",
    }
)


@dataclass(frozen=True)
class SummaryResult:
    """Structured output returned by a summarization backend."""

    summary_text: str
    provider: str
    model: str
    input_words: int
    source_label: str
    used_fallback: bool = False


def load_env_file(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from a local .env file if present."""
    candidate = env_path or Path(__file__).resolve().parent / ".env"
    if not candidate.is_file():
        return
    for raw_line in candidate.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def build_messages(text: str) -> list[dict[str, str]]:
    """Create standard system and user chat messages for text summarization."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=cleaned)},
    ]


def read_text_file(file_path: str | Path) -> str:
    """Read and validate text from a local .txt file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Input file is empty: {path}")
    return content


def save_summary_file(output_path: str | Path, content: str) -> Path:
    """Save formatted summary text to an output file using UTF-8 encoding."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip() + "\n", encoding="utf-8")
    return path


def summarize_with_openai(
    text: str,
    api_key: str,
    model: str = DEFAULT_OPENAI_MODEL,
    api_url: str = DEFAULT_OPENAI_URL,
    timeout: int = 30,
) -> str:
    """Generate a 3-bullet summary via the OpenAI Chat Completions REST API."""
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required for the OpenAI provider.")
    payload = {
        "model": model,
        "messages": build_messages(text),
        "temperature": 0.3,
        "max_tokens": 350,
    }
    response = requests.post(
        api_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout,
    )
    if response.status_code >= 400:
        raise RuntimeError(
            f"OpenAI API error ({response.status_code}): {response.text[:300]}"
        )
    data = response.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected OpenAI response structure: {data}") from exc


def summarize_with_huggingface(
    text: str,
    api_key: str,
    model: str = DEFAULT_HF_MODEL,
    timeout: float = 45.0,
) -> str:
    """Generate a 3-bullet summary via the Hugging Face Inference API."""
    if not api_key:
        raise ValueError("HF_TOKEN is required for the Hugging Face provider.")
    from huggingface_hub import InferenceClient

    client = InferenceClient(model=model, api_key=api_key, timeout=timeout)
    messages = build_messages(text)
    try:
        response = client.chat_completion(
            messages=messages,
            model=model,
            max_tokens=350,
            temperature=0.3,
        )
        content = response.choices[0].message.content
        if content and content.strip():
            return content.strip()
    except Exception as chat_err:
        # Some classic HF models only support the summarization endpoint.
        try:
            summary_out = client.summarization(text.strip(), model=model)
            raw_summary = getattr(summary_out, "summary_text", "") or str(summary_out)
            return _format_plain_summary_as_three_bullets(raw_summary)
        except Exception:
            raise RuntimeError(f"Hugging Face Inference API error: {chat_err}") from chat_err
    raise RuntimeError("Hugging Face API returned an empty summary.")


def _split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"(?<=[.!?])\s+", normalized)
    return [part.strip() for part in parts if len(part.strip()) > 10]


def _format_plain_summary_as_three_bullets(raw_summary: str) -> str:
    sentences = _split_sentences(raw_summary)
    if not sentences:
        sentences = [raw_summary.strip()]
    overview = sentences[0]
    bullets = sentences[:3]
    while len(bullets) < 3:
        bullets.append(sentences[len(bullets) % len(sentences)])
    bullet_lines = "\n".join(f"- {item.rstrip('.')}" for item in bullets[:3])
    return f"Overview: {overview}\n\nKey Takeaways:\n{bullet_lines}"


def summarize_locally(text: str) -> str:
    """Offline extractive fallback producing an overview + 3 bullet points."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")

    sentences = _split_sentences(cleaned)
    if not sentences:
        single = re.sub(r"\s+", " ", cleaned)
        return (
            f"Overview: {single}\n\n"
            "Key Takeaways:\n"
            f"- {single}\n"
            "- Input was shorter than a multi-sentence paragraph.\n"
            "- Provide longer text or connect an LLM key for abstractive synthesis."
        )

    words = re.findall(r"[a-zA-Z0-9']+", cleaned.lower())
    freq = Counter(w for w in words if w not in STOPWORDS and len(w) > 2)
    max_freq = max(freq.values(), default=1)

    scored: list[tuple[float, int, str]] = []
    for idx, sentence in enumerate(sentences):
        tokens = re.findall(r"[a-zA-Z0-9']+", sentence.lower())
        if not tokens:
            continue
        tf_score = sum(freq[t] / max_freq for t in tokens) / math.sqrt(len(tokens))
        lead_bonus = 0.25 if idx == 0 else 0.0
        scored.append((tf_score + lead_bonus, idx, sentence))

    top_count = min(3, len(scored))
    ranked = sorted(scored, key=lambda item: item[0], reverse=True)
    selected_indices = sorted(item[1] for item in ranked[:top_count])
    selected = [sentences[i] for i in selected_indices]

    overview = sentences[0]
    bullets = list(selected)
    for fallback_sentence in sentences:
        if len(bullets) >= 3:
            break
        if fallback_sentence not in bullets:
            bullets.append(fallback_sentence)
    while len(bullets) < 3:
        bullets.append(bullets[-1])

    bullet_lines = "\n".join(f"- {b.strip()}" for b in bullets[:3])
    return f"Overview: {overview}\n\nKey Takeaways:\n{bullet_lines}"


def get_api_keys() -> tuple[str, str]:
    """Return configured (openai_api_key, huggingface_api_key) from env."""
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    hf_key = (
        os.getenv("HF_TOKEN", "").strip()
        or os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip()
    )
    return openai_key, hf_key


def resolve_provider(
    requested: str,
    openai_key: str,
    hf_key: str,
) -> tuple[str, bool]:
    """Select active provider and indicate whether local fallback was triggered."""
    choice = requested.lower()
    if choice == "auto":
        if openai_key:
            return "openai", False
        if hf_key:
            return "huggingface", False
        return "local", True
    if choice == "openai":
        if not openai_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Export OPENAI_API_KEY or pass --provider local."
            )
        return "openai", False
    if choice == "huggingface":
        if not hf_key:
            raise ValueError(
                "HF_TOKEN (or HUGGINGFACEHUB_API_TOKEN) is not set. "
                "Export HF_TOKEN or pass --provider local."
            )
        return "huggingface", False
    if choice == "local":
        return "local", False
    raise ValueError(f"Unsupported provider: {requested}")


def summarize_text(
    text: str,
    provider: str = "auto",
    model: str | None = None,
    source_label: str = "console input",
) -> SummaryResult:
    """Summarize text using the selected provider and return structured results."""
    load_env_file()
    openai_key, hf_key = get_api_keys()
    active_provider, auto_fallback = resolve_provider(provider, openai_key, hf_key)
    word_count = len(re.findall(r"\S+", text))

    if active_provider == "openai":
        active_model = model or DEFAULT_OPENAI_MODEL
        summary = summarize_with_openai(text, api_key=openai_key, model=active_model)
    elif active_provider == "huggingface":
        active_model = model or DEFAULT_HF_MODEL
        summary = summarize_with_huggingface(text, api_key=hf_key, model=active_model)
    else:
        active_model = "extractive-frequency-v1"
        summary = summarize_locally(text)

    return SummaryResult(
        summary_text=summary,
        provider=active_provider,
        model=active_model,
        input_words=word_count,
        source_label=source_label,
        used_fallback=auto_fallback,
    )


def format_summary_output(result: SummaryResult) -> str:
    """Render a clean terminal and file-ready summary report."""
    lines = [
        "=" * 64,
        "TXON 01 — TEXT SUMMARIZER OUTPUT",
        "=" * 64,
        f"Source   : {result.source_label}",
        f"Words    : {result.input_words}",
        f"Provider : {result.provider} ({result.model})",
    ]
    if result.used_fallback:
        lines.append(
            "Notice   : No OPENAI_API_KEY or HF_TOKEN found; ran local extractive fallback."
        )
    lines.extend(["-" * 64, result.summary_text, "=" * 64])
    return "\n".join(lines)


def _read_multiline_console_input() -> str:
    print("Paste or type your text below. Enter a blank line (or 'END') when finished:")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip().upper() == "END" or (line == "" and lines):
            break
        if line != "":
            lines.append(line)
    return "\n".join(lines).strip()


def interactive_session() -> tuple[str, str]:
    """Prompt the user in the terminal for text input (console or .txt file)."""
    print("\n--- TXON 01: Basic Prompting & Text Summarizer ---")
    print("1. Enter text directly in the console")
    print("2. Load text from a local .txt file")
    choice = input("Select input option (1/2) [1]: ").strip() or "1"

    if choice == "2":
        default_sample = Path(__file__).resolve().parent / "samples" / "ai_healthcare_article.txt"
        prompt = f"Enter path to .txt file [{default_sample}]: "
        file_input = input(prompt).strip() or str(default_sample)
        text = read_text_file(file_input)
        return text, str(file_input)

    text = _read_multiline_console_input()
    if not text:
        raise ValueError("No text entered from console.")
    return text, "console input"


def build_parser() -> argparse.ArgumentParser:
    """Configure CLI arguments."""
    parser = argparse.ArgumentParser(
        description="TXON 01: Summarize console text or .txt files into 3 bullet points."
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "-f", "--file", type=str, help="Path to a local .txt file to summarize."
    )
    input_group.add_argument(
        "-t", "--text", type=str, help="Direct text string to summarize."
    )
    parser.add_argument(
        "-o", "--output", type=str, help="Optional file path to save the summary."
    )
    parser.add_argument(
        "-p",
        "--provider",
        choices=("auto", "openai", "huggingface", "local"),
        default="auto",
        help="AI backend provider (default: auto-detect API key, else local fallback).",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help="Optional model override for OpenAI or Hugging Face.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    interactive_mode = not args.file and not args.text

    try:
        if args.file:
            text = read_text_file(args.file)
            source_label = args.file
        elif args.text:
            text = args.text.strip()
            source_label = "CLI --text argument"
        else:
            text, source_label = interactive_session()

        result = summarize_text(
            text=text,
            provider=args.provider,
            model=args.model,
            source_label=source_label,
        )
        formatted = format_summary_output(result)
        print("\n" + formatted)

        output_path = args.output
        if interactive_mode and not output_path:
            save_reply = input("\nSave summary to a file? (y/N): ").strip().lower()
            if save_reply in {"y", "yes"}:
                default_out = Path(__file__).resolve().parent / "outputs" / "summary.txt"
                output_path = (
                    input(f"Output file path [{default_out}]: ").strip()
                    or str(default_out)
                )

        if output_path:
            saved = save_summary_file(output_path, formatted)
            print(f"\nSaved summary to: {saved}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
