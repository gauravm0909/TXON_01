"""Unit and CLI tests for TXON_01 text summarizer."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import summarizer


class SummarizerTests(unittest.TestCase):
    def test_build_messages_contains_system_and_user_prompts(self) -> None:
        messages = summarizer.build_messages("Short sample paragraph about Python.")
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("3 bullet points", messages[0]["content"])
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Short sample paragraph about Python.", messages[1]["content"])

    def test_build_messages_rejects_empty_text(self) -> None:
        with self.assertRaises(ValueError):
            summarizer.build_messages("   \n\t ")

    def test_read_and_save_text_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "article.txt"
            out = Path(tmpdir) / "nested" / "summary.txt"
            src.write_text("Line one about AI. Line two about data.", encoding="utf-8")

            loaded = summarizer.read_text_file(src)
            self.assertIn("Line one about AI.", loaded)

            saved_path = summarizer.save_summary_file(out, "Overview: Test\n- One\n- Two\n- Three")
            self.assertTrue(saved_path.is_file())
            self.assertIn("Overview: Test", saved_path.read_text(encoding="utf-8"))

    def test_read_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            summarizer.read_text_file("does_not_exist_12345.txt")

    def test_local_summarizer_outputs_three_bullets(self) -> None:
        sample = (Path(__file__).resolve().parents[1] / "samples" / "ai_healthcare_article.txt").read_text(
            encoding="utf-8"
        )
        summary = summarizer.summarize_locally(sample)
        self.assertIn("Overview:", summary)
        self.assertIn("Key Takeaways:", summary)
        bullets = [line for line in summary.splitlines() if line.startswith("- ")]
        self.assertEqual(len(bullets), 3)

    @patch("summarizer.requests.post")
    def test_summarize_with_openai_sends_expected_payload(self, mock_post: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "Overview: Short summary.\n\nKey Takeaways:\n- Point A\n- Point B\n- Point C"
                    }
                }
            ]
        }
        mock_post.return_value = mock_response

        output = summarizer.summarize_with_openai("Sample article text.", api_key="sk-test")
        self.assertIn("Point A", output)
        mock_post.assert_called_once()
        sent_json = mock_post.call_args.kwargs["json"]
        self.assertEqual(sent_json["model"], summarizer.DEFAULT_OPENAI_MODEL)
        self.assertEqual(len(sent_json["messages"]), 2)

    @patch("huggingface_hub.InferenceClient")
    def test_summarize_with_huggingface_uses_chat_completion(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Overview: HF summary.\n\nKey Takeaways:\n- One\n- Two\n- Three"
                    )
                )
            ]
        )
        mock_client_cls.return_value = mock_client

        output = summarizer.summarize_with_huggingface("Sample text.", api_key="hf_test")
        self.assertIn("HF summary.", output)
        mock_client_cls.assert_called_once()

    def test_cli_file_and_output_end_to_end(self) -> None:
        sample_file = Path(__file__).resolve().parents[1] / "samples" / "renewable_energy_article.txt"
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "out.txt"
            with patch.dict(os.environ, {}, clear=True):
                code = summarizer.main(
                    ["--file", str(sample_file), "--provider", "local", "--output", str(out_file)]
                )
            self.assertEqual(code, 0)
            written = out_file.read_text(encoding="utf-8")
            self.assertIn("TXON 01", written)
            self.assertEqual(
                len([line for line in written.splitlines() if line.startswith("- ")]),
                3,
            )


if __name__ == "__main__":
    unittest.main()
