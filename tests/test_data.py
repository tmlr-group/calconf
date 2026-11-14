import json
import tempfile
import unittest
from pathlib import Path

from calconf.data import load_questions, prepare_dataset


class QuestionFileTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "questions.jsonl"

    def write(self, text):
        self.path.write_text(text, encoding="utf-8")
        return self.path

    def test_jsonl_preserves_order_unicode_and_prompt_whitespace(self):
        rows = [
            {"qid": "second", "prompt": "  求解 x。\nDo not strip.  ", "answer": "42"},
            {"qid": "first", "prompt": "Another question", "answer": "7"},
        ]
        self.write("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n\n")
        self.assertEqual(load_questions(self.path), rows)

    def test_json_list_and_utf8_bom(self):
        rows = [{"qid": "q", "prompt": "Question?", "answer": "0"}]
        self.write("\ufeff" + json.dumps(rows, indent=2))
        self.assertEqual(load_questions(self.path), rows)

    def test_missing_answer_is_explicitly_empty(self):
        self.write(json.dumps({"qid": "q", "prompt": "Code task", "extra": "ignored"}))
        self.assertEqual(
            load_questions(self.path), [{"qid": "q", "prompt": "Code task", "answer": ""}]
        )

    def test_reject_empty_files_and_lists(self):
        for text in ("", " \n\n", "[]"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                load_questions(self.write(text))

    def test_reject_missing_invalid_or_duplicate_question_ids(self):
        for row in (
            {"prompt": "Question"},
            {"qid": " ", "prompt": "Question"},
            {"qid": 1, "prompt": "Question"},
            {"qid": None, "prompt": "Question"},
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                load_questions(self.write(json.dumps(row)))
        row = {"qid": "same", "prompt": "Question", "answer": "42"}
        with self.assertRaisesRegex(ValueError, "duplicate qid"):
            load_questions(self.write(json.dumps([row, row])))

    def test_reject_missing_or_nontext_prompts(self):
        for row in (
            {"qid": "q"},
            {"qid": "q", "prompt": " \n "},
            {"qid": "q", "prompt": 42},
            {"qid": "q", "prompt": ["Question"]},
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                load_questions(self.write(json.dumps(row)))

    def test_reject_malformed_rows_and_answers(self):
        for text in ('{"qid":', "[1]", '{"qid":"q","prompt":"Q","answer":42}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                load_questions(self.write(text))

    def test_prepare_never_overwrites_data_or_provenance(self):
        with self.assertRaises(ValueError):
            prepare_dataset("MathArena/aime_2025", self.path.with_name("reserved.metadata.json"))
        self.write("preserve this file")
        with self.assertRaises(FileExistsError):
            prepare_dataset("MathArena/aime_2025", self.path)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "preserve this file")
        second = self.path.with_name("second.jsonl")
        second.with_suffix(".metadata.json").write_text("preserve metadata", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            prepare_dataset("MathArena/aime_2025", second)
        self.assertFalse(second.exists())


if __name__ == "__main__":
    unittest.main()
