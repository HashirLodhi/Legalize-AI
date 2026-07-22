import json
import unittest
from collections import Counter
from pathlib import Path

from evaluation import answer_faithfulness, citations_are_supported, retrieval_precision, unsupported_answer_passed
from query_classifier import classify_query


class QualityTests(unittest.TestCase):
    def test_query_categories(self):
        self.assertEqual(classify_query("Explain Article 62 of the Constitution"), "constitutional")
        self.assertEqual(classify_query("What is the punishment for theft under the PPC?"), "criminal")
        self.assertEqual(classify_query("What is the bail procedure after arrest?"), "procedural")
        self.assertEqual(classify_query("Give me a pasta recipe"), "out-of-scope")

    def test_retrieval_precision(self):
        retrieved = [{"document": "Constitution.pdf", "page": 10}, {"document": "Constitution.pdf", "page": 11}]
        self.assertEqual(retrieval_precision(retrieved, [{"document": "Constitution.pdf", "page": 10}]), 0.5)

    def test_faithfulness_and_supported_citations(self):
        answer = "The Constitution protects rights [Constitution.pdf, p. 10]."
        retrieved = [{"document": "Constitution.pdf", "page": 10, "text": "The Constitution protects rights"}]
        self.assertEqual(answer_faithfulness(answer, [retrieved[0]["text"]]), 1.0)
        self.assertTrue(citations_are_supported(answer, retrieved))
        self.assertFalse(citations_are_supported("Claim [Constitution.pdf, p. 99].", retrieved))

    def test_hallucination_guard_accepts_abstention(self):
        self.assertTrue(unsupported_answer_passed("The provided legal documents do not contain specific provisions regarding this topic."))

    def test_expert_review_queue_has_balanced_unreviewed_questions(self):
        dataset_path = Path(__file__).parents[1] / "expert_review_questions.json"
        records = json.loads(dataset_path.read_text(encoding="utf-8"))
        self.assertEqual(len(records), 40)
        self.assertEqual(set(Counter(item["area"] for item in records).values()), {5})
        self.assertTrue(all(item["review_status"] == "pending_expert_review" for item in records))
        self.assertTrue(all(item["expected_sources"] == [] for item in records))

    def test_ui_does_not_monkey_patch_dependencies_or_expose_exceptions(self):
        app_source = (Path(__file__).parents[1] / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("_json_schema_to_python_type", app_source)
        self.assertNotIn("Jinja2Templates.TemplateResponse =", app_source)
        self.assertNotIn("str(e)", app_source)


if __name__ == "__main__":
    unittest.main()
