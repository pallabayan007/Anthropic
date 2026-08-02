import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from claude_app.evaluator import (
    evaluate_groundedness,
    evaluate_correctness,
    evaluate_relevance,
    evaluate_retrieval_relevance,
    evaluate_response,
)
import unittest


class EvaluatorTestCase(unittest.TestCase):
    def test_groundedness_with_tool_result(self):
        response = "The answer is 2. (from calculator)"
        tool_results = ["{\"result\": 2}"]
        res = evaluate_groundedness(response, tool_results=tool_results)
        self.assertGreaterEqual(res["score"], 0.6)

    def test_correctness_with_calculator_match(self):
        response = "The result is 2"
        tool_results = [{"name": "calculator", "content": '{"result": 2}'}]
        res = evaluate_correctness(response, tool_results=tool_results)
        self.assertEqual(res["score"], 1.0)

    def test_relevance_simple(self):
        prompt = "What's the weather today in London?"
        response = "The weather in London is rainy today."
        res = evaluate_relevance(response, prompt)
        self.assertGreater(res["score"], 0.0)

    def test_retrieval_relevance(self):
        response = "According to the manual, use the following command: git clone ..."
        retrievals = ["This manual explains how to git clone repositories and use git."]
        res = evaluate_retrieval_relevance(response, retrievals)
        self.assertGreater(res["score"], 0.0)

    def test_evaluate_response_combined(self):
        prompt = "Calculate 1+1"
        response = "1+1 equals 2"
        tool_results = [{"name": "calculator", "content": '{"result": 2}'}]
        report = evaluate_response(response, prompt, tool_results=tool_results, retrievals=None)
        self.assertIn("groundedness", report)
        self.assertIn("correctness", report)
        self.assertGreaterEqual(report["overall"], 0.0)
