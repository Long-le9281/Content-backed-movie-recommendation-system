from __future__ import annotations

import unittest

import pandas as pd

from movie_recommender.evaluation.pipeline_validation import run_synthetic_validation, validate_unique_key


class PipelineValidationTests(unittest.TestCase):
    def test_duplicate_primary_key_is_rejected(self) -> None:
        frame = pd.DataFrame(
            [(1, "tt0000001"), (1, "tt0000002")],
            columns=["movieId", "tconst"],
        )
        with self.assertRaises(pd.errors.MergeError):
            validate_unique_key(frame, "movieId", "test links")

    def test_missing_primary_key_is_rejected(self) -> None:
        frame = pd.DataFrame({"movieId": [1, None]}, columns=["movieId"])
        with self.assertRaisesRegex(ValueError, "missing movieId"):
            validate_unique_key(frame, "movieId", "test links")

    def test_synthetic_error_handling_passes(self) -> None:
        report = run_synthetic_validation()
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(all(case["status"] == "PASS" for case in report["cases"]))


if __name__ == "__main__":
    unittest.main()
