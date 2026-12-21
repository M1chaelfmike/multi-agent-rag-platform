import unittest

from app.services.pdf_text_recovery import _align_span_text


class PdfTextRecoveryAlignmentTests(unittest.TestCase):
    def test_recovers_mineru_replacement_pair_to_math_symbol(self):
        recovered, changes = _align_span_text(
            "passed through �� transformer blocks",
            "passed through 𝑁 transformer blocks",
        )

        self.assertEqual(
            recovered,
            "passed through 𝑁 transformer blocks",
        )
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["replacement"], "𝑁")

    def test_ignores_whitespace_difference_around_math_symbol(self):
        recovered, changes = _align_span_text(
            ". Let �� denote a",
            ". Let 𝑊denote a",
        )

        # Existing MinerU whitespace is preserved; only the damaged glyph changes.
        self.assertEqual(recovered, ". Let 𝑊 denote a")
        self.assertEqual(len(changes), 1)

    def test_recovers_multiple_independent_runs(self):
        recovered, changes = _align_span_text(
            "A �� B �� C",
            "A 𝑁 B 𝑡 C",
        )

        self.assertEqual(recovered, "A 𝑁 B 𝑡 C")
        self.assertEqual(
            [item["replacement"] for item in changes],
            ["𝑁", "𝑡"],
        )

    def test_does_not_guess_when_other_text_differs(self):
        recovered, changes = _align_span_text(
            "normal �� behavior",
            "normal 𝑁 behaviours",
        )

        self.assertIsNone(recovered)
        self.assertEqual(changes, [])

    def test_does_not_guess_when_source_has_no_missing_glyph(self):
        recovered, changes = _align_span_text(
            "normal �� behavior",
            "normal behavior",
        )

        self.assertIsNone(recovered)
        self.assertEqual(changes, [])


if __name__ == "__main__":
    unittest.main()
