import math
import unittest

from metrics import corpus_bleu


class CorpusBleuTests(unittest.TestCase):
    def test_exact_match_with_one_reference(self):
        scores = corpus_bleu(["a dog runs fast"], [["a cat sleeps", "a dog runs fast"]])
        self.assertEqual(scores, {f"bleu{n}": 100.0 for n in range(1, 5)})

    def test_clip_by_maximum_per_reference(self):
        scores = corpus_bleu(["a a a b"], [["a a b", "a b"]])
        self.assertEqual(scores["bleu1"], 75.0)
        self.assertAlmostEqual(scores["bleu2"], 100 * math.sqrt(0.75 * 2 / 3))
        self.assertAlmostEqual(scores["bleu3"], 100 * 0.25 ** (1 / 3))
        self.assertEqual(scores["bleu4"], 0.0)

    def test_pool_counts_without_crossing_sentence_boundaries(self):
        scores = corpus_bleu(["a", "b c d"], [["b"], ["b c d"]])
        self.assertEqual(scores["bleu1"], 75.0)
        self.assertAlmostEqual(scores["bleu2"], 100 * math.sqrt(0.75))
        self.assertEqual(scores["bleu4"], 0.0)

    def test_closest_length_prefers_shorter_on_tie(self):
        scores = corpus_bleu(["a b", "c"], [["a b x", "a"], ["c d e"]])
        self.assertAlmostEqual(scores["bleu2"], 100 * math.exp(1 - 4 / 3))

    def test_no_matches_or_empty_output(self):
        for prediction in ("", "x y z w"):
            scores = corpus_bleu([prediction], [["a b c d"]])
            self.assertEqual(scores, {f"bleu{n}": 0.0 for n in range(1, 5)})

    def test_missing_references(self):
        for references in ([], [[]]):
            with self.assertRaises(ValueError):
                corpus_bleu(["a"], references)
