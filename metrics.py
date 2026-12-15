"""Caption evaluation using whitespace-tokenized text."""

import math
from collections import Counter


def _ngrams(words, n):
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def corpus_bleu(predictions: list[str], references: list[list[str]]) -> dict[str, float]:
    """Return unsmoothed cumulative BLEU-1 through BLEU-4 on a 0–100 scale.

    Each prediction has its own list of reference captions. Orders with no
    candidate n-grams or no matches score zero.
    """
    if len(predictions) != len(references) or not all(references):
        raise ValueError("Each prediction requires at least one reference caption.")

    matches = [0] * 4
    totals = [0] * 4
    predicted_length = reference_length = 0
    for prediction, captions in zip(predictions, references):
        words = prediction.split()
        refs = [caption.split() for caption in captions]
        predicted_length += len(words)
        reference_length += min(map(len, refs), key=lambda r: (abs(r - len(words)), r))
        for i in range(4):
            counts = _ngrams(words, i + 1)
            limit = Counter()
            for ref in refs:
                limit |= _ngrams(ref, i + 1)  # Maximum count across references.
            matches[i] += sum((counts & limit).values())
            totals[i] += sum(counts.values())

    if not predicted_length:
        return {f"bleu{n}": 0.0 for n in range(1, 5)}
    penalty = math.exp(min(0, 1 - reference_length / predicted_length))
    scores = {}
    product = 1.0
    for n, (hits, total) in enumerate(zip(matches, totals), 1):
        product *= hits / total if total else 0.0
        scores[f"bleu{n}"] = 100 * penalty * product ** (1 / n)
    return scores
