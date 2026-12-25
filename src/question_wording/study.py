"""The four-cell experiment, its measures and its bootstrap summary."""

import math
import re
import string
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from question_wording.questions import Question
from question_wording.search import Scorer, top_passages

TOP_K = 5
PROMPT_PASSAGES = 3
MEASURES = ("changed", "exact_match", "token_f1")
# Cell name: (wording for the search, wording for the model); 0 is original, 1 is rewritten.
CELLS = {"original": (0, 0), "model_only": (0, 1), "search_only": (1, 0), "both": (1, 1)}
EFFECTS = {
    "search_step": {"search_only": 1, "original": -1},
    "model_step": {"model_only": 1, "original": -1},
    "both_steps": {"both": 1, "original": -1},
    "interaction": {"both": 1, "search_only": -1, "model_only": -1, "original": 1},
}


def normalise(text: str) -> str:
    """Lower the case and remove punctuation, articles and extra spaces."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_match(answer: str, references: Sequence[str]) -> float:
    """Return 1 if the normalised answer equals any reference, otherwise 0."""
    return float(normalise(answer) in map(normalise, references))


def token_f1(answer: str, references: Sequence[str]) -> float:
    """Return the best word-level F1 score over the references."""

    def score(reference: str) -> float:
        left, right = normalise(answer).split(), normalise(reference).split()
        shared = (Counter(left) & Counter(right)).total()
        return 2 * shared / (len(left) + len(right)) if shared else 0.0

    return max(map(score, references))


def ndcg(ranking: Sequence[int], relevant: int) -> float:
    """Return the NDCG of a ranking when exactly one passage is relevant."""
    return 1 / math.log2(ranking.index(relevant) + 2) if relevant in ranking else 0.0


def bootstrap(values: np.ndarray, seed: int, resamples: int = 10_000) -> dict[str, float]:
    """Return the mean with a 95 percent percentile bootstrap interval."""
    picks = np.random.default_rng(seed).integers(len(values), size=(resamples, len(values)))
    low, high = np.quantile(values[picks].mean(axis=1), [0.025, 0.975])
    numbers = {"mean": values.mean(), "low": low, "high": high}
    return {name: round(float(number), 4) + 0.0 for name, number in numbers.items()}


def study_pair(
    question: Question,
    rewritten: str,
    passages: Sequence[str],
    scorers: Mapping[str, Scorer],
    answer: Callable[[tuple[str, ...], str], str],
) -> dict:
    """Search with both wordings and answer in all four cells from the embedding results."""
    wordings = (question.text, rewritten)
    found = {name: [top_passages(s, w, TOP_K) for w in wordings] for name, s in scorers.items()}
    contexts = [tuple(passages[i] for i in r[:PROMPT_PASSAGES]) for r in found["embeddings"]]
    answers = {cell: answer(contexts[s], wordings[m]) for cell, (s, m) in CELLS.items()}
    search = {}
    for name, (before, after) in found.items():
        scores = ndcg(before, question.passage), ndcg(after, question.passage)
        search[name] = {
            "overlap": len(set(before) & set(after)) / len(before),
            "prompt_changed": float(before[:PROMPT_PASSAGES] != after[:PROMPT_PASSAGES]),
            "ndcg_original": scores[0],
            "ndcg_rewritten": scores[1],
            "ndcg_change": scores[1] - scores[0],
        }
    cells = {
        cell: {
            "answer": text,
            "changed": float(normalise(text) != normalise(answers["original"])),
            "exact_match": exact_match(text, question.answers),
            "token_f1": token_f1(text, question.answers),
        }
        for cell, text in answers.items()
    }
    texts = {"question_id": question.id, "question": question.text, "rewrite": rewritten}
    return {**texts, "references": list(question.answers), "search": search, "cells": cells}


def summarise(rows: Sequence[dict], seed: int) -> dict[str, dict[str, dict[str, float]]]:
    """Estimate every search measure, cell and step effect.

    Values are first averaged over the rewrites of a question, the unit of resampling.
    """
    records = []
    for row in rows:
        cells = row["cells"]
        record = {f"{n}.{m}": v for n, found in row["search"].items() for m, v in found.items()}
        record |= {f"{cell}.{m}": cells[cell][m] for cell in CELLS for m in MEASURES}
        for effect, weights in EFFECTS.items():
            for m in MEASURES:
                record[f"{effect}.{m}"] = sum(w * cells[c][m] for c, w in weights.items())
        records.append(record)
    identifiers = np.array([row["question_id"] for row in rows])
    means = pd.DataFrame(records).groupby(identifiers, sort=False).mean()
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for column in means:
        group, measure = column.split(".")
        summary.setdefault(group, {})[measure] = bootstrap(means[column].to_numpy(), seed)
    return summary
