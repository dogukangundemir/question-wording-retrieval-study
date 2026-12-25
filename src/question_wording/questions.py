"""Question sampling and rule-based rewrites that preserve the meaning."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STYLES = {"polite": "Could you tell me {}?", "indirect": "I would like to know {}."}
_AUXILIARY = re.compile(
    r"\b(is|are|was|were|am|be|been|do|does|did|has|have|had|can|could|will|would|shall|should"
    r"|may|might|must|cannot)\b|n't\b",
    re.IGNORECASE,
)
_SUBJECT_QUESTION = re.compile(r"(who|what|which|how many|how much)\s+\S+\s+\S.*", re.IGNORECASE)
_PASSIVE_QUESTION = re.compile(
    r"(when|where|why|how|(?:in|on|at|by|from) (?:what|which) \w+) (is|are|was|were) (.+?) "
    r"((?:(?:first|originally|officially|finally) )?"
    r"(?:\w+(?<!e)ed|born|built|found|held|known|made|sold|spoken|taught|written))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Question:
    """An answerable question; `passage` is the position of its source passage."""

    id: str
    text: str
    answers: tuple[str, ...]
    passage: int


def to_clause(question: str) -> str | None:
    """Turn a direct question into an embedded clause, or return None if no rule applies.

    Without an auxiliary verb the question word belongs to the subject, so the word order
    stays. In a passive question the auxiliary moves behind the subject.
    """
    text = " ".join(question.split())
    if not text.endswith("?") or re.search(r"[.?!;]\s", text):
        return None
    body = text[:-1].rstrip()
    if _SUBJECT_QUESTION.fullmatch(body) and not _AUXILIARY.search(body):
        return body[0].lower() + body[1:]
    match = _PASSIVE_QUESTION.fullmatch(body)
    if match and not _AUXILIARY.search(match[3]):
        return f"{match[1].lower()} {match[3]} {match[2].lower()} {match[4]}"
    return None


def sample_questions(
    parquet: Path, n_questions: int, n_others: int, seed: int
) -> tuple[list[Question], list[str]]:
    """Sample questions from distinct passages, and return them with the search collection."""
    frame = pd.read_parquet(parquet, columns=["id", "context", "question", "answers"])
    usable = frame["answers"].map(lambda answers: len(answers["text"]) > 0)
    usable &= frame["question"].map(lambda text: to_clause(text) is not None)
    shuffled = frame[usable].sample(frac=1, random_state=seed)
    chosen = shuffled.drop_duplicates("context").head(n_questions)
    if len(chosen) < n_questions:
        raise ValueError(f"Only {len(chosen)} usable questions, {n_questions} requested")
    pool = sorted(set(frame["context"]) - set(chosen["context"]))
    others = np.random.default_rng(seed).choice(len(pool), min(n_others, len(pool)), replace=False)
    passages = sorted([*chosen["context"], *(pool[i] for i in others)])
    questions = [
        Question(
            row.id,
            " ".join(row.question.split()),
            tuple(dict.fromkeys(map(str, row.answers["text"]))),
            passages.index(row.context),
        )
        for row in chosen.itertuples()
    ]
    return questions, passages
