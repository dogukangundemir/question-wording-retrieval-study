"""Checks against independent references; no real model is loaded."""

import math

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import bootstrap as scipy_bootstrap
from sklearn.metrics import ndcg_score
from sklearn.neighbors import NearestNeighbors
from transformers import Qwen2Config, Qwen2ForCausalLM

from question_wording.model import INSTRUCTION, MARKER, LanguageModel
from question_wording.questions import Question, sample_questions, to_clause
from question_wording.search import embedding_scorer, top_passages, word_scorer
from question_wording.study import bootstrap, exact_match, ndcg, study_pair, summarise, token_f1

PASSAGES = [
    "The old bridge crosses the river near the mill.",
    "Anna Berg designed the stone bridge in 1901.",
    "You could tell me about the harbour.",
    "The museum shows ships, maps and tools.",
    "Farmers grow barley on the northern hills.",
    "A storm damaged the lighthouse in 1920.",
]


def encode(texts):
    counts = np.array([[text.lower().count(chr(97 + i)) for i in range(26)] for text in texts])
    return counts / np.linalg.norm(counts, axis=1, keepdims=True)


SCORERS = {"bm25": word_scorer(PASSAGES), "embeddings": embedding_scorer(PASSAGES, encode)}


@pytest.mark.parametrize(
    ("question", "clause"),
    [
        ("Who designed the stone bridge?", "who designed the stone bridge"),
        ("When was the Eiffel Tower built?", "when the Eiffel Tower was built"),
        ("In what country is Normandy located?", "in what country Normandy is located"),
        ("When was the club first founded?", "when the club was first founded"),
        ("When did the war begin?", None),
        ("What is the capital of France?", None),
        ("Who didn't sign the treaty?", None),
    ],
)
def test_rewrite_rules(question, clause):
    assert to_clause(question) == clause


def test_sampling_is_repeatable_and_keeps_the_source_passage(tmp_path):
    path = tmp_path / "sample.parquet"
    records = [
        {
            "id": str(i),
            "context": f"Passage {i % 20}",
            "question": f"Who wrote book {i}?" if i % 3 else f"When did event {i} begin?",
            "answers": {"text": [f"Author {i}"] if i % 4 else []},
        }
        for i in range(60)
    ]
    pd.DataFrame(records).to_parquet(path)
    questions, passages = sample_questions(path, 8, 5, seed=3)
    assert (questions, passages) == sample_questions(path, 8, 5, seed=3)
    assert len(set(passages)) == 13 and len({q.passage for q in questions}) == 8
    for number, question in ((int(q.id), q) for q in questions):
        assert number % 3 and number % 4
        assert passages[question.passage] == f"Passage {number % 20}"


def test_bm25_matches_the_published_formula():
    documents = [["red", "fox"], ["red", "red", "hen"], ["dog"], ["cat"], ["cow", "pig"], ["owl"]]
    average = sum(map(len, documents)) / len(documents)

    def term(word, document):
        containing, count = sum(word in d for d in documents), document.count(word)
        weight = math.log((len(documents) - containing + 0.5) / (containing + 0.5))
        return weight * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * len(document) / average))

    expected = [term("red", d) + term("hen", d) for d in documents]
    np.testing.assert_allclose(word_scorer([" ".join(d) for d in documents])("Red hen?"), expected)


def test_embedding_search_matches_nearest_neighbours():
    reference = NearestNeighbors(n_neighbors=5, metric="cosine").fit(encode(PASSAGES))
    query = "Who designed the stone bridge?"
    expected = reference.kneighbors(encode([query]), return_distance=False)[0]
    assert top_passages(SCORERS["embeddings"], query, 5) == expected.tolist()


@pytest.mark.parametrize("relevant", range(8))
def test_ndcg_matches_scikit_learn(relevant):
    ranking = [4, 2, 7, 0, 5, 1, 3, 6]
    truth, scores = np.zeros((1, 8)), np.zeros((1, 8))
    truth[0, relevant] = 1
    scores[0, ranking] = np.arange(8, 0, -1)
    assert ndcg(ranking[:5], relevant) == pytest.approx(ndcg_score(truth, scores, k=5))


def test_answer_measures_match_hand_calculation():
    assert exact_match("The Anna Berg.", ["Berg", "anna berg"]) == 1
    assert exact_match("Anna", ["Anna Berg"]) == 0
    assert token_f1("by Anna Berg", ["Berg", "Anna Berg"]) == pytest.approx(0.8)
    assert token_f1("", ["Berg"]) == 0


def test_bootstrap_matches_scipy():
    values = np.random.default_rng(0).normal(0.2, 1, 40)
    result = bootstrap(values, seed=1)
    reference = scipy_bootstrap((values,), np.mean, method="percentile", rng=2).confidence_interval
    assert result == bootstrap(values, seed=1)
    expected = [values.mean(), reference.low, reference.high]
    assert list(result.values()) == pytest.approx(expected, abs=0.02)


class CharacterTokenizer:
    """One token per ASCII character; decoding lists the token numbers."""

    def __call__(self, text, **_):
        return {"input_ids": torch.tensor([[ord(character) for character in text]])}

    def apply_chat_template(self, messages, **_):
        return "".join(message["content"] for message in messages)

    def decode(self, tokens, **_):
        return " ".join(map(str, tokens))


def test_shared_passage_state_matches_full_recomputation(monkeypatch, tmp_path):
    torch.manual_seed(0)
    tiny = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, initializer_range=1.0,
    )).eval()
    tiny.generation_config.eos_token_id = [128]  # Outside the vocabulary, so never produced.
    source = "question_wording.model."
    monkeypatch.setattr(
        source + "AutoTokenizer.from_pretrained", lambda *_, **__: CharacterTokenizer()
    )
    monkeypatch.setattr(source + "AutoModelForCausalLM.from_pretrained", lambda *_, **__: tiny)
    model = LanguageModel(tmp_path, max_new_tokens=6)

    def recompute(question):
        prompt = f"{INSTRUCTION}Passage 1: {PASSAGES[0]}{MARKER}{question}"
        tokens = [ord(character) for character in prompt]
        with torch.inference_mode():
            for _ in range(6):
                tokens.append(int(tiny(input_ids=torch.tensor([tokens])).logits[0, -1].argmax()))
        return " ".join(map(str, tokens[-6:]))

    for question in ("Who built it?", "I would like to know who built it.", "Who built it?"):
        assert model.answer((PASSAGES[0],), question) == recompute(question)


def test_unchanged_question_changes_nothing():
    question = Question("q", "Who designed the stone bridge?", ("Anna Berg",), 1)
    row = study_pair(question, question.text, PASSAGES, SCORERS, lambda p, q: p[0] + q)
    assert all(search["overlap"] == 1 for search in row["search"].values())
    assert all(cell["changed"] == 0 for cell in row["cells"].values())


def test_model_that_ignores_the_question_has_no_wording_effect():
    question = Question("q", PASSAGES[1], ("Anna Berg",), 1)
    row = study_pair(question, PASSAGES[3], PASSAGES, SCORERS, lambda p, q: p[0])
    summary = summarise([row], seed=1)
    assert summary["search_step"]["changed"]["mean"] == 1
    for effect in ("model_step", "interaction"):
        assert all(set(value.values()) == {0} for value in summary[effect].values())


def test_effects_average_within_questions_first():
    def row(identifier, *values):
        names = ("original", "model_only", "search_only", "both")
        cells = {n: dict.fromkeys(("changed", "exact_match", "token_f1"), v)
                 for n, v in zip(names, values, strict=True)}
        return {"question_id": identifier, "search": {}, "cells": cells}

    summary = summarise([row("a", 1, 0, 1, 0), row("a", 1, 1, 0, 1), row("b", 0, 1, 0, 0)], seed=1)
    steps = ("search_step", "model_step", "both_steps", "interaction")
    assert [summary[s]["token_f1"]["mean"] for s in steps] == [-0.25, 0.25, -0.25, -0.25]
