"""Passage search with BM25 and with sentence embeddings."""

import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer

Scorer = Callable[[str], np.ndarray]
Encoder = Callable[[Sequence[str]], np.ndarray]


def top_passages(scorer: Scorer, query: str, k: int) -> list[int]:
    """Return the positions of the k best passages; ties keep the passage order."""
    return np.argsort(-scorer(query), kind="stable")[:k].tolist()


def word_scorer(passages: Sequence[str]) -> Scorer:
    """Return a BM25 scorer over lower-case words, without a stop word list."""

    def split(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    index = BM25Okapi([split(passage) for passage in passages])
    return lambda query: index.get_scores(split(query))


def embedding_scorer(passages: Sequence[str], encode: Encoder) -> Scorer:
    """Return a cosine similarity scorer; the encoder must give unit-length vectors."""
    vectors = encode(passages)
    return lambda query: vectors @ encode([query])[0]


def load_encoder(folder: Path, batch_size: int = 32, max_tokens: int = 256) -> Encoder:
    """Load a local sentence encoder with mean pooling and unit-length output."""
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True).float().eval()

    @torch.inference_mode()
    def encode(texts: Sequence[str]) -> np.ndarray:
        parts = []
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                list(texts[start : start + batch_size]),
                padding=True, truncation=True, max_length=max_tokens, return_tensors="pt",
            )
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (model(**batch).last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
            parts.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
        return np.concatenate(parts)

    return encode
