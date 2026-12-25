"""Greedy question answering with a local language model on the CPU."""

from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

INSTRUCTION = (
    "Answer with a short phrase taken from the passages. "
    "Give only the answer, without a full sentence or an explanation."
)
MARKER = "\n\nQuestion: "


class LanguageModel:
    """Answers a question from passages; the most probable token is always chosen.

    The passages come before the question in the prompt, so their processed state is kept
    and shared by all wordings that use the same passages.
    """

    def __init__(self, folder: Path, max_new_tokens: int = 24) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True)
        self._model = model.float().eval()
        self._stop_tokens = set(model.generation_config.eos_token_id)
        self._max_new_tokens = max_new_tokens
        self._read = lru_cache(maxsize=4)(self._read_passages)

    def _tokens(self, text: str) -> torch.Tensor:
        return self._tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]

    def _read_passages(self, text: str) -> tuple[DynamicCache, int]:
        tokens, state = self._tokens(text), DynamicCache()
        self._model.model(input_ids=tokens, cache=state, use_cache=True)
        return state, tokens.shape[1]

    @torch.inference_mode()
    def answer(self, passages: tuple[str, ...], question: str) -> str:
        """Return the greedy answer to the question."""
        listed = "\n\n".join(f"Passage {i}: {text}" for i, text in enumerate(passages, start=1))
        messages = [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": listed + MARKER + question},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        cut = prompt.rindex(MARKER)
        state, length = self._read(prompt[:cut])
        tokens, produced = self._tokens(prompt[cut:]), []
        while len(produced) < self._max_new_tokens:
            output = self._model(input_ids=tokens, cache=state, use_cache=True, logits_to_keep=1)
            token = int(output.logits[0, -1].argmax())
            if token in self._stop_tokens:
                break
            produced.append(token)
            tokens = torch.tensor([[token]])
        state.crop(length - state.get_seq_length())
        return self._tokenizer.decode(produced, skip_special_tokens=True).strip()
