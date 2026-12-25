"""Run the complete study and write results/."""

import json
import platform
import re
import time
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from question_wording.model import LanguageModel
from question_wording.questions import STYLES, sample_questions, to_clause
from question_wording.search import embedding_scorer, load_encoder, word_scorer
from question_wording.study import study_pair, summarise

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"
SEED = 2026
QUESTIONS = 40
OTHER_PASSAGES = 500
CHECK_QUESTIONS = 5
ANSWER_BUDGET_SECONDS = 780


def save_json(name: str, content: dict) -> None:
    """Write a JSON file into the results folder."""
    text = json.dumps(content, indent=2, ensure_ascii=False)
    (RESULTS / name).write_text(text + "\n", encoding="utf-8")


def draw(summary: dict) -> None:
    """Draw the effect of each step with its bootstrap interval."""
    steps = {"search_step": "Search only", "model_step": "Model only", "both_steps": "Both"}
    panels = {"changed": "Share of changed answers", "token_f1": "Change in token F1"}
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for axis, (measure, title) in zip(axes, panels.items(), strict=True):
        for row, step in enumerate(steps):
            value = summary[step][measure]
            axis.plot([value["low"], value["high"]], [row, row], color="tab:blue")
            axis.plot(value["mean"], row, "o", color="tab:blue")
        axis.axvline(0, color="grey", linewidth=0.8)
        axis.set_title(title)
        axis.set_yticks(range(len(steps)), steps.values())
        axis.set_ylim(len(steps) - 0.5, -0.5)
    axes[0].set_ylabel("Rewrite given to")
    figure.supxlabel("Mean and 95 percent bootstrap interval", fontsize=9)
    figure.tight_layout()
    figure.savefig(RESULTS / "effects.png", dpi=150)


def main() -> None:
    started = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    parquet = ASSETS / "rajpurkar--squad_v2/squad_v2/validation-00000-of-00001.parquet"
    questions, passages = sample_questions(parquet, QUESTIONS, OTHER_PASSAGES, SEED)
    rejected_table = pd.read_csv(ROOT / "rejected_pairs.csv", dtype=str)
    rejected = set(rejected_table.itertuples(index=False, name=None))
    pairs = pd.DataFrame(
        [
            {
                "question_id": question.id,
                "style": style,
                "original": question.text,
                "rewrite": template.format(to_clause(question.text)),
                "accepted": (question.id, style) not in rejected,
            }
            for question in questions
            for style, template in STYLES.items()
        ]
    )
    pairs.to_csv(RESULTS / "pairs.csv", index=False)
    accepted = pairs[pairs["accepted"]]
    questions = [q for q in questions if q.id in set(accepted["question_id"])]

    encode = load_encoder(ASSETS / "sentence-transformers--all-MiniLM-L6-v2")
    scorers = {"bm25": word_scorer(passages), "embeddings": embedding_scorer(passages, encode)}
    model = LanguageModel(ASSETS / "Qwen--Qwen2.5-0.5B-Instruct")
    answer = lru_cache(maxsize=None)(model.answer)

    rows: list[dict] = []
    limit = len(questions)
    answering = time.perf_counter()
    for number, question in enumerate(questions):
        if number == CHECK_QUESTIONS:
            seconds = (time.perf_counter() - answering) / CHECK_QUESTIONS
            limit = min(limit, max(CHECK_QUESTIONS, int(ANSWER_BUDGET_SECONDS / seconds)))
            print(f"{seconds:.1f} s per question; using {limit} of {len(questions)} questions")
        if number >= limit:
            break
        for pair in accepted[accepted["question_id"] == question.id].itertuples():
            row = study_pair(question, pair.rewrite, passages, scorers, answer)
            rows.append({"style": pair.style, **row})

    # The control calls the model again instead of reusing remembered answers.
    control = [study_pair(q, q.text, passages, scorers, model.answer) for q in questions[:5]]
    first = {row["question_id"]: row["cells"]["original"]["answer"] for row in rows}
    changed = sum(
        any(cell["answer"] != first[row["question_id"]] for cell in row["cells"].values())
        for row in control
    )

    summary = {"all": summarise(rows, SEED)}
    for style in STYLES:
        if selected := [row for row in rows if row["style"] == style]:
            summary[style] = summarise(selected, SEED)
    settings = {
        "seed": SEED,
        "questions_planned": QUESTIONS,
        "questions_used": len(first),
        "pairs_used": len(rows),
        "pairs_rejected": len(pairs) - len(accepted),
        "sample_reduced_for_time": limit < len(questions),
        "passages": len(passages),
        "control_questions": len(control),
        "control_questions_with_changed_answer": changed,
    }
    save_json("results.json", {"settings": settings, "summary": summary})
    save_json("answers.json", {"pairs": rows})
    draw(summary["all"])
    processor = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
    environment = {
        "processor": processor[1] if processor else platform.machine(),
        "python": platform.python_version(),
        "distinct_answers_generated": answer.cache_info().misses,
        "total_seconds": round(time.perf_counter() - started, 1),
    }
    save_json("environment.json", environment)
    print(json.dumps({**settings, **environment, "summary": summary["all"]}, indent=2))


if __name__ == "__main__":
    main()
