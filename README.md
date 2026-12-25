# Question Wording Retrieval Study

**Question:** If a question is reworded without changing its meaning, does a system that searches
passages and then answers with a language model still give the same answer? If not, which step causes it?

## Results
| Reworded question given to | Changed answers (interval) | Exact match | Token F1 | Change in F1 (interval) |
|---|---|---|---|---|
| Neither (original) | 0% (reference) | 55.0% | 0.64 | reference |
| Search only | 12.5% (3.8 to 22.5) | 51.3% | 0.60 | -0.04 (-0.11 to 0.01) |
| Language model only | 17.5% (7.5 to 30.0) | 55.0% | 0.65 | 0.00 (-0.06 to 0.07) |
| Both | 23.8% (12.5 to 36.3) | 52.5% | 0.63 | -0.01 (-0.08 to 0.06) |

40 questions, two rewrites each, 540 passages. Intervals are 95 percent bootstrap intervals over questions.

![Effect of rewording each step](results/effects.png)

- Rewording both steps changed about one answer in four. Some changes are only a longer or shorter phrasing.
- Both steps contribute. The model step changed more answers, but the intervals overlap, so no ranking is shown.
- No clear loss of quality was found: every interval for the change in F1 includes zero.
- The joint effect is 6.3 points below the sum of the two (1.3 to 13.8), partly as an answer counts only once.
- Embedding search kept 90% of the top five passages and BM25 70%. NDCG fell by 0.03 for BM25 (0.01 to 0.06);
  for embeddings the fall of 0.01 is not distinguishable from zero.

## How it works
1. Sample 40 answerable questions; search among their passages and 500 others.
2. Reword each by fixed rules: "Could you tell me ..." and "I would like to know ...".
3. Search with BM25 (word matching, the baseline) and with sentence embeddings. Compare the top five
   passages and NDCG, which is 1 if the source passage is first.
4. Give the top three embedding results to the language model in the four cells of the table. An answer
   counts as changed if it differs after removing case, punctuation and articles.

## Reproduce
Python 3.12 on a CPU; only the installation and the download need a network. The reported run took
5.4 minutes on an Intel Core i5-11600K. Full data: `results/`.
```
pip install -e ".[dev]" && sh download_assets.sh
pytest && python run.py
```
- Qwen/Qwen2.5-0.5B-Instruct, `7ae557604adf67be50417f59c2c2f167def9a775`
- sentence-transformers/all-MiniLM-L6-v2, `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- rajpurkar/squad_v2 (validation), `3ffb306f725f7d2ce8394bc1873b24868140c412`

## Limits
- One small language model, one dataset, two rewrite styles and a small sample, so the intervals are wide.
- Only questions that need no verb change are used, such as "Who wrote ...?"; none with "did".
- No manual check of the pairs is recorded and none was rejected. To leave one out, list it from
  `results/pairs.csv` in `rejected_pairs.csv`. One source question is itself ungrammatical ("What pope as ...").
- On a slow machine the sample is reduced and `results/results.json` records it; this did not happen here.
- Code: MIT. The questions, passages and answers from SQuAD 2.0 in `results/` are licensed CC BY-SA 4.0.
