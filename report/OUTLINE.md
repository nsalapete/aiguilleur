# Report outline

The report itself (5 to 10 pages, `report.pdf` at the root) is written by the
authors. This file maps each required section to the material in the repository.

| Section | Material | To write |
|---|---|---|
| Abstract (150-200 words) | | Problem, method, main figure, main limit |
| Introduction | README overview | Motivation, research questions |
| Related work (10+ papers) | README references as a start | Read each paper, position this work |
| Methodology | `src/preprocessing.py`, `models/`, `configs/config.yaml` | Tasks, splits, routers, loss, threshold tuning |
| Experiments | `results/metrics.json`, `notebooks/analysis.ipynb` | Baselines, ablations, intervals, McNemar tests |
| Error analysis (2+ pages) | `results/routing_errors.csv` | Label 100+ rows by hand in `manual_category`, then count and discuss |
| Discussion | README limitations | Validity of synthetic prompts, cost proxy, ethics |
| Conclusion | README future work | |

## Questions to be able to answer

1. Why predict success per tier instead of directly predicting a tier?
2. What does the threshold trade, and why is it tuned on validation data only?
3. Why is McNemar's test suited to comparing two routers on the same prompts?
4. What differs between the `test` and `ood` splits, and what does the gap show?
5. Why can no fallback happen once part of an answer has been streamed?
6. Why does the cache key contain the client name?
