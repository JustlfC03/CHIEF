# CHIEF scoring scripts · R3.6-core-20261209

This directory contains the two scoring scripts used for the revised retrieval and Chinese Corpus-BLEU analyses. The files are unchanged from the 9 December 2026 scoring package. References to an “attachment” in their headers refer to these two files.

## Run the checks

From this directory, run the following commands with Python 3.12. Both checks use synthetic text and require no model weights or clinical data.

```sh
python -m pip install numpy sacrebleu==2.6.0
python retrieval_eval.py
python corpus_bleu.py
```

## Score existing outputs

- [retrieval_eval.py](retrieval_eval.py) — Pass one reference report per query and its 200 saved candidate reports in rank order to `score_retrieval(references, ranked_reports)`. The function preserves the ranking and returns first-hit ranks and cohort metrics. Exact matching removes whitespace only. Approximate matching uses the normalization, equality, containment and 0.99 similarity rules in the script. A miss contributes zero to MRR@200.
- [corpus_bleu.py](corpus_bleu.py) — Pass predictions and references in the same case order to `score_reports(predictions, references)`, retaining empty predictions. The function returns a score on the 0–1 scale and the SacreBLEU signature. It uses Chinese tokenization, case-sensitive matching, exponential smoothing and effective order.

The scripts start from saved rankings or generated reports. Clinical records, saved outputs, model training, inference and group-level statistical tests are outside this directory.
