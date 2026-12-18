"""CHIEF R3.6: Chinese corpus-level BLEU. Review extract: 2026-12-09.

Python 3.12. Install: python -m pip install sacrebleu==2.6.0
Run the invented-text check: python corpus_bleu.py
API: score_reports(predictions, references) -> (score_0_to_1, signature).
Supply two aligned lists of strings, one prediction and reference per examination.
Keep empty predictions. Select the appropriate paired/common case set BEFORE
calling the function; never silently mix different case sets or drop empties.

Corpus BLEU uses accumulated clipped n-gram counts and corpus lengths, not the
mean of sentence scores. clean() is copied verbatim from compute_medical.py.
The official BLEU call below uses that script's fixed configuration.
corpus_bleu_from_counts() is the archived lightweight aggregate calculation.
The self-test compares it with the official corpus_score on invented text.

Original study: 5,000 group bootstraps and 99,999 group permutations; aggregate
counts/lengths recomputed on each draw. This attachment supplies the scoring
core; existing grouped inference and the 109-score audit are described in the
response and are not rerun by this example.
"""
import math
import re
import sacrebleu
from sacrebleu.metrics import BLEU

# compute_medical.py SHA-256: 907e1de40952e1cbd5eee82bebac46804b4ff16d6480fe79b3357e9171164c6f
# reproduce_corpus_bleu_aggregates.py SHA-256: 940698c7522d6f876d7c660d769a105ece6aaf9b7360ea79c9e3134a29f7b302

def clean(s):
    s=str(s or '').replace('\u3000',' ').replace('\xa0',' ')
    s=re.sub(r'[ \t]+',' ',s)
    return re.sub(r'\s*\n+\s*',' ',s).strip()

def corpus_bleu_from_counts(stats):
    sys_len,ref_len,*rest=map(int,stats)
    counts,totals=rest[:4],rest[4:]
    if sys_len==0 or not any(counts):return 0.0
    smooth=1.0;logs=[]
    for correct,total in zip(counts,totals):
        if total==0:break
        if correct==0:
            smooth*=2
            precision=1/(smooth*total)
        else:precision=correct/total
        logs.append(math.log(precision))
    if not logs:return 0.0
    brevity_penalty=math.exp(min(0.,1-ref_len/sys_len))
    return brevity_penalty*math.exp(sum(logs)/len(logs))

def make_metric():
    if sacrebleu.__version__ != "2.6.0":
        raise RuntimeError("Use the study version: sacrebleu==2.6.0")
    return BLEU(tokenize="zh", smooth_method="exp", effective_order=True,
                max_ngram_order=4, lowercase=False)


def score_reports(predictions, references):
    if not predictions or len(predictions) != len(references):
        raise ValueError("Supply equally sized, nonempty aligned report lists")
    if any(not isinstance(s, str) for s in list(predictions) + list(references)):
        raise TypeError("Use strings, including an empty string for an empty output")
    metric = make_metric()
    result = metric.corpus_score([clean(s) for s in predictions],
                                [[clean(s) for s in references]])
    return result.score / 100, str(metric.get_signature())


def self_test():
    cases = [
        (["甲乙丙丁。", "戊己庚辛。"], ["甲乙丙丁。", "戊己庚辛。"]),
        (["甲乙丙丁。", ""], ["甲乙丙丁。", "戊己庚辛。"]),
        (["甲乙。", "甲乙丙丁戊己庚辛。"], ["甲乙丙丁。", "甲乙丙丁。"]),
        (["春夏秋冬"], ["甲乙丙丁"]),
        (["", ""], ["甲乙丙丁。", "戊己庚辛。"]),
    ]
    for predictions, references in cases:
        score, signature = score_reports(predictions, references)
        metric = make_metric()
        total = [0] * 10
        for prediction, reference in zip(predictions, references):
            item = metric.sentence_score(clean(prediction), [clean(reference)])
            stats = [item.sys_len, item.ref_len, *item.counts, *item.totals]
            total = [a+b for a, b in zip(total, stats)]
        assert math.isclose(score, corpus_bleu_from_counts(total), abs_tol=1e-12)
    identical, signature = score_reports(*cases[0])
    assert math.isclose(identical, 1.0)
    # A zero output is retained, rather than removed from the corpus.
    assert score_reports(*cases[1])[0] < identical
    assert score_reports(*cases[-1])[0] == 0.0
    print("PASS: 5 corpus-score/count-aggregation checks, including empty outputs")
    print("Identical toy reports: 1.0; " + signature)


if __name__ == "__main__":
    self_test()
