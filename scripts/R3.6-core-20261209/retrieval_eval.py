"""CHIEF R3.6: saved-ranking retrieval scoring. Review extract: 2026-12-09.

Python 3.12; dependency: numpy. Run: python retrieval_eval.py
The built-in example uses invented text; no data files or model weights needed.

API: score_retrieval(references, ranked_reports)
references: one reference string per CT query.
ranked_reports: one list of the saved 200 candidate reports per query, in rank order.
CT is the image query; its paired report is the scoring reference. The cohort's
full report library includes paired and repeated records. This script preserves
the saved image-to-text ranking; it does not re-encode images or re-rank outputs.
Ranking upstream uses normalized image/text features and image @ text.T.

Table 14: whitespace-only exact matching; Tables 4/5: common 0.99 matching.
First hit only; misses contribute zero. No candidate deduplication or self removal.
The original matcher also assigns level 1 at 0.92; ONLY level 2 (0.99 or the
equality/containment branches) is used here, exactly as in the final analysis.

This two-file attachment extracts the scoring core, not training/inference or
the full grouped statistical drivers. Original settings: 5,000 group bootstraps,
49,999 group permutations; BH families 168 (exact) and 312 (approximate).
Source functions below are copied verbatim (cache decorators omitted).
"""
from difflib import SequenceMatcher
import re
import numpy as np

# prepare_b9.py SHA-256: eb6dc78ac0695fc4a04b7452d692c57a5767ccb32f206612d6d540e409704272
# score_b9.py SHA-256: ab8904f4d57748c83be0236caa8ea46158de28eb3c0da907815fb6efceeb16cb
KS=[1,5,10,50,100,200]
METRICS=[f'Hit@{k}' for k in KS]+['MRR@200']+[f'FirstHitDiscount@{k}' for k in KS]
SPACE=re.compile(r'[ \t\r\n\u3000]+')
STRIP=re.compile(r'''[`~!@#$%^&*()_\-+=\[\]{}\\|;:'",<>/?，。；：、“”‘’！￥…（）【】《》？·]+''')

def norm(s):
    # Only whitespace differences removed; no punctuation or negation changes.
    return re.sub(r'\s+','',str(s or ''))

def legacy_norm(s):
    s=SPACE.sub(' ',s.strip().replace('\u3000',' ')).strip()
    s=s.replace('；',';').replace('，',',').replace('。','.').replace('：',':')
    return SPACE.sub(' ',STRIP.sub('',s)).strip()

def match_level(a,b):
    if not a or not b:return 0,'none'
    if a==b:return 2,'normalized_exact'
    if len(a)>=8 and (a in b or b in a):return 2,'contains'
    # Both quick ratios are proven upper bounds on SequenceMatcher.ratio.
    m=SequenceMatcher(None,a,b)
    if m.real_quick_ratio()<.92 or m.quick_ratio()<.92:return 0,'none'
    r=m.ratio()
    return (2,'ratio') if r>=.99 else (1,'ratio') if r>=.92 else (0,'none')

def metrics_from_ranks(r):
    r=np.asarray(r,dtype=float);safe=np.where(r>0,r,1)
    return np.column_stack([(r>0)&(r<=k) for k in KS]+[np.where(r>0,1/safe,0)]+[np.where((r>0)&(r<=k),1/np.log2(safe+1),0) for k in KS]).astype(float)

def score_retrieval(references, ranked_reports):
    """Return both first-hit vectors and cohort-level metrics on the 0-1 scale."""
    if not references or len(references) != len(ranked_reports):
        raise ValueError("Supply equally sized, nonempty aligned query lists")
    exact_ranks, approximate_ranks = [], []
    for reference, reports in zip(references, ranked_reports):
        if isinstance(reports, str) or len(reports) != 200:
            raise ValueError("Each query must have exactly 200 saved candidates")
        if not isinstance(reference, str) or any(not isinstance(s, str) for s in reports):
            raise TypeError("References and candidates must be strings")
        candidates = [s.strip() for s in reports]
        exact, normalized = norm(reference), legacy_norm(reference)
        exact_ranks.append(next((i for i, s in enumerate(candidates, 1)
                                 if exact and norm(s) == exact), 0))
        approximate_ranks.append(next((i for i, s in enumerate(candidates, 1)
                                       if match_level(normalized, legacy_norm(s))[0] >= 2), 0))
    return {
        "n_queries": len(references),
        "exact_ranks": exact_ranks,
        "approximate_ranks": approximate_ranks,
        "exact": dict(zip(METRICS, metrics_from_ranks(exact_ranks).mean(axis=0).tolist())),
        "approximate": dict(zip(METRICS, metrics_from_ranks(approximate_ranks).mean(axis=0).tolist())),
    }


def self_test():
    refs = ["甲乙丙丁。", "戊己庚辛。", "春夏秋冬。"]
    candidates = [[refs[0], refs[0]], [refs[0], "戊 己庚辛。"], [refs[0], refs[1]]]
    candidates = [row + ["无匹配候选"] * (200-len(row)) for row in candidates]
    result = score_retrieval(refs, candidates)
    assert result["exact_ranks"] == [1, 2, 0]
    assert np.isclose(result["exact"]["Hit@1"], 1/3)
    assert np.isclose(result["exact"]["Hit@200"], 2/3)
    assert np.isclose(result["exact"]["MRR@200"], 0.5)
    assert norm("甲乙丙丁，") != norm("甲乙丙丁！")
    assert match_level(legacy_norm("甲乙丙丁，"), legacy_norm("甲乙丙丁！"))[0] == 2
    assert match_level("abcdefghij" * 10, "abcdefghij" * 9 + "abcdefghix") == (2, "ratio")
    assert match_level("这是长度超过八个字的参考文本", "参考文本") == (2, "contains")
    assert match_level("", "文字") == (0, "none")
    last = score_retrieval([refs[0]], [["无匹配候选"] * 199 + [refs[0]]])
    assert last["exact_ranks"] == [200] and last["exact"]["Hit@100"] == 0
    assert last["exact"]["Hit@200"] == 1
    print("PASS: exact ranks [1, 2, 0]; Hit@1=1/3; Hit@200=2/3; MRR@200=0.5")
    print("PASS: repeated-hit, rank-200, punctuation, containment and 0.99 ratio checks")


if __name__ == "__main__":
    self_test()
