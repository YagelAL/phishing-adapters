"""T1 sanity checks on the same 200 val rows as the benchmark: is F1 0.97 real skill or a dataset shortcut? CPU only."""
import re

import numpy as np
from datasketch import MinHash, MinHashLSH
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

import common

train = common.read_jsonl(common.DATA / "processed" / "train.jsonl")
val = common.read_jsonl(common.DATA / "processed" / "val.jsonl")[:200]
y_tr = np.array([r["label"] for r in train])
y_va = np.array([r["label"] for r in val])


def fit_eval(name, x_tr, x_va):
    clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(x_tr, y_tr)
    print(f"{name}: val F1 {f1_score(y_va, clf.predict(x_va)):.3f}")


# 1. plain bag-of-words baseline: if this also reaches ~0.95, the task is easy on this data
vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2), max_features=50000)
fit_eval("tfidf + logreg", vec.fit_transform([r["text"] for r in train]), vec.transform([r["text"] for r in val]))


# 2. style only, no words: a high score means the label is readable from format (source bias)
def style(t):
    n = max(1, len(t))
    return [np.log1p(len(t)), t.count("\n") / n, sum(c.isupper() for c in t) / n, np.log1p(len(re.findall(r"https?://", t))),
            float(bool(re.search(r"<[a-z]+[^>]*>", t, re.I))), np.log1p(t.count("@")), sum(not c.isascii() for c in t) / n,
            float(bool(re.match(r"(?i)(subject|re:|fw)", t)))]


sc = StandardScaler().fit([style(r["text"]) for r in train])
fit_eval("style features only", sc.transform([style(r["text"]) for r in train]), sc.transform([style(r["text"]) for r in val]))


# 3. near duplicates across splits below the dedup threshold (0.8)
def minhash(t):
    m = MinHash(num_perm=128, seed=common.SEED)
    w = t.lower().split()
    for s in {" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4))}:
        m.update(s.encode("utf-8"))
    return m


lsh = MinHashLSH(threshold=0.5, num_perm=128)
for i, r in enumerate(train):
    lsh.insert(str(i), minhash(r["text"]))
hits = [r for r in val if lsh.query(minhash(r["text"]))]
print(f"val rows with a train neighbor at Jaccard >= 0.5: {len(hits)}/{len(val)} "
      f"(phishing {sum(r['label'] for r in hits)})")
