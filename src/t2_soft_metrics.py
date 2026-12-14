"""T2 field-F1 per field, strict and fuzzy, on gold. Fuzzy url/domain match: ignore spaces, scheme and a leading www (the dataset text is
tokenized, so references often contain "www . site . com"). Fuzzy cue match: after lowercasing and stripping punctuation, two cues match if one contains the
other or their word sets overlap at Jaccard >= 0.5. Sender fuzzy: match if one normalized sender contains the other. Matching is one-to-one, greedy.
usage: python src/t2_soft_metrics.py <dir with A_outputs.jsonl, B_outputs.jsonl, C_outputs.jsonl> [out.json]"""
import json
import re
import sys
from pathlib import Path

import numpy as np

import common

FIELDS = ("urls", "domains", "cues", "sender")


def words(s):
    return set(re.findall(r"\w+", s.lower()))


def squash(u):
    u = re.sub(r"\s+", "", u.lower())
    return re.sub(r"^(https?:/+)?(www\.)?", "", u).rstrip("/")


def url_match(a, b):
    return bool(a and b and squash(a) == squash(b))


def cue_match(a, b):
    a, b = " ".join(re.findall(r"\w+", a.lower())), " ".join(re.findall(r"\w+", b.lower()))
    wa, wb = set(a.split()), set(b.split())
    return bool(a and b and (a in b or b in a or len(wa & wb) / len(wa | wb) >= 0.5))


def counts(pred, ref, match):
    """one-to-one greedy matching, returns tp, fp, fn"""
    left, tp = list(ref), 0
    for p in pred:
        hit = next((r for r in left if match(p, r)), None)
        if hit is not None:
            left.remove(hit)
            tp += 1
    return tp, len(pred) - tp, len(left)


def score(pred, ref):
    """returns {field: {strict: (tp,fp,fn), fuzzy: (tp,fp,fn)}}"""
    pred = pred or {}
    eq = lambda a, b: a == b
    sets = {"urls": ({common.normalize_url(u) for u in pred.get("urls", [])}, {common.normalize_url(u) for u in ref.get("urls", [])}),
            "domains": ({common.normalize_domain(d) for d in pred.get("domains", [])}, {common.normalize_domain(d) for d in ref.get("domains", [])}),
            "cues": ({c.strip().lower() for c in pred.get("urgency_cues", [])}, {c.strip().lower() for c in ref.get("urgency_cues", [])})}
    out = {}
    for k, (p, r) in sets.items():
        out[k] = {"strict": counts(sorted(p), sorted(r), eq), "fuzzy": counts(sorted(p), sorted(r), cue_match if k == "cues" else url_match)}
    ps = [(pred.get("sender") or "").strip().lower()] if pred.get("sender") else []
    rs = [(ref.get("sender") or "").strip().lower()] if ref.get("sender") else []
    sub = lambda a, b: a in b or b in a
    out["sender"] = {"strict": counts(ps, rs, eq), "fuzzy": counts(ps, rs, sub)}
    return out


def f1(a):
    tp, fp, fn = a.sum(0)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def ci(arr, n_boot=1000):
    rng, n = np.random.default_rng(common.SEED), len(arr)
    vals = [f1(arr[rng.integers(0, n, n)]) for _ in range(n_boot)]
    return {"value": round(float(f1(arr)), 3), "ci_lo": round(float(np.percentile(vals, 2.5)), 3), "ci_hi": round(float(np.percentile(vals, 97.5)), 3), "n": n}


def main():
    d = Path(sys.argv[1])
    gold = {r["id"]: r for r in common.read_jsonl(common.DATA / "gold" / "gold.jsonl")}
    res = {}
    for s in "ABC":
        rows = [r for r in common.read_jsonl(d / f"{s}_outputs.jsonl") if r["id"] in gold and gold[r["id"]]["label"] == 1 and gold[r["id"]]["t2"]]
        sc = [score(r.get("oracle_t2"), gold[r["id"]]["t2"]) for r in rows]
        res[s] = {}
        for mode in ("strict", "fuzzy"):
            res[s][mode] = {"overall": ci(np.array([[sum(x[k][mode][i] for k in FIELDS) for i in range(3)] for x in sc], float))}
            for k in FIELDS:
                res[s][mode][k] = ci(np.array([x[k][mode] for x in sc], float))
    out = json.dumps(res, indent=1)
    print(out)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(out)


if __name__ == "__main__":
    main()
