import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

import wandb
import yaml

from common import DATA, REPORTS, ROOT, SEED, make_id, write_jsonl


def counts(rows):
    c = Counter(r["label"] for r in rows)
    return {"legitimate": c[0], "phishing": c[1], "total": len(rows)}


def write_atomic(path, rows):
    tmp = Path(str(path) + ".tmp")
    write_jsonl(tmp, rows)
    os.replace(tmp, path)


def write_json_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def shingles(text, k):
    w = text.lower().split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def near_dedup(rows, k, num_perm, threshold):
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept, conflicts = [], 0
    for i, r in enumerate(rows):
        m = MinHash(num_perm=num_perm, seed=SEED)
        for s in shingles(r["text"], k):
            m.update(s.encode("utf-8"))
        hits = lsh.query(m)
        if hits:
            conflicts += sum(rows[int(h)]["label"] != r["label"] for h in hits[:1])
            continue
        lsh.insert(str(i), m)
        kept.append(r)
    return kept, conflicts


def stratified_split(rows, fracs, rng):
    out = {"train": [], "val": [], "test": []}
    for label in (0, 1):
        part = [r for r in rows if r["label"] == label]
        rng.shuffle(part)
        n_tr, n_va = round(fracs["train"] * len(part)), round(fracs["val"] * len(part))
        out["train"] += part[:n_tr]
        out["val"] += part[n_tr:n_tr + n_va]
        out["test"] += part[n_tr + n_va:]
    for v in out.values():
        rng.shuffle(v)
    return out


def sample_gold(test, n, min_phish, rng, strict):
    pos = [r for r in test if r["label"] == 1]
    neg = [r for r in test if r["label"] == 0]
    if len(pos) < min_phish:
        msg = f"test pool has {len(pos)} phishing rows, need at least {min_phish}"
        if strict:
            sys.exit("ERROR: " + msg)
        print("WARNING (smoke):", msg)
    n = min(n, len(test))
    n_pos = min(len(pos), max(min_phish, round(n * len(pos) / max(1, len(test)))))
    n_neg = min(len(neg), n - n_pos)
    gold = rng.sample(pos, n_pos) + rng.sample(neg, n_neg)
    return sorted(r["id"] for r in gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    base = DATA / "smoke" if args.limit else DATA
    out_dir, gold_dir = base / "processed", base / "gold"
    stats_path = (REPORTS / "smoke" if args.limit else REPORTS) / "data_stats.json"
    paths = [out_dir / f"{s}.jsonl" for s in ("train", "val", "test")] + [gold_dir / "gold_ids.json", stats_path]
    if all(p.exists() for p in paths) and not args.force:
        print("outputs exist, skipping (use --force to redo)")
        return
    gj = gold_dir / "gold.json"
    if args.force and gj.exists() and json.loads(gj.read_text()).get("status") == "REVIEWED":
        sys.exit("ERROR: gold.json is REVIEWED; refusing to regenerate the split")
    if args.force and (gj.exists() or any((base / "synthetic").glob("*.jsonl"))):
        sys.exit(f"ERROR: --force refused: {gj} or {base / 'synthetic'}/*.jsonl exists, regenerating the split would make them stale")

    rng = random.Random(cfg["seed"])
    raw_path = ROOT / cfg["raw_path"]
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    revision = (ROOT / cfg["revision_path"]).read_text().strip()
    sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    raw = [{"text": r["text"].strip(), "label": int(r["label"])} for r in raw
           if isinstance(r.get("text"), str) and r.get("label") in (0, 1)]
    if args.limit:
        rng.shuffle(raw)
        raw = raw[:args.limit]
    stats = {"raw": counts(raw)}

    f = cfg["filter"]
    pat = re.compile(f["regex"])
    rows = [r for r in raw if len(r["text"]) >= f["min_chars"] and pat.search(r["text"])]
    stats["after_filter"] = counts(rows)

    seen, uniq = set(), []
    for r in rows:
        if r["text"] not in seen:
            seen.add(r["text"])
            uniq.append(r)
    stats["after_exact_dedup"] = counts(uniq)

    d = cfg["dedup"]
    rows, conflicts = near_dedup(uniq, d["shingle_words"], d["num_perm"], d["threshold"])
    for r in rows:
        r["id"] = make_id(r["text"])
    stats["after_near_dedup"] = counts(rows)
    stats["near_dup_label_conflicts"] = conflicts

    split = stratified_split(rows, cfg["split"], rng)
    for s, v in split.items():
        stats[s] = counts(v)
    gold_ids = sample_gold(split["test"], cfg["gold"]["n"], cfg["gold"]["min_phishing"], rng, strict=not args.limit)
    gold_set = set(gold_ids)
    stats["gold"] = counts([r for r in split["test"] if r["id"] in gold_set])
    stats["raw_revision"], stats["raw_sha256"] = revision, sha

    for s, v in split.items():
        write_atomic(out_dir / f"{s}.jsonl", [{"id": r["id"], "text": r["text"], "label": r["label"]} for r in v])
    write_json_atomic(gold_dir / "gold_ids.json", gold_ids)
    write_json_atomic(stats_path, stats)

    run = wandb.init(project="phishing-adapters", job_type="data_prep", config={**cfg, "limit": args.limit,
                     "raw_revision": revision, "raw_sha256": sha})
    for step, c in stats.items():
        if isinstance(c, dict):
            run.summary.update({f"{step}/{k}": v for k, v in c.items()})
    run.summary.update({"near_dup_label_conflicts": conflicts, "raw_revision": revision, "raw_sha256": sha})
    run.finish()
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
