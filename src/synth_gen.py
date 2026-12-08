import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import wandb
import yaml

from common import (DATA, LABELER_MODEL, REPORTS, ROOT, SEED, T2_SCHEMA, build_messages, parse_t2, parse_t3,
                    read_jsonl, write_jsonl)


class Generator:
    def __init__(self, cfg):
        self.cfg, self.llm = cfg, None

    def __call__(self, messages_list):
        if not messages_list:
            return []
        from vllm import LLM, SamplingParams
        if self.llm is None:
            c = self.cfg
            self.llm = LLM(model=LABELER_MODEL, tensor_parallel_size=c["tensor_parallel_size"], dtype=c.get("dtype", "auto"),
                           max_model_len=c["max_model_len"], gpu_memory_utilization=c["gpu_memory_utilization"],
                           enable_prefix_caching=True, seed=SEED)
        sp = SamplingParams(seed=SEED, **self.cfg["sampling"])
        outs = self.llm.chat(messages_list, sp, chat_template_kwargs={"enable_thinking": False})
        return [o.outputs[0].text for o in outs]


def write_atomic(path, rows):
    tmp = Path(str(path) + ".tmp")
    write_jsonl(tmp, rows)
    os.replace(tmp, path)


def write_json_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_partial(path):
    if not path.exists():
        return []
    rows, bad = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad = True
            break
    if bad:
        write_atomic(path, rows)
    return rows


def append(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def n_sentences(text):
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def load_gold_ids(base):
    p = base / "gold" / "gold_ids.json"
    if not p.exists():
        sys.exit(f"ERROR: {p} missing, run data_prep.py first")
    return set(json.loads(p.read_text()))


def save_prompts(base, cfg):
    d = base / "synthetic" / "prompts"
    d.mkdir(parents=True, exist_ok=True)
    for task, msgs in (("t2", build_messages("t2", "<EMAIL>")), ("t3", build_messages("t3", "<EMAIL>", None))):
        obj = {"task": task, "model": LABELER_MODEL, "messages": msgs, "sampling": cfg["sampling"],
               "chat_template_kwargs": {"enable_thinking": False}}
        write_json_atomic(d / f"{task}.json", obj)


def run_synth(cfg, gen, base, target, bs, gold_ids):
    syn = base / "synthetic"
    t2f, t3f = syn / "t2_train.jsonl", syn / "t3_train.jsonl"
    train = read_jsonl(base / "processed" / "train.jsonl")
    assert not gold_ids & {r["id"] for r in train}, "gold ids overlap train"
    cands = [r for r in train if r["label"] == 1]
    random.Random(SEED).shuffle(cands)
    stats_path = REPORTS / ("smoke" if base.name == "smoke" else "") / "synth_stats.json"
    if t2f.exists() and t3f.exists():
        old2, old3 = read_jsonl(t2f), read_jsonl(t3f)
        assert not gold_ids & ({r["id"] for r in old2} | {r["id"] for r in old3}), "gold ids overlap existing synthetic files"
        exhausted = stats_path.exists() and json.loads(stats_path.read_text()).get("consumed") == len(cands)
        if len(old3) >= target or exhausted:
            print("synthetic files complete, skipping")
            return {}

    p2, p3, sp = Path(str(t2f) + ".partial"), Path(str(t3f) + ".partial"), syn / "state.json.partial"
    t2rows = {r["id"]: r for r in read_partial(p2)}
    t3rows = {r["id"]: r for r in read_partial(p3)}
    st = json.loads(sp.read_text()) if sp.exists() else {"consumed": 0, "drop_parse": 0, "drop_ground": 0, "drop_t3": 0}
    if st["consumed"]:
        print(f"resuming: consumed={st['consumed']} t2={len(t2rows)} t3={len(t3rows)}")

    while len(t3rows) < target and st["consumed"] < len(cands):
        batch = cands[st["consumed"]:st["consumed"] + bs]
        outs = gen([build_messages("t2", r["text"]) for r in batch])
        good, new2 = [], []
        for r, o in zip(batch, outs):
            t2 = parse_t2(o)
            if t2 is None:
                st["drop_parse"] += 1
            elif not all(u in r["text"] for u in t2["urls"]):
                st["drop_ground"] += 1
            elif r["id"] in t2rows:
                good.append((r, t2rows[r["id"]]["t2"]))
            else:
                row = {"id": r["id"], "text": r["text"], "t2": t2}
                t2rows[r["id"]] = row
                new2.append(row)
                good.append((r, t2))
        append(p2, new2)
        todo = [(r, t2) for r, t2 in good if r["id"] not in t3rows]
        outs3 = gen([build_messages("t3", r["text"], t2) for r, t2 in todo])
        new3 = []
        for (r, t2), o in zip(todo, outs3):
            t3 = parse_t3(o)
            if t3 and cfg["t3"]["min_sentences"] <= n_sentences(t3) <= cfg["t3"]["max_sentences"]:
                row = {"id": r["id"], "text": r["text"], "t2": t2, "t3": t3}
                t3rows[r["id"]] = row
                new3.append(row)
            else:
                st["drop_t3"] += 1
        append(p3, new3)
        st["consumed"] += len(batch)
        write_json_atomic(sp, st)
        wandb.log({"consumed": st["consumed"], "t2_valid": len(t2rows), "t3_valid": len(t3rows)})
        print(f"consumed={st['consumed']} t2={len(t2rows)} t3={len(t3rows)}")

    if len(t3rows) < target:
        print(f"WARNING: candidates exhausted with {len(t3rows)} t3 rows (target {target})")
    final2, final3 = list(t2rows.values())[:target], list(t3rows.values())[:target]
    syn_ids = {r["id"] for r in final2} | {r["id"] for r in final3}
    assert not gold_ids & syn_ids, "gold ids overlap synthetic data"
    write_atomic(t2f, final2)
    write_atomic(t3f, final3)
    n = max(1, st["consumed"])
    stats = {"target": target, "n_candidates": len(cands), "consumed": st["consumed"], "t2_rows": len(final2), "t3_rows": len(final3),
             "drop_parse": st["drop_parse"], "drop_ground": st["drop_ground"], "drop_t3": st["drop_t3"],
             "t2_drop_rate": (st["drop_parse"] + st["drop_ground"]) / n,
             "t3_drop_rate": st["drop_t3"] / max(1, len(t2rows))}
    write_json_atomic(stats_path, stats)
    for p in (p2, p3, sp):
        p.unlink(missing_ok=True)
    return stats


def run_gold(cfg, gen, base, limit):
    gdir = base / "gold"
    gj, gl = gdir / "gold.json", gdir / "gold.jsonl"
    if gj.exists() and json.loads(gj.read_text()).get("status") == "REVIEWED":
        sys.exit("ABORT: gold.json status is REVIEWED, not touching gold files")
    if gj.exists() and gl.exists():
        print("gold pre-labels exist, skipping (they may hold human edits)")
        return {}
    ids = sorted(load_gold_ids(base))
    test = {r["id"]: r for r in read_jsonl(base / "processed" / "test.jsonl")}
    rows = [test[i] for i in ids]
    if limit:
        rows = rows[:limit]
    phish = [r for r in rows if r["label"] == 1]
    t2s = [parse_t2(o) for o in gen([build_messages("t2", r["text"]) for r in phish])]
    t3s = [parse_t3(o) for o in gen([build_messages("t3", r["text"], t2) for r, t2 in zip(phish, t2s)])]
    lab = {r["id"]: (t2, t3) for r, t2, t3 in zip(phish, t2s, t3s)}
    out = [{"id": r["id"], "text": r["text"], "label": r["label"], "t2": lab.get(r["id"], (None, None))[0],
            "t3": lab.get(r["id"], (None, None))[1], "prelabel_model": LABELER_MODEL} for r in rows]
    write_atomic(gl, out)
    write_json_atomic(gj, {"status": "NEEDS_HUMAN_REVIEW", "n": len(out), "n_phishing": len(phish),
                           "prelabel_model": LABELER_MODEL})
    return {"gold_n": len(out), "gold_phishing": len(phish), "gold_t2_null": sum(t is None for t in t2s),
            "gold_t3_null": sum(t is None for t in t3s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synth.yaml")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    assert json.loads((ROOT / cfg["schema_path"]).read_text()) == T2_SCHEMA, "schema file differs from common.T2_SCHEMA"
    base = DATA / "smoke" if args.limit else DATA
    target = args.limit or cfg["target"]
    bs = min(cfg["batch_size"], target)
    gold_ids = load_gold_ids(base)

    run = wandb.init(project="phishing-adapters", job_type="synth_gen", config={**cfg, "limit": args.limit,
                     "labeler_model": LABELER_MODEL})
    gen = Generator(cfg)
    save_prompts(base, cfg)
    stats = run_synth(cfg, gen, base, target, bs, gold_ids)
    stats.update(run_gold(cfg, gen, base, args.limit))
    run.summary.update(stats)
    run.finish()
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
