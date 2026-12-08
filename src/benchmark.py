"""Benchmark systems A (base), B (base + adapters via router), C (gpt-oss) on val / test / gold."""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import yaml

import common

SYSTEMS = ("A", "B", "C")


# ----------------------------------------------------------------------------- data and gates
def load_split(split):
    if split == "gold":
        gate_gold()
        return common.read_jsonl(common.DATA / "gold" / "gold.jsonl")
    return common.read_jsonl(common.DATA / "processed" / f"{split}.jsonl")


def gate_gold():
    path = common.DATA / "gold" / "gold.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError):
        status = None
    if status != "REVIEWED":
        sys.exit(f"Refusing to run on gold: {path} status is {status!r}, must be 'REVIEWED' (only the user sets it).")


# ----------------------------------------------------------------------------- model calls
def chat(base_url, model, messages, max_tokens, timeout, extra=None):
    body = {"model": model, "messages": messages, "temperature": 0, "seed": common.SEED, "max_tokens": max_tokens}
    body.update(extra or {})
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read())
    return out["choices"][0]["message"].get("content") or ""


def make_system(name, cfg):
    url, timeout = cfg["base_urls"][name], cfg["request_timeout_s"]
    if name == "B":
        models = dict(cfg["adapter_models"])
    else:
        models = dict.fromkeys(("t1", "t2", "t3"), common.BASE_MODEL if name == "A" else common.SYSTEM_C_MODEL)
    extra = {"chat_template_kwargs": {"reasoning_effort": cfg["reasoning_effort"]}} if name == "C" else None
    mt = cfg["max_tokens"][name]
    b_url = url.rstrip("/")
    if b_url.endswith("/v1"):
        b_url = b_url[:-3].rstrip("/")

    def call(task, text, t2=None):
        return chat(url, models[task], common.build_messages(task, text, t2), mt[task], timeout, extra)

    def get_t2(text):
        for _ in range(2):
            t2 = common.parse_t2(call("t2", text))
            if t2 is not None:
                return t2
        return None

    def pipeline(text):
        if name == "B":
            from router import run_email
            res = run_email(b_url, models, text, {"max_tokens": mt, "timeout": timeout})
            res["t1"] = res["t1_label"]
            return res
        t0 = time.perf_counter()
        out = {"t1": None, "t1_conf": None, "t2": None, "t2_valid": False, "t3": None}
        out["t1"] = common.parse_t1(call("t1", text))
        out["latency_t1"] = time.perf_counter() - t0
        if out["t1"] == "phishing":
            t1 = time.perf_counter()
            out["t2"] = get_t2(text)
            out["t2_valid"] = out["t2"] is not None
            out["latency_t2"] = time.perf_counter() - t1
            t2 = time.perf_counter()
            out["t3"] = common.parse_t3(call("t3", text, out["t2"]))
            out["latency_t3"] = time.perf_counter() - t2
        out["latency_total"] = time.perf_counter() - t0
        return out

    return pipeline, get_t2


def run_system(name, cfg, rows, out_path):
    from router import read_jsonl_tolerant
    done = {r["id"] for r in read_jsonl_tolerant(out_path)} if out_path.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"[{name}] {len(done)} done, {len(todo)} to run", flush=True)
    failed = []
    if not todo:
        return failed
    pipeline, get_t2 = make_system(name, cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo):
            rec = {"id": r["id"], "label": r["label"]}
            try:
                t0 = time.perf_counter()
                res = pipeline(r["text"])
                rec.update(res)
                rec["latency_s"] = time.perf_counter() - t0
                if r["label"] == 1:
                    t0 = time.perf_counter()
                    rec["oracle_t2"] = get_t2(r["text"])
                    rec["oracle_t2_valid"] = rec["oracle_t2"] is not None
                    rec["oracle_latency_s"] = time.perf_counter() - t0
            except Exception as e:
                err = f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else f"{type(e).__name__}: {e}"[:200]
                rec = {"id": r["id"], "label": r["label"], "t1": None, "t2": None, "t2_valid": False, "t3": None,
                       "error": err, "latency_s": None}
                failed.append(rec)
                print(f"[{name}] {r['id']} failed, not saved (rerun retries it): {err}", flush=True)
            else:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if (i + 1) % 50 == 0:
                print(f"[{name}] {i + 1}/{len(todo)}", flush=True)
    return failed


# ----------------------------------------------------------------------------- judge
def parse_judge(output):
    s, e = output.find("{"), output.rfind("}")
    try:
        obj = json.loads(output[s:e + 1])
        score = int(obj["score"])
    except (ValueError, KeyError, TypeError):
        return None
    return {"score": score, "reason": str(obj.get("reason", ""))[:300]} if 1 <= score <= 5 else None


def judge_system(name, cfg, texts, out_path):
    rows = common.read_jsonl(out_path)
    todo = [r for r in rows if r.get("t3") and "judge" not in r and r["id"] in texts]
    print(f"[{name}] judging {len(todo)} summaries", flush=True)
    for i, r in enumerate(todo):
        user = (f"Email:\n{common.truncate_email(texts[r['id']])}\n\n"
                f"Indicators (JSON):\n{json.dumps(r.get('t2') or {}, ensure_ascii=False)}\n\nSummary:\n{r['t3']}")
        msgs = [{"role": "system", "content": cfg["judge_rubric"]}, {"role": "user", "content": user}]
        res = None
        for _ in range(2):
            try:
                res = parse_judge(chat(cfg["base_urls"]["judge"], common.JUDGE_MODEL, msgs, 200, cfg["request_timeout_s"]))
            except urllib.error.HTTPError:
                res = None
            if res:
                break
        r["judge"] = res or {"score": None, "reason": "parse_failure"}
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            tmp = out_path.with_suffix(".tmp")
            common.write_jsonl(tmp, rows)
            os.replace(tmp, out_path)


# ----------------------------------------------------------------------------- metrics
def boot(stat, data, n_boot):
    """Percentile bootstrap CI of stat(data) over rows of data. Returns dict with value, ci_lo, ci_hi, n."""
    data = np.asarray(data, dtype=float)
    n = len(data)
    if n == 0:
        return {"value": None, "ci_lo": None, "ci_hi": None, "n": 0}
    rng = np.random.default_rng(common.SEED)
    vals = [stat(data[rng.integers(0, n, n)]) for _ in range(n_boot)]
    return {"value": float(stat(data)), "ci_lo": float(np.percentile(vals, 2.5)),
            "ci_hi": float(np.percentile(vals, 97.5)), "n": n}


def mean_ci(values, n_boot):
    if len(values) == 0:
        return {"value": None, "ci_lo": None, "ci_hi": None, "n": 0}
    m, lo, hi, n = common.bootstrap_ci(values, n_boot=n_boot)
    return {"value": m, "ci_lo": lo, "ci_hi": hi, "n": n}


def _div(a, b):
    return float(a / b) if b else 0.0


def t1_metrics(rows, n_boot):
    # unparseable counts as wrong: it is mapped to the opposite of the true label
    y = np.array([r["label"] for r in rows])
    pred = np.array([{"phishing": 1, "legitimate": 0}.get(r.get("t1"), 1 - r["label"]) for r in rows])
    d = np.stack([y, pred], axis=1)
    prec = lambda a: _div(((a[:, 0] == 1) & (a[:, 1] == 1)).sum(), (a[:, 1] == 1).sum())
    rec = lambda a: _div(((a[:, 0] == 1) & (a[:, 1] == 1)).sum(), (a[:, 0] == 1).sum())
    f1 = lambda a: _div(2 * prec(a) * rec(a), prec(a) + rec(a))
    out = {"accuracy": mean_ci((y == pred).astype(float), n_boot), "precision": boot(prec, d, n_boot),
           "recall": boot(rec, d, n_boot), "f1": boot(f1, d, n_boot),
           "unparseable_rate": mean_ci([float(r.get("t1") is None) for r in rows], n_boot)}
    out["suspiciously_high"] = any((out[k]["value"] or 0) > 0.99 for k in ("accuracy", "precision", "recall", "f1"))
    return out


def norm_t2(t2):
    t2 = t2 or {}
    return {"sender": (t2.get("sender") or "").strip().lower() or None,
            "urls": {common.normalize_url(u) for u in t2.get("urls", [])},
            "domains": {common.normalize_domain(d) for d in t2.get("domains", [])},
            "cues": {c.strip().lower() for c in t2.get("urgency_cues", [])}}


def t2_score(pred, ref):
    p, r = norm_t2(pred), norm_t2(ref)
    tp = fp = fn = 0
    for k in ("urls", "domains", "cues"):
        tp, fp, fn = tp + len(p[k] & r[k]), fp + len(p[k] - r[k]), fn + len(r[k] - p[k])
    if p["sender"] and p["sender"] == r["sender"]:
        tp += 1
    else:
        fp, fn = fp + bool(p["sender"]), fn + bool(r["sender"])
    return [float(pred is not None and p == r), tp, fp, fn, float(p["sender"] == r["sender"])]


def t2_block(pairs, n_boot):
    """pairs: list of (pred t2 or None, reference t2)."""
    if not pairs:
        return {"n": 0}
    d = np.array([t2_score(p, r) for p, r in pairs])

    def f1(a):
        tp, fp, fn = a[:, 1].sum(), a[:, 2].sum(), a[:, 3].sum()
        return _div(2 * tp, 2 * tp + fp + fn)

    return {"n": len(pairs), "exact_match": mean_ci(d[:, 0], n_boot), "field_f1": boot(f1, d, n_boot),
            "sender_exact": mean_ci(d[:, 4], n_boot)}


def t2_metrics(rows, split, n_boot, gold_rows):
    pos = [r for r in rows if r["label"] == 1]
    pred_pos = [r for r in rows if r.get("t1") == "phishing"]
    out = {"oracle_valid_rate": mean_ci([float(r.get("oracle_t2_valid", False)) for r in pos], n_boot),
           "e2e_valid_rate": mean_ci([float(r.get("t2_valid", False)) for r in pred_pos], n_boot)}
    if split == "gold":
        ref = {g["id"]: g["t2"] for g in gold_rows}
        out["oracle"] = t2_block([(r.get("oracle_t2"), ref[r["id"]]) for r in pos if ref.get(r["id"])], n_boot)
        scored = [r for r in pred_pos if ref.get(r["id"])]
        out["end_to_end"] = t2_block([(r.get("t2"), ref[r["id"]]) for r in scored], n_boot)
        out["end_to_end"]["n_pred_phishing_without_reference"] = len(pred_pos) - len(scored)
    else:
        out["note"] = "no T2 reference on this split, only parse validity"
    return out


def count_sentences(s):
    return len([x for x in re.split(r"(?<=[.!?])\s+", s.strip()) if x])


def t3_metrics(rows, judged, n_boot):
    t3 = [r["t3"] for r in rows if r.get("t3")]
    out = {"n_pred_phishing": sum(r.get("t1") == "phishing" for r in rows), "n_t3": len(t3),
           "valid_2_3_sentences_rate": mean_ci([float(2 <= count_sentences(s) <= 3) for s in t3], n_boot)}
    if judged:
        scores = [r["judge"]["score"] for r in rows if r.get("judge") and r["judge"]["score"] is not None]
        out["judge_score"] = mean_ci(scores, n_boot)
        out["judge_parse_failures"] = sum(1 for r in rows if r.get("judge") and r["judge"]["score"] is None)
    else:
        out["note"] = "judge not run on this split"
    return out


def latency_metrics(rows, n_boot):
    lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    d = np.array(lat)
    return {"p50_s": boot(lambda a: np.percentile(a, 50), d, n_boot), "p95_s": boot(lambda a: np.percentile(a, 95), d, n_boot),
            "mean_s": mean_ci(lat, n_boot), "mode": "single-stream sequential, end to end per email"}


def cost_metrics(name, lat, cfg):
    c = cfg["cost"][name]
    hours = (lat["mean_s"]["value"] or 0) * 1000 / 3600 * c["gpus"]
    return {"gpu_hours_per_1000": hours, "cost_per_1000_usd": hours * c["gpu_hourly_usd"], "gpus": c["gpus"],
            "gpu_hourly_usd": c["gpu_hourly_usd"], "rate_source": c["rate_source"], "gpu_type": c["gpu_type"],
            "note": "modeled, not billed"}


# ----------------------------------------------------------------------------- main
def flatten(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flatten(v, f"{prefix}{k}/")
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield prefix + k, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--split", choices=["val", "test", "gold"])
    ap.add_argument("--systems")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    split = args.split or cfg["split"]
    systems = args.systems.split(",") if args.systems else cfg["systems"]
    bad = [s for s in systems if s not in SYSTEMS]
    if bad:
        sys.exit(f"unknown systems {bad}, choose from {SYSTEMS}")

    rows = load_split(split)
    if args.limit:
        rows = rows[:args.limit]
    ids = {r["id"] for r in rows}
    texts = {r["id"]: r["text"] for r in rows}
    out_dir = common.REPORTS / split
    n_boot = cfg["n_boot"]

    import wandb
    run = wandb.init(project=cfg["wandb_project"], config={**cfg, "split": split, "systems": systems, "limit": args.limit,
                                                           "n_emails": len(rows)})

    failed = {s: run_system(s, cfg, rows, out_dir / f"{s}_outputs.jsonl") for s in systems}
    judged = split in cfg["judge_splits"]
    if judged:
        for s in systems:
            judge_system(s, cfg, texts, out_dir / f"{s}_outputs.jsonl")

    summary = {"split": split, "limit": args.limit, "n_emails": len(rows), "systems": {}}
    for s in systems:
        res = [r for r in common.read_jsonl(out_dir / f"{s}_outputs.jsonl") if r["id"] in ids] + failed[s]
        lat = latency_metrics(res, n_boot)
        m = {"t1": t1_metrics(res, n_boot), "t2": t2_metrics(res, split, n_boot, rows), "t3": t3_metrics(res, judged, n_boot),
             "latency": lat, "cost": cost_metrics(s, lat, cfg)}
        for task, block in m.items():
            (out_dir / f"{s}_{task}.json").write_text(json.dumps(block, indent=2), encoding="utf-8")
        if m["t1"]["suspiciously_high"]:
            print(f"WARNING: system {s} T1 metric > 0.99 on {split}, suspiciously high, check for leakage/duplicates")
        summary["systems"][s] = m

    gold_json = common.DATA / "gold" / "gold.json"
    summary["gold_status"] = json.loads(gold_json.read_text())["status"] if split == "gold" else None
    summary["pinned"] = {**cfg["pinned"], "reasoning_effort_C": cfg["reasoning_effort"],
                         "gpu_type": {s: cfg["cost"][s]["gpu_type"] for s in systems}}
    summary["privacy"] = cfg["privacy"]
    summary["wandb_run_id"] = run.id
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run.summary.update(dict(flatten(summary["systems"])))
    run.finish()
    print(f"wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
