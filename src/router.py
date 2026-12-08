"""T1 -> T2 -> T3 router over a vLLM OpenAI-compatible server, plus the adapter switching latency test."""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests
import yaml

import common

DEFAULTS = {"max_tokens": {"t1": 8, "t2": 300, "t3": 300}, "t2_retries": 1, "timeout": 120}
FIXED_T2 = {"sender": None, "urls": [], "domains": [], "urgency_cues": []}
SESSION = requests.Session()


def chat(base_url, model, messages, max_tokens, logprobs=False, timeout=120, extra=None):
    body = {"model": model, "messages": messages, "temperature": 0, "seed": common.SEED, "max_tokens": max_tokens}
    if logprobs:
        body.update(logprobs=True, top_logprobs=5)
    body.update(extra or {})
    t0 = time.perf_counter()
    r = SESSION.post(f"{base_url}/v1/chat/completions", json=body, timeout=timeout)
    latency = time.perf_counter() - t0
    r.raise_for_status()
    choice = r.json()["choices"][0]
    return choice["message"]["content"] or "", choice.get("logprobs"), latency


def t1_confidence(label, lp):
    """exp(logprob) of the first generated token if the parsed label starts with it, else None."""
    if not label or not lp or not lp.get("content"):
        return None
    first = lp["content"][0]
    tok = first["token"].strip().lower()
    return math.exp(first["logprob"]) if tok and label.startswith(tok) else None


def n_sentences(s):
    return len([x for x in re.split(r"(?<=[.!?])\s+", s.strip()) if x])


def run_email(base_url, model_names, text, params=None):
    p = {**DEFAULTS, **(params or {})}
    mt, to = p["max_tokens"], p["timeout"]
    out = {"t1_label": None, "t1_conf": None, "t1_raw": None, "t2": None, "t2_valid": None, "t2_raw": None,
           "t2_attempts": 0, "t3": None, "t3_valid": None, "t3_n_sentences": None,
           "lat_t1": None, "lat_t2": None, "lat_t3": None}
    t_start = time.perf_counter()

    raw, lp, out["lat_t1"] = chat(base_url, model_names["t1"], common.build_messages("t1", text), mt["t1"], True, to)
    label = common.parse_t1(raw)
    out.update(t1_label=label, t1_raw=raw, t1_conf=t1_confidence(label, lp))

    if label == "phishing":
        t2, lat = None, 0.0
        for _ in range(1 + p["t2_retries"]):
            raw, _, l = chat(base_url, model_names["t2"], common.build_messages("t2", text), mt["t2"], timeout=to)
            lat += l
            out["t2_attempts"] += 1
            out["t2_raw"] = raw
            t2 = common.parse_t2(raw)
            if t2 is not None:
                break
        out.update(t2=t2, t2_valid=t2 is not None, lat_t2=lat)

        raw, _, out["lat_t3"] = chat(base_url, model_names["t3"], common.build_messages("t3", text, t2 or {}), mt["t3"], timeout=to)
        t3 = common.parse_t3(raw)
        out.update(t3=t3, t3_valid=t3 is not None, t3_n_sentences=n_sentences(t3) if t3 else 0)

    out["latency_total"] = time.perf_counter() - t_start
    return out


def wait_for_server(base_url, names, timeout_s):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            if SESSION.get(f"{base_url}/health", timeout=5).status_code == 200:
                served = {m["id"] for m in SESSION.get(f"{base_url}/v1/models", timeout=10).json()["data"]}
                missing = set(names) - served
                if missing:
                    sys.exit(f"server at {base_url} is up but does not serve: {sorted(missing)}")
                return
        except requests.RequestException:
            pass
        time.sleep(5)
    sys.exit(f"server at {base_url} did not pass /health within {timeout_s}s")


def pct(v, q):
    return float(np.percentile(v, q))


def lat_stats(v):
    return {"n": len(v), "p50": pct(v, 50), "p95": pct(v, 95), "mean": float(np.mean(v))}


def read_jsonl_tolerant(path):
    """Read a jsonl file; a torn (undecodable) last line is skipped and truncated off the file so appends stay valid."""
    data = Path(path).read_bytes()
    rows, pos, lines = [], 0, data.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                if any(x.strip() for x in lines[i + 1:]):
                    raise
                with open(path, "r+b") as f:
                    f.truncate(pos)
                return rows
        pos += len(line)
    if data and not data.endswith(b"\n"):
        with open(path, "ab") as f:
            f.write(b"\n")
    return rows


def read_done(path, key):
    p = common.ROOT / path
    return {key(r): r for r in read_jsonl_tolerant(p)} if p.exists() else {}


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def smoke(cfg, base_url, n, run):
    rows = common.read_jsonl(common.ROOT / cfg["val_path"])[:n]
    out_path = common.ROOT / cfg["smoke"]["out"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(cfg["smoke"]["out"], lambda r: r["id"])
    params = {"max_tokens": cfg["max_tokens"], "t2_retries": cfg["t2_retries"], "timeout": cfg["request_timeout_s"]}
    for i, r in enumerate(rows):
        if r["id"] in done:
            continue
        res = run_email(base_url, cfg["models"], r["text"], params)
        done[r["id"]] = {"id": r["id"], "label": r["label"], **res}
        append_jsonl(out_path, done[r["id"]])
        print(f"{i + 1}/{len(rows)} {r['id']} {res['t1_label']} {res['latency_total']:.2f}s", flush=True)

    res = [done[r["id"]] for r in rows]
    routed = [x for x in res if x["t1_label"] == "phishing"]
    parsed = [x for x in res if x["t1_label"] is not None]
    summary = {
        "n": len(res), "split": "val",
        "t1_parse_rate": len(parsed) / len(res),
        "t1_accuracy": float(np.mean([x["t1_label"] == ("phishing" if x["label"] == 1 else "legitimate") for x in res])),
        "n_routed_phishing": len(routed),
        "t2_valid_rate": float(np.mean([x["t2_valid"] for x in routed])) if routed else None,
        "t2_retry_rate": float(np.mean([x["t2_attempts"] > 1 for x in routed])) if routed else None,
        "t3_valid_rate": float(np.mean([x["t3_valid"] for x in routed])) if routed else None,
        "t3_2to3_sentences_rate": float(np.mean([2 <= x["t3_n_sentences"] <= 3 for x in routed])) if routed else None,
        "latency_end_to_end_s": lat_stats([x["latency_total"] for x in res]),
        "latency_t1_s": lat_stats([x["lat_t1"] for x in res]),
    }
    for t in ("t2", "t3"):
        v = [x[f"lat_{t}"] for x in routed]
        if v:
            summary[f"latency_{t}_s"] = lat_stats(v)
    summary["wandb_run_id"] = run.id if run else None
    (common.ROOT / cfg["smoke"]["summary"]).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def switching(cfg, base_url, limit, run):
    s = cfg["switching"]
    rows = common.read_jsonl(common.ROOT / cfg["val_path"])
    rows = random.Random(common.SEED).sample(rows, min(s["n"], len(rows)))
    if limit:
        rows = rows[:limit]
    tasks = ["t1", "t2", "t3"]
    names = [cfg["models"][t] for t in tasks]
    n_tok, to = s["fixed_decode_tokens"], cfg["request_timeout_s"]
    fixed = {"min_tokens": n_tok}

    def msgs(i, tag):
        # same prompt in both arms; arm tag in the system message differs so the prefix cache cannot favour one arm
        m = common.build_messages(tasks[i % 3], rows[i]["text"], FIXED_T2)
        return [{**m[0], "content": f"[{tag}{i:04d}] " + m[0]["content"]}, *m[1:]]

    for k in range(s["warmup"]):
        chat(base_url, names[k % 3], msgs(k % len(rows), "w"), n_tok, timeout=to, extra=fixed)

    calls_path = common.ROOT / s["calls"]
    calls_path.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(s["calls"], lambda r: (r["arm"], r["i"]))
    for arm in ("alternating", "repeated"):
        for i in range(len(rows)):
            if (arm, i) in done:
                continue
            model = names[i % 3] if arm == "alternating" else names[0]
            _, _, lat = chat(base_url, model, msgs(i, arm[0]), n_tok, timeout=to, extra=fixed)
            done[(arm, i)] = {"arm": arm, "i": i, "model": model, "latency_s": lat}
            append_jsonl(calls_path, done[(arm, i)])
        print(f"{arm} done", flush=True)

    a = np.array([done[("alternating", i)]["latency_s"] for i in range(len(rows))])
    b = np.array([done[("repeated", i)]["latency_s"] for i in range(len(rows))])
    rng = np.random.default_rng(common.SEED)
    idx = rng.integers(0, len(a), (s["n_boot"], len(a)))
    d50 = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    mean_d, mlo, mhi, _ = common.bootstrap_ci(a - b, n_boot=s["n_boot"])
    result = {
        "n_calls_per_arm": len(a), "warmup_calls": s["warmup"], "seed": common.SEED,
        "design": f"same prompts in both arms (task cycles t1,t2,t3 over validation emails), fixed decode length {n_tok} tokens "
                  "(min_tokens=max_tokens), per-arm cache-buster tag in system message, single stream, arm order alternating then repeated; "
                  "repeated arm sends every call to the classify adapter",
        "alternating": lat_stats(a), "repeated": lat_stats(b),
        "p50_diff_s": pct(a, 50) - pct(b, 50),
        "p50_diff_ci95_s": [float(np.percentile(d50, 2.5)), float(np.percentile(d50, 97.5))],
        "p50_diff_ci_method": f"empirical percentile bootstrap ({s['n_boot']} resamples) of p50(alternating)-p50(repeated), paired resampling of call indices",
        "mean_paired_diff_s": mean_d, "mean_paired_diff_ci95_s": [mlo, mhi],
        "mean_paired_diff_ci_method": "common.bootstrap_ci on paired per-call differences",
        "wandb_run_id": run.id if run else None,
    }
    (common.ROOT / s["out"]).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def flat_metrics(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat_metrics(v, f"{prefix}{k}/")
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield f"{prefix}{k}", v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/router.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", choices=["val"], default="val")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--switching-test", action="store_true")
    ap.add_argument("--base-url", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(common.ROOT / args.config if not args.config.startswith("/") else args.config))
    base_url = (args.base_url or cfg["base_url"]).rstrip("/")
    wait_for_server(base_url, cfg["models"].values(), cfg["health_timeout_s"])

    import wandb
    mode = "switching" if args.switching_test else "smoke"
    run = wandb.init(project=cfg["wandb_project"], job_type=f"router_{mode}", config={"mode": mode, "seed": common.SEED, **cfg})
    if args.switching_test:
        result = switching(cfg, base_url, args.limit, run)
    else:
        result = smoke(cfg, base_url, args.limit or args.n or cfg["smoke"]["n"], run)
    wandb.log(dict(flat_metrics(result)))
    wandb.finish()


if __name__ == "__main__":
    main()
