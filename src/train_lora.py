import argparse
import json
import math
import os
import random
import shutil
import uuid

import numpy as np
import torch
import wandb
import yaml
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

import common

LABELS = {1: "phishing", 0: "legitimate"}
HIGH = 0.99


def f1_score(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


# ----------------------------------------------------------------------------- data
def target_text(task, row):
    if task == "t1":
        return LABELS[row["label"]]
    if task == "t2":
        return json.dumps(row["t2"], ensure_ascii=False, separators=(",", ":"))
    return row["t3"]


def encode_prompt(tok, task, row):
    text = tok.apply_chat_template(common.build_messages(task, row["text"], row.get("t2")),
                                   add_generation_prompt=True, tokenize=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def encode_example(tok, task, row, max_len):
    prompt = encode_prompt(tok, task, row)
    target = tok(target_text(task, row), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    if len(prompt) >= max_len - 1:
        return None
    target = target[:max_len - len(prompt)]
    return {"ids": prompt + target, "labels": [-100] * len(prompt) + target, "truncated": len(prompt) + len(target) > max_len}


def load_rows(cfg):
    train = common.read_jsonl(common.ROOT / cfg["train_file"])
    if cfg["val_file"]:
        val = common.read_jsonl(common.ROOT / cfg["val_file"])
    else:
        idx = list(range(len(train)))
        random.Random(common.SEED).shuffle(idx)
        n_val = max(1, round(cfg["holdout"] * len(train)))
        val = [train[i] for i in idx[:n_val]]
        train = [train[i] for i in idx[n_val:]]
    if cfg["limit"]:
        for rows in (train, val):
            random.Random(common.SEED).shuffle(rows)
        train, val = train[:cfg["limit"]], val[:cfg["limit"]]
    return train, val


def pad_right(batch, pad_id):
    n = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["ids"])
        ids[i, :k], labels[i, :k], mask[i, :k] = torch.tensor(b["ids"]), torch.tensor(b["labels"]), 1
    return ids, labels, mask


def pad_left(seqs, pad_id):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, n - len(s):], mask[i, n - len(s):] = torch.tensor(s), 1
    return ids, mask


# ----------------------------------------------------------------------------- model
def build_model(cfg, dev):
    model = AutoModelForCausalLM.from_pretrained(common.BASE_MODEL, dtype=torch.bfloat16, trust_remote_code=False)
    leaves = {n.split(".")[-1] for n, _ in model.named_modules()}
    missing = [m for m in cfg["target_modules"] if m not in leaves]
    if missing:
        raise SystemExit(f"target_modules {missing} not found in {common.BASE_MODEL}; "
                         f"linear-like module names present: {sorted(x for x in leaves if x.endswith('proj') or 'linear' in x)}")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=cfg["rank"], lora_alpha=2 * cfg["rank"], lora_dropout=cfg["dropout"],
                      target_modules=list(cfg["target_modules"]), bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, lcfg).to(dev)


def autocast(dev):
    return torch.autocast(device_type=dev, dtype=torch.bfloat16)


@torch.no_grad()
def eval_loss(model, examples, bs, pad_id, dev):
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(examples), bs):
        ids, labels, mask = pad_right(examples[i:i + bs], pad_id)
        ids, labels, mask = ids.to(dev), labels.to(dev), mask.to(dev)
        with autocast(dev):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        n = int((labels[:, 1:] != -100).sum())
        total += loss.item() * n
        count += n
    return total / max(count, 1)


@torch.no_grad()
def generate(model, tok, prompts, bs, max_new, pad_id, dev):
    model.eval()
    outs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        ids, mask = pad_left([prompts[j] for j in idx], pad_id)
        ids, mask = ids.to(dev), mask.to(dev)
        with autocast(dev):
            g = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                               eos_token_id=tok.eos_token_id, pad_token_id=pad_id, use_cache=True)
        for j, row in zip(idx, g[:, ids.shape[1]:].tolist()):
            outs[j] = row[:row.index(tok.eos_token_id)] if tok.eos_token_id in row else row
    return outs


# ----------------------------------------------------------------------------- task metrics
def boot_f1(y, p, n_boot=1000, alpha=0.05):
    rng = np.random.default_rng(common.SEED)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    yy, pp = y[idx], p[idx]
    tp, fp, fn = (yy * pp).sum(1), ((1 - yy) * pp).sum(1), (yy * (1 - pp)).sum(1)
    d = 2 * tp + fp + fn
    f = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
    return float(np.percentile(f, 100 * alpha / 2)), float(np.percentile(f, 100 * (1 - alpha / 2)))


@torch.no_grad()
def metrics_t1(model, tok, rows, cfg, pad_id, dev):
    model.eval()
    pos = tok("phishing", add_special_tokens=False)["input_ids"][0]
    neg = tok("legitimate", add_special_tokens=False)["input_ids"][0]
    assert pos != neg, "first target tokens of the two labels are identical"
    prompts = [encode_prompt(tok, "t1", r) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    pred = np.zeros(len(rows), dtype=int)
    for i in range(0, len(order), cfg["eval_batch_size"]):
        idx = order[i:i + cfg["eval_batch_size"]]
        ids, mask = pad_left([prompts[j] for j in idx], pad_id)
        ids, mask = ids.to(dev), mask.to(dev)
        position_ids = (mask.cumsum(1) - 1).clamp(min=0)
        with autocast(dev):
            logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids, logits_to_keep=1).logits[:, -1].float()
        pred[idx] = (logits[:, pos] > logits[:, neg]).long().cpu().numpy()
    y = np.array([r["label"] for r in rows])
    tp, fp, fn = int(((y == 1) & (pred == 1)).sum()), int(((y == 0) & (pred == 1)).sum()), int(((y == 1) & (pred == 0)).sum())
    acc, acc_lo, acc_hi, n = common.bootstrap_ci((y == pred).astype(float))
    f1_lo, f1_hi = boot_f1(y, pred)
    return {"n": n, "f1": f1_score(tp, fp, fn), "f1_ci95": [f1_lo, f1_hi], "accuracy": acc, "accuracy_ci95": [acc_lo, acc_hi],
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
            "pred_phishing_rate": float(pred.mean())}


def norm_cue(s):
    return " ".join(s.lower().split())


def metrics_t2(model, tok, rows, cfg, pad_id, dev):
    rows = rows[:cfg["gen_limit"]] if cfg["gen_limit"] else rows
    gens = generate(model, tok, [encode_prompt(tok, "t2", r) for r in rows], cfg["gen_batch_size"], cfg["max_new_tokens"], pad_id, dev)
    preds = [common.parse_t2(tok.decode(g, skip_special_tokens=True)) for g in gens]
    norms = {"urls": common.normalize_url, "domains": common.normalize_domain, "urgency_cues": norm_cue}
    c = {k: [0, 0, 0] for k in [*norms, "sender"]}
    sender_ok = []
    for r, p in zip(rows, preds):
        for k, fn_ in norms.items():
            g = {fn_(x) for x in r["t2"][k]}
            q = {fn_(x) for x in p[k]} if p else set()
            c[k][0] += len(g & q); c[k][1] += len(q - g); c[k][2] += len(g - q)
        gs = (r["t2"]["sender"] or "").strip().lower()
        ps = ((p["sender"] or "").strip().lower()) if p else ""
        sender_ok.append(float(gs == ps))
        if gs and ps and gs == ps:
            c["sender"][0] += 1
        else:
            c["sender"][1] += int(bool(ps)); c["sender"][2] += int(bool(gs))
    tp, fp, fn = (sum(v[i] for v in c.values()) for i in range(3))
    parse, p_lo, p_hi, n = common.bootstrap_ci([float(p is not None) for p in preds])
    return {"n": n, "parse_rate": parse, "parse_rate_ci95": [p_lo, p_hi], "field_f1": f1_score(tp, fp, fn),
            "per_field_f1": {k: f1_score(*v) for k, v in c.items()}, "sender_exact_match": float(np.mean(sender_ok))}


def metrics_t3(model, tok, rows, cfg, pad_id, dev):
    rows = rows[:cfg["gen_limit"]] if cfg["gen_limit"] else rows
    gens = generate(model, tok, [encode_prompt(tok, "t3", r) for r in rows], cfg["gen_batch_size"], cfg["max_new_tokens"], pad_id, dev)
    words = [len(tok.decode(g, skip_special_tokens=True).split()) for g in gens]
    return {"n": len(gens), "mean_gen_tokens": float(np.mean([len(g) for g in gens])), "mean_gen_words": float(np.mean(words)),
            "empty_rate": float(np.mean([w == 0 for w in words]))}


# ----------------------------------------------------------------------------- adapter promotion
def promote(name, out):
    scores = {d: json.load(open(d / "metrics.json"))["score"] for d in common.ADAPTERS.glob(f"{name}_r*") if (d / "metrics.json").exists()}
    if not scores or scores[out] < max(scores.values()):
        return False
    dest = common.ADAPTERS / name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(out, dest)
    return True


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rank", type=int)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg["limit"] = args.limit
    if args.rank:
        cfg["rank"] = args.rank
    task, rank = cfg["task"], cfg["rank"]
    max_len = cfg["max_len"] or common.TRAIN_MAX_LEN
    name = common.ADAPTER_NAMES[task]
    out = (common.ADAPTERS / "_smoke" if args.limit else common.ADAPTERS) / f"{name}_r{rank}"
    if (out / "metrics.json").exists():
        print(f"metrics.json exists, skipping {out}")
        if not args.limit:
            promote(name, out)
        return

    random.seed(common.SEED); np.random.seed(common.SEED); torch.manual_seed(common.SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = out / "_ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    id_file = ck / "wandb_id.txt"
    if not id_file.exists():
        id_file.write_text(uuid.uuid4().hex[:8])
    run = wandb.init(project="phishing-adapters", name=f"{task}_r{rank}" + ("_smoke" if args.limit else ""), id=id_file.read_text(),
                     resume="allow", config=cfg, tags=[task, f"r{rank}"] + (["smoke"] if args.limit else []))

    tok = AutoTokenizer.from_pretrained(common.BASE_MODEL)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train_rows, val_rows = load_rows(cfg)
    enc = lambda rows: [e for e in (encode_example(tok, task, r, max_len) for r in rows) if e]
    train_ex, val_ex = enc(train_rows), enc(val_rows)
    n_dropped = len(train_rows) + len(val_rows) - len(train_ex) - len(val_ex)
    n_trunc = sum(e["truncated"] for e in train_ex + val_ex)
    print(f"train {len(train_ex)} val {len(val_ex)} dropped(prompt too long) {n_dropped} target-truncated {n_trunc}")

    model = build_model(cfg, dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs, ga = cfg["batch_size"], cfg["grad_accum"]
    total = cfg["epochs"] * math.ceil(math.ceil(len(train_ex) / bs) / ga)
    if args.limit:
        total = min(total, args.limit)
    sched = get_cosine_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)

    st = {"epoch": -1, "step": 0, "history": [], "best_loss": float("inf"), "best_epoch": -1, "bad": 0, "stopped": False}
    if (ck / "state.pt").exists():
        saved = torch.load(ck / "state.pt", weights_only=False)
        set_peft_model_state_dict(model, saved["lora"])
        opt.load_state_dict(saved["opt"]); sched.load_state_dict(saved["sched"])
        st = saved["meta"]
        print(f"resuming after epoch {st['epoch'] + 1}")

    for ep in range(st["epoch"] + 1, cfg["epochs"]):
        if st["stopped"] or st["step"] >= total:
            break
        model.train()
        order = list(range(len(train_ex)))
        random.Random(common.SEED + ep).shuffle(order)
        batches = [order[i:i + bs] for i in range(0, len(order), bs)]
        run_loss, run_n = 0.0, 0
        for gi in range(0, len(batches), ga):
            if st["step"] >= total:
                break
            group = batches[gi:gi + ga]
            for b in group:
                ids, labels, mask = pad_right([train_ex[i] for i in b], pad_id)
                with autocast(dev):
                    loss = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), labels=labels.to(dev)).loss
                (loss / len(group)).backward()
                run_loss += loss.item(); run_n += 1
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            st["step"] += 1
            if st["step"] % cfg["log_every"] == 0:
                wandb.log({"train/loss": run_loss / run_n, "train/lr": sched.get_last_lr()[0], "epoch": ep + 1}, step=st["step"])
                run_loss, run_n = 0.0, 0
        vl = eval_loss(model, val_ex, cfg["eval_batch_size"], pad_id, dev)
        st["history"].append({"epoch": ep + 1, "step": st["step"], "val_loss": vl})
        wandb.log({"val/loss": vl, "epoch": ep + 1}, step=st["step"])
        print(f"epoch {ep + 1} step {st['step']} val_loss {vl:.4f}")
        if vl < st["best_loss"]:
            st.update(best_loss=vl, best_epoch=ep + 1, bad=0)
            model.save_pretrained(ck / "best")
        else:
            st["bad"] += 1
            st["stopped"] = st["bad"] >= cfg["patience"]
        st["epoch"] = ep
        torch.save({"lora": get_peft_model_state_dict(model), "opt": opt.state_dict(), "sched": sched.state_dict(), "meta": st}, ck / "state.tmp")
        os.replace(ck / "state.tmp", ck / "state.pt")

    set_peft_model_state_dict(model, load_file(ck / "best" / "adapter_model.safetensors"))
    model.save_pretrained(out)
    print(f"best epoch {st['best_epoch']} val_loss {st['best_loss']:.4f}")

    model.config.use_cache = True
    task_metrics = {"t1": metrics_t1, "t2": metrics_t2, "t3": metrics_t3}[task](model, tok, val_rows, cfg, pad_id, dev)
    task_metrics["val_loss"] = st["best_loss"]
    task_metrics["n_val_loss"] = len(val_ex)
    score_name, score = {"t1": ("val_f1", task_metrics.get("f1")), "t2": ("val_field_f1", task_metrics.get("field_f1")),
                         "t3": ("neg_val_loss", -st["best_loss"])}[task]
    flat = {**task_metrics, **task_metrics.get("per_field_f1", {})}
    high = sorted(k for k, v in flat.items() if isinstance(v, float) and v > HIGH and k not in ("parse_rate", "pred_phishing_rate"))
    for k in high:
        print(f"WARNING: suspiciously high metric {k}={flat[k]:.4f} (> {HIGH})")
    result = {"task": task, "name": f"{name}_r{rank}", "rank": rank, "base_model": common.BASE_MODEL, "seed": common.SEED,
              "n_train": len(train_ex), "n_val": len(val_ex), "n_dropped": n_dropped, "n_target_truncated": n_trunc,
              "best_epoch": st["best_epoch"], "epochs_run": len(st["history"]), "history": st["history"],
              "metrics": task_metrics, "score_name": score_name, "score": score, "suspiciously_high": high,
              "config": cfg, "wandb_run_id": run.id}
    wandb.summary.update({f"val/{k}": v for k, v in flat.items() if isinstance(v, (int, float))})
    wandb.summary.update({"score": score, "suspiciously_high": high})
    (out / "metrics.json.tmp").write_text(json.dumps(result, indent=2))
    os.replace(out / "metrics.json.tmp", out / "metrics.json")
    shutil.rmtree(ck)
    if not args.limit:
        print("promoted to adapters/" + name if promote(name, out) else "not the best rank, adapters/" + name + " unchanged")
    wandb.finish()


if __name__ == "__main__":
    main()
