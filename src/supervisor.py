"""Cluster-side pipeline supervisor. Runs as a CPU SLURM job: submits stages, watches them, classifies failures
from the log, and resubmits to a suitable pool. Stdlib only. State survives restarts (logs/pipeline_state.json)."""
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/path/to/workspace/phishing-adapters")
LOGS = ROOT / "logs"
STATE_F = LOGS / "pipeline_state.json"
STATUS_F = LOGS / "PIPELINE_STATUS.txt"
RUNNER = ROOT / "scripts/run_stage.sbatch"
POLL = 60
MAX_ATTEMPTS = 4
PENDING_LIMIT = 40 * 60      # rotate pool if still pending
STALE_LIMIT = 40 * 60        # kill + resubmit if a running job's log has not changed
STAGE_LIMIT = 14 * 3600

POOLS = {
    "owner": ["--partition=YOUR_GPU_PARTITION", "--account=YOUR_ACCOUNT", "--qos=owner", "--nodelist=NODE"],
    "public": ["--partition=YOUR_GPU_PARTITION", "--account=YOUR_ACCOUNT", "--qos=public"],
    "cpu": ["--partition=power-general-public-pool", "--account=YOUR_ACCOUNT", "--qos=public"],
}
# owner node, RTX 6000 24GB, V100 (cu129 torch may lack sm_70), A5000 24GB
PUBLIC_EXCLUDE = ["NODE", "NODE", "NODE", "NODE"]

PY = "src/{}.py"
STAGES = [
    dict(name="data", needs=[], pools=["cpu"], gpus=0, cpus=4, mem="16G", time="02:00:00",
         cmd=["src/data_prep.py", "--config", "configs/data.yaml"], done=["reports/data_stats.json", "data/gold/gold_ids.json"]),
    dict(name="train_t1_r16", needs=["data"], pools=["owner", "public"], gpus=1, cpus=4, mem="24G", time="04:00:00",
         cmd=["src/train_lora.py", "--config", "configs/train_classify.yaml", "--rank", "16"], done=["adapters/adapter_classify_r16/metrics.json"]),
    dict(name="synth", needs=["data"], pools=["owner", "public"], gpus=1, cpus=8, mem="32G", time="08:00:00",
         cmd=["src/synth_gen.py", "--config", "configs/synth.yaml"],
         done=["data/synthetic/t2_train.jsonl", "data/synthetic/t3_train.jsonl", "data/gold/gold.json"]),
    dict(name="train_t2", needs=["synth"], pools=["owner", "public"], gpus=1, cpus=4, mem="24G", time="04:00:00",
         cmd=["src/train_lora.py", "--config", "configs/train_extract.yaml", "--rank", "16"], done=["adapters/adapter_extract_r16/metrics.json"]),
    dict(name="train_t3", needs=["synth"], pools=["owner", "public"], gpus=1, cpus=4, mem="24G", time="04:00:00",
         cmd=["src/train_lora.py", "--config", "configs/train_summarize.yaml", "--rank", "16"], done=["adapters/adapter_summarize_r16/metrics.json"]),
    dict(name="train_t1_r8", needs=["data"], pools=["owner", "public"], gpus=1, cpus=4, mem="24G", time="04:00:00",
         cmd=["src/train_lora.py", "--config", "configs/train_classify.yaml", "--rank", "8"], done=["adapters/adapter_classify_r8/metrics.json"]),
    dict(name="train_t1_r32", needs=["data"], pools=["owner", "public"], gpus=1, cpus=4, mem="24G", time="04:00:00",
         cmd=["src/train_lora.py", "--config", "configs/train_classify.yaml", "--rank", "32"], done=["adapters/adapter_classify_r32/metrics.json"]),
    dict(name="serve_smoke", needs=["train_t1_r16", "train_t2", "train_t3"], pools=["owner", "public"], gpus=1, cpus=8, mem="24G", time="01:30:00",
         script="scripts/serve_smoke.sbatch", done=["reports/latency_switching.json"]),
]


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def load():
    if STATE_F.exists():
        return json.loads(STATE_F.read_text())
    return {"stages": {s["name"]: {"status": "pending", "attempts": [], "exclude": [], "mem": s["mem"], "time": s["time"], "gate": ""}
                       for s in STAGES}, "events": []}


def save(st):
    tmp = Path(str(STATE_F) + ".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, STATE_F)
    lines =[f"updated {time.strftime('%Y-%m-%d %H:%M:%S')}"]
    for s in STAGES:
        x = st["stages"][s["name"]]
        last = x["attempts"][-1] if x["attempts"] else {}
        lines.append(f"{s['name']:14s} {x['status']:8s} attempts={len(x['attempts'])} last={last.get('state','-')} pool={last.get('pool','-')} "
                     f"node={last.get('node','-')} {x.get('gate','')}")
    lines += ["", "recent events:"] + st["events"][-25:]
    STATUS_F.write_text("\n".join(lines) + "\n")


def event(st, msg):
    st["events"].append(f"{time.strftime('%H:%M:%S')} {msg}")
    save(st)


def done_ok(s):
    return all((ROOT / p).exists() for p in s["done"])


def submit(st, s, pool):
    x = st["stages"][s["name"]]
    live = sh(["squeue", "-u", "yagelalfasi", "-h", "-n", f"phishing_{s['name']}", "-t", "PENDING,RUNNING", "-o", "%i"]).split()
    if live:
        x["attempts"].append({"job": live[0], "pool": pool, "state": "ADOPTED", "node": "-"})
        event(st, f"{s['name']}: adopted already-queued job {live[0]} instead of submitting")
        return live[0]
    gpus = s["gpus"] if pool != "public" else s.get("gpus_public", s["gpus"])
    cmd = ["sbatch", "--parsable", f"--job-name=phishing_{s['name']}", f"--output={LOGS}/{s['name']}_%j.out",
           f"--cpus-per-task={s['cpus']}", f"--mem={x['mem']}", f"--time={x['time']}"] + POOLS[pool]
    if pool == "public":
        cmd += ["--exclude=" + ",".join(PUBLIC_EXCLUDE + x["exclude"])]
    if gpus:
        cmd += [f"--gres=gpu:{gpus}"]
    if "script" in s:
        cmd += [str(ROOT / s["script"])]
    else:
        args = s.get("cmd_public") if (pool == "public" and s.get("cmd_public")) else s["cmd"]
        cmd += [str(RUNNER)] + args
    out = sh(cmd)
    jid = out.split(";")[0] if out else ""
    if not jid.isdigit():
        event(st, f"{s['name']}: sbatch failed: {out[:200]}")
        return None
    x["attempts"].append({"job": jid, "pool": pool, "state": "SUBMITTED", "node": "-"})
    event(st, f"{s['name']}: submitted {jid} on {pool} gpus={gpus} mem={x['mem']} time={x['time']}")
    return jid


def job_state(jid):
    row = sh(["sacct", "-j", jid, "-n", "-X", "-P", "--format=State,NodeList,ExitCode"]).splitlines()
    if not row:
        return "UNKNOWN", "-", ""
    state, node, code = (row[0].split("|") + ["-", ""])[:3]
    return state.split()[0].rstrip("+"), node, code


def tail(path, n=300):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def classify(state, text):
    """Return (action, note). Actions: stop, exclude_node, more_mem, more_time, retry, gpu_oom, code."""
    if re.search(r"Disk quota exceeded|No space left on device|EDQUOT", text):
        return "stop", "disk quota"
    if re.search(r"driver on your system is too old|no kernel image is available|CUDA error: .*(unsupported|invalid device)", text, re.I):
        return "exclude_node", "gpu driver or arch"
    if state == "OUT_OF_MEMORY" or re.search(r"oom_kill|Out of memory: Killed|std::bad_alloc", text):
        return "more_mem", "host oom"
    if re.search(r"CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError", text):
        return "gpu_oom", "gpu oom"
    if state == "TIMEOUT":
        return "more_time", "timeout"
    if state in ("NODE_FAIL", "BOOT_FAIL", "PREEMPTED", "DEADLINE") or re.search(r"Connection reset|Read timed out|ConnectionError|HTTPError|ReadTimeout", text):
        return "retry", "transient"
    if re.search(r"TimeoutError|timed out", text):
        return "retry", "transient timeout"
    if state == "CANCELLED":
        return "retry", "cancelled"
    return "code", "error"


def last_error_line(text):
    errs = [l for l in text.splitlines() if re.search(r"Error|Exception|Traceback", l)]
    return errs[-1][:160] if errs else ""


def run_stage(st, s):
    x = st["stages"][s["name"]]
    if done_ok(s) and x["status"] != "done":
        x["status"] = "done"
        event(st, f"{s['name']}: outputs already present, marking done")
        return True
    t0 = time.time()
    pool_i = len(x["attempts"]) % len(s["pools"])
    code_fail_lines = []
    while len(x["attempts"]) < MAX_ATTEMPTS and time.time() - t0 < STAGE_LIMIT:
        pool = s["pools"][pool_i % len(s["pools"])]
        jid = submit(st, s, pool)
        if jid is None:
            time.sleep(120)
            continue
        x["status"] = "running"
        pend_since = time.time()
        rotate = False
        unknown = 0
        while True:
            time.sleep(POLL)
            state, node, _ = job_state(jid)
            att = x["attempts"][-1]
            if state == "UNKNOWN":
                unknown += 1
                if unknown > 20:
                    state = "NODE_FAIL"
                    event(st, f"{s['name']}: job {jid} not visible to sacct for 20 polls, treating as lost")
                else:
                    continue
            att["state"], att["node"] = state, node
            if state == "PENDING":
                if time.time() - pend_since > PENDING_LIMIT:
                    sh(["scancel", jid])
                    event(st, f"{s['name']}: pending > {PENDING_LIMIT//60} min on {pool}, rotating pool")
                    x["attempts"].pop()
                    pool_i += 1
                    rotate = True
                    break
                continue
            if state == "RUNNING":
                pend_since = time.time()
                log = LOGS / f"{s['name']}_{jid}.out"
                if log.exists() and time.time() - log.stat().st_mtime > STALE_LIMIT:
                    sh(["scancel", jid])
                    event(st, f"{s['name']}: log stale > {STALE_LIMIT//60} min, killed {jid}")
                    att["state"] = "STALE_KILLED"
                    break
                save(st)
                continue
            if state in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "PREEMPTED", "DEADLINE"):
                break
        if rotate:
            continue
        state = x["attempts"][-1]["state"]
        if done_ok(s) and state in ("COMPLETED", "STALE_KILLED", "TIMEOUT"):
            x["status"] = "done"
            event(st, f"{s['name']}: done (job {jid} on {x['attempts'][-1]['node']})")
            return True
        text = tail(LOGS / f"{s['name']}_{jid}.out")
        action, note = ("retry", "missing outputs after COMPLETED") if state == "COMPLETED" else classify(state, text)
        if state == "STALE_KILLED":
            action, note = "retry", "stale log"
        event(st, f"{s['name']}: job {jid} {state} -> {action} ({note}) {last_error_line(text)}")
        if action == "stop":
            x["status"] = "stopped"
            return False
        if action == "exclude_node" and node not in ("-", ""):
            x["exclude"] += [n for n in node.split(",") if n not in x["exclude"]]
        elif action == "more_mem":
            m = int(re.sub(r"\D", "", x["mem"]))
            x["mem"] = f"{min(int(m * 1.5), 200)}G"
        elif action == "more_time":
            h, mi, se = (int(v) for v in x["time"].split(":"))
            tot = int((h * 3600 + mi * 60 + se) * 1.5)
            x["time"] = f"{tot // 3600:02d}:{tot % 3600 // 60:02d}:00"
        elif action == "gpu_oom":
            pool_i += 1          # try the other pool (80 GB GPUs on public)
        elif action == "code":
            code_fail_lines.append(last_error_line(text))
            if len(code_fail_lines) >= 2 and code_fail_lines[-1] == code_fail_lines[-2]:
                x["status"] = "failed"
                event(st, f"{s['name']}: same error twice, giving up: {code_fail_lines[-1]}")
                return False
        if action in ("exclude_node", "retry", "more_mem", "more_time"):
            pool_i += 1 if action == "retry" else 0
        save(st)
    x["status"] = "failed"
    event(st, f"{s['name']}: gave up after {len(x['attempts'])} attempts")
    return False


def main():
    LOGS.mkdir(exist_ok=True)
    st = load()
    for x in st["stages"].values():
        if x["status"] in ("failed", "skipped", "stopped", "running"):
            x["status"], x["attempts"] = "pending", []
    event(st, "supervisor started (attempts of unfinished stages reset)")
    for s in STAGES:
        x = st["stages"][s["name"]]
        if x["status"] == "done" and done_ok(s):
            continue
        blocked = [n for n in s["needs"] if st["stages"][n]["status"] != "done"]
        if blocked:
            x["status"] = "skipped"
            event(st, f"{s['name']}: skipped, needs {blocked}")
            continue
        ok = run_stage(st, s)
        if not ok and st["stages"][s["name"]]["status"] == "stopped":
            event(st, "STOPPING pipeline (disk quota). Nothing was deleted. Free space, then resubmit the supervisor.")
            break
    event(st, "supervisor finished: " + ", ".join(f"{k}={v['status']}" for k, v in st["stages"].items()))


if __name__ == "__main__":
    main()
