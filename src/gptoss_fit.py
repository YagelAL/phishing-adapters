import json
import subprocess
import sys
import time

import common


def gpu_used_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def main():
    model_dir, tp = sys.argv[1], int(sys.argv[2])
    import vllm
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=model_dir, tensor_parallel_size=tp, max_model_len=4096, gpu_memory_utilization=0.90, seed=common.SEED)
    load_s = time.time() - t0
    sp = SamplingParams(temperature=0, max_tokens=1024, seed=common.SEED)
    rows = common.read_jsonl(common.DATA / "processed" / "val.jsonl")[:8]   # validation emails only, never gold
    outs = []
    for r in rows:
        t = time.perf_counter()
        o = llm.chat([common.build_messages("t1", r["text"])], sp, chat_template_kwargs={"reasoning_effort": "medium"})[0].outputs[0]
        outs.append({"label": r["label"], "latency_s": round(time.perf_counter() - t, 3), "n_tokens": len(o.token_ids), "output_tail": o.text[-160:]})
    res = {"model_dir": model_dir, "tensor_parallel_size": tp, "vllm": vllm.__version__, "load_seconds": round(load_s, 1),
           "gpu_memory_used_mb_after_gen": gpu_used_mb(), "reasoning_effort": "medium", "n": len(outs), "samples": outs}
    common.REPORTS.mkdir(exist_ok=True)
    (common.REPORTS / "gptoss120b_fit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}))
    print("GEN_SAMPLE:", outs[0]["output_tail"])


if __name__ == "__main__":
    main()
