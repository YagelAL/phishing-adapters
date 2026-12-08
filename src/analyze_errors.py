"""Rule-based error grouping on validation predictions. Ids only, no email text. Refuses gold."""
import argparse
import json
import sys

import common

SHORT_CHARS = 200
MAX_EXAMPLES = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    args = ap.parse_args()
    if args.split == "gold":
        sys.exit("Refusing: error analysis must never use the gold set.")
    if args.split != "val":
        sys.exit("Error analysis runs on the val split only.")

    labels = {r["id"]: r for r in common.read_jsonl(common.DATA / "processed" / "val.jsonl")}
    out_dir = common.REPORTS / "val"
    result = {}
    for path in sorted(out_dir.glob("*_outputs.jsonl")):
        system = path.name.removesuffix("_outputs.jsonl")
        groups = {}

        def add(name, rid):
            groups.setdefault(name, []).append(rid)

        n = n_long = n_short = 0
        for r in common.read_jsonl(path):
            ref = labels.get(r["id"])
            if ref is None:
                continue
            n += 1
            length = len(ref["text"].strip())
            fails = []
            if r.get("t1") is None:
                fails.append("unparseable_output")
            elif ref["label"] == 1 and r["t1"] == "legitimate":
                fails.append("t1_false_negative")
            elif ref["label"] == 0 and r["t1"] == "phishing":
                fails.append("t1_false_positive")
            if r.get("t1") == "phishing" and not r.get("t2_valid"):
                fails.append("t2_invalid_json")
            if ref["label"] == 1 and r.get("oracle_t2_valid") is False:
                fails.append("t2_invalid_json_oracle")
            if ref.get("t2"):
                pred = r.get("oracle_t2") or {}
                got = {common.normalize_url(u) for u in pred.get("urls", [])}
                if {common.normalize_url(u) for u in ref["t2"]["urls"]} - got:
                    fails.append("t2_url_missed")
            for f in fails:
                add(f, r["id"])
            if length > common.MAX_EMAIL_CHARS:
                n_long += 1
                if fails:
                    add("very_long_email_truncated", r["id"])
            if length < SHORT_CHARS:
                n_short += 1
                if fails:
                    add("short_email", r["id"])
        counts = {k: {"count": len(v), "example_ids": sorted(v)[:MAX_EXAMPLES]} for k, v in sorted(groups.items())}
        if not any(r.get("t2") for r in labels.values()):
            counts["t2_url_missed"] = {"count": None, "note": "no T2 reference on val"}
        result[system] = {"n": n, "n_very_long": n_long, "n_short": n_short, "short_chars": SHORT_CHARS, "groups": counts}

    if not result:
        sys.exit(f"no *_outputs.jsonl found in {out_dir}")
    (out_dir / "error_analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / 'error_analysis.json'}")


if __name__ == "__main__":
    main()
