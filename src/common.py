"""Shared contract for all stages: paths, prompts, output parsers, T2 schema, metrics helpers.

Data formats (one JSON object per line, UTF-8):
  data/processed/{train,val,test}.jsonl : {"id", "text", "label"}            label 1 = phishing, 0 = legitimate
  data/synthetic/t2_train.jsonl         : {"id", "text", "t2"}               t2 follows T2_SCHEMA
  data/synthetic/t3_train.jsonl         : {"id", "text", "t2", "t3"}         t3 = 2-3 sentence analyst summary
  data/gold/gold.jsonl                  : {"id", "text", "label", "t2", "t3", "prelabel_model"}
                                          t2/t3 are null for legitimate emails (T2/T3 only run on phishing)
  data/gold/gold.json                   : {"status": "NEEDS_HUMAN_REVIEW" | "REVIEWED", ...}  only the USER sets REVIEWED
  adapters/adapter_{classify,extract,summarize}/  PEFT LoRA adapters
  reports/{val,gold}/<system>_<task>.json        metrics, with n and bootstrap percentile CI
"""
import hashlib
import json
import re
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ADAPTERS = ROOT / "adapters"
REPORTS = ROOT / "reports"

BASE_MODEL = "ibm-granite/granite-3.3-2b-instruct"
LABELER_MODEL = "Qwen/Qwen3-30B-A3B-GPTQ-Int4"  # synthetic labels + gold pre-labels (thinking OFF); Int4 build: 17 GB vs 60 GB BF16, cluster quota is tight
SYSTEM_C_MODEL = "openai/gpt-oss-120b"         # system C, reasoning effort medium; fallback openai/gpt-oss-20b
JUDGE_MODEL = "mistralai/Mistral-Small-3.2-24B-Instruct-2506"

ADAPTER_NAMES = {"t1": "adapter_classify", "t2": "adapter_extract", "t3": "adapter_summarize"}

MAX_EMAIL_CHARS = 2500        # emails are truncated before prompting (median ~700 chars, p90 ~3.5k)
TRAIN_MAX_LEN = 1536          # tokens; plan said 1024 but 2500 chars + prompt + target needs more
SERVE_MAX_MODEL_LEN = 4096

T2_SCHEMA = {
    "type": "object",
    "properties": {
        "sender": {"type": ["string", "null"]},
        "urls": {"type": "array", "items": {"type": "string"}},
        "domains": {"type": "array", "items": {"type": "string"}},
        "urgency_cues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["sender", "urls", "domains", "urgency_cues"],
    "additionalProperties": False,
}


def make_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def truncate_email(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_EMAIL_CHARS else text[:MAX_EMAIL_CHARS] + " [truncated]"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- prompts
# The SAME prompts are used for synthetic generation inputs, training, and systems A, B, C.
_T1_SYS = (
    "You are a security analyst. Decide whether the email below is a phishing or malicious "
    "email (including scams and spam that try to trick the reader) or a legitimate email. "
    "Answer with exactly one word: phishing or legitimate."
)
_T2_SYS = (
    "You are a security analyst. Extract indicators from the email below. Return ONLY a JSON object "
    'with keys: "sender" (string or null, the sender address or name if stated in the text), '
    '"urls" (list of URLs exactly as they appear), "domains" (list of distinct domains from the URLs and '
    'email addresses), "urgency_cues" (list of short phrases from the email that create urgency or pressure). '
    "Use empty lists when nothing applies. Do not add any other text."
)
_T3_SYS = (
    "You are a security analyst. Write a 2-3 sentence summary for another analyst. Use only the email and "
    "the extracted indicators given. State why the email is suspicious, name the main indicators, and "
    "do not invent facts."
)


def build_messages(task: str, text: str, t2: dict | None = None):
    """Chat messages for a task. task in {"t1","t2","t3"}. t3 uses the email, the T1 verdict (always phishing,
    since T3 only runs on phishing) and the T2 JSON."""
    email = truncate_email(text)
    if task == "t1":
        return [{"role": "system", "content": _T1_SYS}, {"role": "user", "content": email}]
    if task == "t2":
        return [{"role": "system", "content": _T2_SYS}, {"role": "user", "content": email}]
    if task == "t3":
        t2_json = json.dumps(t2 if t2 is not None else {}, ensure_ascii=False)
        user = f"Email:\n{email}\n\nVerdict: phishing\n\nIndicators (JSON):\n{t2_json}"
        return [{"role": "system", "content": _T3_SYS}, {"role": "user", "content": user}]
    raise ValueError(task)


# ----------------------------------------------------------------------------- parsers
def parse_t1(output: str):
    """Return "phishing", "legitimate", or None if unparseable."""
    o = output.strip().lower()
    m = re.search(r"\b(phishing|legitimate)\b", o)
    return m.group(1) if m else None


def parse_t2(output: str):
    """Return a schema-valid dict or None. Tolerates code fences and surrounding text."""
    s = output.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if validate_t2(obj) else None


def validate_t2(obj) -> bool:
    import jsonschema
    try:
        jsonschema.validate(obj, T2_SCHEMA)
        return True
    except jsonschema.ValidationError:
        return False


def parse_t3(output: str):
    s = output.strip()
    return s or None


# ----------------------------------------------------------------------------- metrics helpers
def bootstrap_ci(values, n_boot=1000, alpha=0.05, seed=SEED):
    """Empirical percentile bootstrap CI of the mean. Returns (mean, lo, hi, n). Never SEM / fixed-multiplier."""
    import numpy as np
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)])
    return float(v.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2))), int(len(v))


def normalize_url(u: str) -> str:
    u = u.strip().lower().rstrip(".,;:)>]\"'")
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")


def normalize_domain(d: str) -> str:
    d = d.strip().lower()
    d = re.sub(r"^https?://", "", d)
    d = re.sub(r"^www\.", "", d)
    return d.split("/")[0]
