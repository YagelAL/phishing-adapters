# Multi-Adapter Phishing Triage with LoRA

Python | Hugging Face PEFT | LoRA | vLLM | Granite | Qwen3 | gpt-oss | SLURM/HPC | Weights & Biases

Training one LoRA adapter per triage task (classify, extract, summarize) on Granite 3.3 2B. Serving all adapters on one base model with vLLM multi-LoRA, routing each step to the right adapter. Generating synthetic data with Qwen3 and benchmarking against gpt-oss-120b on accuracy, latency, and cost.

Status: work in progress. Adapters trained and served; the gpt-oss-120b benchmark has not run yet. See RESULTS.md when available.
