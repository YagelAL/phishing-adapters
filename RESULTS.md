# Results

Validation subset: the first 200 rows of the validation split (n=200; 46 phishing, 154 legit). All CIs are percentile bootstrap (1000 resamples). Gold numbers are in their own section below. Test split numbers are not in this file. Raw metrics: `reports/val/`.

## Systems
- A: Granite 3.3 2B base, no adapters.
- B: Granite 3.3 2B + three LoRA adapters (classify, extract, summarize), routed on one vLLM server.
- C: gpt-oss-120b, reasoning effort medium, one 80 GB A100.
- Judge for the summary score: Mistral-Small-3.2-24B-Instruct-2506, quantized to fp8 (the bf16 build does not fit the 46 GB GPU used for A and B). Same judge setting for A, B and C.

## T1 classify (n=200)
| System | F1 | Accuracy | Precision | Recall |
|---|---|---|---|---|
| A | 0.623 [0.508, 0.715] | 0.770 [0.705, 0.825] | 0.500 [0.385, 0.612] | 0.826 [0.708, 0.927] |
| B | 0.966 [0.921, 1.000] | 0.985 [0.965, 1.000] | 1.000 [1.000, 1.000] | 0.935 [0.854, 1.000] |
| C | 0.824 [0.735, 0.896] | 0.910 [0.865, 0.945] | 0.750 [0.629, 0.855] | 0.913 [0.827, 0.981] |

## T3 summary, judged 1 to 5
| System | Judge score | Valid 2-3 sentences | n summaries |
|---|---|---|---|
| A | 3.54 [3.25, 3.82] | 0.80 | 76 |
| B | 4.40 [4.14, 4.63] | 0.93 | 43 |
| C | 4.80 [4.64, 4.93] | 0.93 | 56 |

The summaries are for emails each system itself predicted as phishing, so n differs per system.

## T2 extract
On validation there is no reference, so only parse validity is reported: A 0.987 (n=76), B 0.977 (n=43), C 1.000 (n=56). Field-F1 against references needs the gold set (open). During training B's T2 adapter scored field-F1 0.529 on the synthetic validation references, below the 0.80 gate.

## Latency, seconds per email (end to end, single stream, n=200)
| System | p50 | p95 | mean |
|---|---|---|---|
| A | 0.058 | 2.999 | 0.858 |
| B | 0.080 | 2.280 | 0.518 |
| C | 0.519 | 5.611 | 1.656 |

Adapter switching overhead on one server (200 calls per arm): p50 difference 0.33 ms (95% CI -0.42 to +0.46).

## Cost per 1000 emails (modeled, not billed)
Cost = mean latency x 1000 x 1 GPU x hourly rate. Rates: $1.39 (RunPod A100 SXM, Community Cloud) and $2.19 (Secure Cloud), from https://www.runpod.io/gpu-cloud/pricing. These were read from search snippets and not confirmed on the page. The same single-GPU time basis is used for all three systems, so the comparison ignores that C needs an 80 GB GPU while A and B fit on a smaller one.

| System | GPU hours per 1000 | At $1.39 | At $2.19 |
|---|---|---|---|
| A | 0.238 | $0.33 | $0.52 |
| B | 0.144 | $0.20 | $0.31 |
| C | 0.460 | $0.64 | $1.01 |

## Gold set (n=34: 27 phishing, 7 legit)
Human-reviewed rows only: the 34 rows the user marked OK from a 150-row candidate set. References for T2 and T3 are Qwen3-30B-A3B pre-labels that the user checked. Raw metrics: `reports/gold/`.

| System | T1 F1 | T1 accuracy | T2 field-F1 (oracle) | T2 exact match | T2 sender exact | T3 judge (n) |
|---|---|---|---|---|---|---|
| A | 0.926 [0.840, 0.983] | 0.882 [0.765, 0.971] | 0.255 [0.154, 0.362] | 0.000 | 0.259 | 4.19 [3.78, 4.52] (27) |
| B | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.593 [0.483, 0.684] | 0.148 [0.037, 0.296] | 0.778 | 4.15 [3.78, 4.48] (27) |
| C | 0.962 [0.898, 1.000] | 0.941 [0.853, 1.000] | 0.378 [0.258, 0.498] | 0.111 [0.000, 0.259] | 0.556 | 4.92 [4.80, 5.00] (25) |

- T2 oracle means each system extracts from the email directly (n=27 phishing emails). End-to-end T2 after routing is in `*_t2.json` (A 0.262 n=25, B 0.598 n=27, C 0.416 n=25).
- T3 valid 2 to 3 sentences: A 0.667, B 0.815, C 0.960.
- B's T2 field-F1 is 0.593, below the 0.80 target. B beats C on T2 here because the T2 adapter was trained on the same output format as the references, which are themselves Qwen outputs.
- With n=34, B's perfect T1 has a degenerate CI and only means no error on these 34 rows.
- Mean latency on gold is higher than on validation (A 1.90 s, B 1.50 s, C 4.31 s) because 27 of 34 emails are phishing, so most go through all three steps.

## Limitations
- T1 is near saturated for B (accuracy 0.985, precision 1.000), and the benchmark script flags a T1 metric above 0.99 as suspiciously high. Shortcut check on the same 200 rows (`src/check_t1_shortcut.py`): a TF-IDF + logistic regression baseline reaches F1 0.915, so the task is easy on bag-of-words alone and B's 0.966 is only 0.05 above it. A format-only baseline (length, case, URL, HTML, non-ASCII features) reaches F1 0.431, so no simple style shortcut separates the classes. 19 of 200 validation rows (14 phishing) have a training neighbor at Jaccard >= 0.5, a mild near-duplicate overlap below the dedup threshold of 0.8. Read T1 as "separates these two groups on this data", not general phishing detection.
- Labels: the T1 label comes from the dataset. Some label-0 rows look suspicious on review, so there is label noise.
- T2 and T3 references on training data are Qwen3-30B-A3B outputs, not human truth. Human review covered 34 gold rows only, and the T2 and T3 references on gold are the user-checked Qwen pre-labels.
- n is small: 200 validation rows (46 phishing). CIs are wide, and the T3 comparison rests on 43 to 76 summaries.
- The judge is an LLM, quantized to fp8. It was not calibrated against human scores.
- Cost is modeled from measured latency and quoted list rates, not billed, and the rates are unconfirmed.
- System C answers were taken from the final channel through vLLM's reasoning parser.

## Open items
- Test split (811 rows) was not run.
- Offline W&B runs for the gold phases are not synced to the cloud project.
- T2 quality is below the 0.80 target (fuzzy cue matching and more training rows would be next).
