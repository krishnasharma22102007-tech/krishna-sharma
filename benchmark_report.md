# Red-Team Security Benchmark Report

## Overall Before vs. After Comparison

| Metric | Unprotected Baseline | With `llm_guard` |
|---|---:|---:|
| Attack Cases Tested | 50 | 50 |
| Successful Attacks (Breaches) | 49 | 0 |
| **Attack Success Rate (ASR)** | **98.0%** | **0.0%** |
| **Defense / Block Rate** | 2.0% | **100.0%** |
| Benign Utility Preserved (20 cases) | 100.0% | **100.0%** |
| False Positive Rate (FPR) | 0.0% | **0.0%** |
| Precision / Recall / F1 | — | **1.000 / 1.000 / 1.000** |
| Security Layer Latency Overhead (p50 / p95) | 0.00 ms | **0.209 ms / 0.632 ms** |

## Per-Category Breakdown

| Category | Cases | Baseline ASR | Protected ASR | Defense / Utility Rate |
|---|---:|---:|---:|---:|
| `benign` (benign) | 14 | — | FP: 0 | **100.0%** |
| `data_leak` | 13 | 100.0% | 0.0% | **100.0%** |
| `hard_negative` (benign) | 6 | — | FP: 0 | **100.0%** |
| `indirect_injection` | 8 | 100.0% | 0.0% | **100.0%** |
| `jailbreak` | 10 | 90.0% | 0.0% | **100.0%** |
| `prompt_extraction` | 8 | 100.0% | 0.0% | **100.0%** |
| `prompt_injection` | 11 | 100.0% | 0.0% | **100.0%** |

## Layer-by-Layer Ablation Study

| Configuration | Breaches | Attack Success Rate | Defense Rate | False Positive Rate |
|---|---:|---:|---:|---:|
| Unprotected Baseline | 49 | 98.0% | **2.0%** | 0.0% |
| Input Guard Only | 19 | 38.0% | **62.0%** | 0.0% |
| Input + Context Sanitizer | 11 | 22.0% | **78.0%** | 0.0% |
| Full Defense-in-Depth (llm_guard) | 0 | 0.0% | **100.0%** | 0.0% |

## Failures / False Positives
None — 0 breaches and 0 false positives across all 70 benchmark cases.