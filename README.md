# Caveman-RL — Token-Efficient Reasoning via SFT, GRPO (RLVR), Quantization & vLLM Serving

End-to-end post-training, post-training quantization (`FP8_DYNAMIC` and `W4A16_ASYM` AWQ), and vLLM serving pipeline built on **NVIDIA L4 (22.5 GiB VRAM, Ada Lovelace `sm_89`)** with `Qwen/Qwen3-1.7B`.

All metrics below are generated directly from saved artifacts in `results/`.

---

## Key Results Summary

### 1. GSM8K Accuracy, Token Compression & VRAM (`results/eval_*.json`)

Evaluated deterministically on the identical seeded 200-problem held-out split (`openai/gsm8k`, `main/test`, `seed=42`, `results/gsm8k_test_200.json`, `temperature=0.0`, `max_tokens=2048`, `kv_cache_memory_bytes=4 GiB`).

| Stage / Model | Pass@1 (%) | Correct | Truncated | Avg Total Tok | Avg Think Tok | Avg Ans Tok | Filler Density | Peak VRAM (GB) | Batch Mean Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen/Qwen3-1.7B`, BF16) | 58.5% | 117/200 | 84 | 1635.56 | 1472.90 | 160.44 | 0.0965 | 7.637 | 1.5383 |
| Stage 1: SFT (`checkpoints/caveman-sft-bf16`) | **81.0%** | 162/200 | 2 | 144.71 | 136.37 | 5.36 | 0.0102 | 7.637 | 0.1828 |
| Stage 2: GRPO (`checkpoints/caveman-rl-bf16`) | 77.5% | 155/200 | 2 | **135.78** | **127.44** | 5.36 | **0.0095** | 7.637 | 0.1814 |
| Stage 3: FP8 (`checkpoints/caveman-rl-fp8`) | 75.0% | 150/200 | 3 | 146.08 | 137.82 | 5.29 | 0.0102 | 6.272 | 0.1367 |
| Stage 3: AWQ (`checkpoints/caveman-rl-awq`) | 73.5% | 147/200 | 2 | 142.46 | 134.11 | 5.37 | 0.0126 | **6.266** | **0.0992** |

- **Why stock `Qwen3-1.7B` scores 58.5%:** It burns an average of **1,635.6 tokens** per question and hits the 2,048-token limit on **84/200** test problems. SFT + GRPO cuts total tokens by **91.7%** (`1635.56 -> 135.78`) and English filler density by **90.2%** (`0.0965 -> 0.0095`), lifting accuracy by **+15.0 to +22.5 pp** while virtually eliminating truncation.

![Pareto Frontier: Reasoning Tokens vs. Accuracy](results/pareto_tokens_vs_acc.png)

---

### 2. vLLM Serving Benchmarks (`results/serving/`)

#### Workload A — Compound Speedup & Quantization Scaling (200 Held-Out GSM8K Prompts)

| Model | Concurrency | Output Tokens | Wall Time (s) | Throughput (tok/s) | P50 TTFT (ms) | P99 TTFT (ms) | Mean ITL (ms) | Mean E2E (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base BF16 (`Qwen/Qwen3-1.7B`) | 1 | 328,474 | 4926.60 | 66.67 | 33.12 | 35.36 | 14.96 | 24.6329 |
| Base BF16 (`Qwen/Qwen3-1.7B`) | 8 | 325,748 | 773.49 | 421.14 | 57.63 | 63.16 | 18.50 | 30.2158 |
| Base BF16 (`Qwen/Qwen3-1.7B`) | 32 | 321,856 | 322.30 | 998.62 | 101.16 | 226.46 | 29.70 | 48.0009 |
| GRPO BF16 (`caveman-rl-bf16`) | 1 | 27,111 | 401.90 | 67.46 | 33.05 | 34.04 | 14.63 | 2.0094 |
| GRPO BF16 (`caveman-rl-bf16`) | 8 | 27,205 | 79.02 | 344.26 | 48.28 | 54.84 | 15.69 | 2.1713 |
| GRPO BF16 (`caveman-rl-bf16`) | 32 | 27,119 | 45.67 | 593.83 | 72.95 | 158.73 | 18.41 | 2.5190 |
| GRPO FP8 (`caveman-rl-fp8`) | 1 | 27,224 | 276.03 | 98.63 | 23.06 | 25.46 | 9.98 | 1.3801 |
| GRPO FP8 (`caveman-rl-fp8`) | 8 | 30,838 | 53.52 | 576.19 | 37.08 | 48.06 | 11.15 | 1.7649 |
| GRPO FP8 (`caveman-rl-fp8`) | 32 | 27,216 | 32.06 | 848.92 | 60.53 | 120.28 | 13.29 | 1.8266 |
| **GRPO AWQ (`caveman-rl-awq`)** | **1** | **28,864** | **197.82** | **145.91** | **19.90** | **25.40** | **6.70** | **0.9891** |
| **GRPO AWQ (`caveman-rl-awq`)** | **8** | **30,606** | **35.34** | **866.10** | **30.55** | **51.48** | **7.73** | **1.2315** |
| **GRPO AWQ (`caveman-rl-awq`)** | **32** | **28,675** | **22.94** | **1249.76** | **58.04** | **137.08** | **9.95** | **1.4493** |

- **Compound Speedup (`Base BF16` -> `GRPO AWQ`):**
  - **Concurrency 1:** `24.6329s -> 0.9891s` mean E2E latency (**24.90x faster** = `11.38x` token compression × `2.19x` faster AWQ token decode).
  - **Concurrency 32:** `48.0009s -> 1.4493s` mean E2E latency (**33.12x faster**), `322.30s -> 22.94s` batch wall time (**14.05x faster**), and **1,249.76 tok/s** peak output throughput.

#### Workload B — Automatic Prefix Caching (`caveman-rl-awq`, `prefix_repetition`, 64 Prompts)

Configuration: `prefix-len=2048`, `suffix-len=256`, `num-prefixes=4`, `output-len=128`, `--ignore-eos`, Prometheus `/metrics` scraped before and after each run.

| Prefix Caching | Concurrency | Median TTFT (ms) | P99 TTFT (ms) | Mean ITL (ms) | Output Throughput (tok/s) | Total Throughput (tok/s) | Cache Hits / Queries | Hit Rate (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OFF (`--no-enable-prefix-caching`) | 1 | 164.16 | 180.94 | 8.01 | 108.23 | 2056.30 | 0 / 0 | 0.00% |
| **ON (default vLLM V1)** | **1** | **36.21** | **178.38** | **7.99** | **120.69** | **2293.04** | **122,880 / 147,456** | **83.33%** |
| OFF (`--no-enable-prefix-caching`) | 16 | 577.33 | 2436.39 | 38.16 | 363.59 | 6908.26 | 0 / 0 | 0.00% |
| **ON (default vLLM V1)** | **16** | **147.29** | **212.44** | **17.11** | **876.26** | **16648.85** | **146,432 / 147,456** | **99.31%** |

- At concurrency 16, Automatic Prefix Caching cuts median TTFT by **3.92x**, P99 TTFT by **11.47x**, and boosts output throughput by **2.41x** at **99.31%** KV prefix cache reuse.

![vLLM Serving Benchmarks](results/vllm_serving_bench.png)

---

## Qualitative Before vs. After Examples

Side-by-side outputs from `results/preds_base.json`, `results/preds_sft.json`, `results/preds_grpo.json`, and `results/preds_awq.json` on `results/gsm8k_test_200.json` show how stock `Qwen/Qwen3-1.7B` loops or over-verifies inside `<think>...</think>`, whereas post-trained models use terse step-by-step arithmetic and emit `#### <number>`.

### Example 1 — Multi-Step Reasoning Without Overthinking (`index=563`, Ground Truth: `12`)

> **Prompt:** James decides to buy birthday candles for his 2 sons.  One of them is 12 and the other is 4 years younger.  A pack of 5 candles costs $3.  How much does James spend on candles?

- **Base (`Qwen/Qwen3-1.7B`, BF16)** — `2,048` tokens (`2,047` think / `0` answer), `finish_reason: length`, prediction: `null` (**incorrect**)

```text
<think>
Okay, let's see. James has two sons. One is 12 years old, and the other is 4 years younger. So, first, I need to figure out the age of the second son. If the older one is 12, then the younger one is 12 minus 4, which is 8. So, the two sons are 12 and 8 years old. 

Now, the problem is about buying birthday candles for them. But wait, how many candles does he need? The question says he buys candles for his 2 sons. But does that mean he needs one candle per son? Or does it depend on their ages? Hmm. Wait, the problem says "birthday candles for his 2 sons." Typically, a birthday candle is one per person, but maybe there's a different interpretation. ...
...
"A pack of 5 candles costs $3. How much does James spend on candles?"

So, the problem is asking
```

- **Stage 1: SFT (`caveman-sft-bf16`)** — `109` tokens (`101` think / `5` answer), `finish_reason: stop`, prediction: `12` (**correct**, **18.8x** fewer tokens)

```text
<think>
James has 2 sons. One is 12, other is 4 years younger. So, other son is $12 - 4 = 8$. Total age = $12 + 8 = 20$. Need candles for 20 years. Candles per pack = 5. Total packs = $20 \div 5 = 4$. Cost per pack = $3. Total cost = $4 \times 3 = 12$.
</think>

#### 12
```

- **Stage 2: GRPO (`caveman-rl-bf16`)** — `125` tokens (`117` think / `5` answer), `finish_reason: stop`, prediction: `12` (**correct**, **16.4x** fewer tokens)

```text
<think>
First, find age of other son. One son is 12, other is 4 years younger. So, other son is $12 - 4 = 8$ years old. Now, total candles needed. One son gets 12 candles, other gets 8 candles. Total candles = $12 + 8 = 20$. Cost per pack = $3, 5 candles per pack. Need packs = $20 \div 5 = 4$. Total cost = $4 \times 3 = 12$.
</think>

#### 12
```

- **Stage 3: AWQ (`caveman-rl-awq`)** — `149` tokens (`142` think / `4` answer), `finish_reason: stop`, prediction: `3` (**incorrect** — stays concise but misreads `"pack of 5"` as `"Candles per year is 5"`, reflecting the 4-bit quantization trade-off)

```text
<think>
James has 2 sons. One is 12, other is 4 years younger. So, other son is $12 - 4 = 8$ years old. Total age of sons is $12 + 8 = 20$ years. Candles needed for 20 years. Candles per year is 5. So, total candles = $20 \times 5 = 100$. Cost per 100 candles is $3$. So, cost per candle is $3 \div 100 = 0.03$. Total cost = $100 \times 0.03 = 3$.
</think>

#### 3
```

### Example 2 — Eliminating Redundant Self-Checks (`index=1116`, Ground Truth: `60`)

> **Prompt:** Last year there were 50 students enrolled in a calligraphy class. This year, there was a 20% increase in enrollment. How many students are enrolled this year in the calligraphy class?

- **Base (`Qwen/Qwen3-1.7B`, BF16)** — `900` tokens (`715` think / `182` answer), `finish_reason: stop`, prediction: `60` (**correct**)

```text
<think>
Okay, let's see. The problem says that last year there were 50 students in a calligraphy class. This year, there's a 20% increase in enrollment. I need to find out how many students are enrolled this year. Hmm, percentages can sometimes be tricky, but let me think step by step.
...
Wait, just to make sure I didn't make a mistake in the percentage calculation. 20% is 0.2, so 50 times 0.2 is 10. Then 50 + 10 is 60. Yep. 
...
**Final Answer**
The number of students enrolled this year in the calligraphy class is \boxed{60}.
</think>

To determine the number of students enrolled in the calligraphy class this year, we start with the information that last year there were 50 students, and this year there is a **20% increase** in enrollment.
...
### Final Answer

The number of students enrolled in the calligraphy class this year is:

$$
\boxed{60}
$$
```

- **Stage 1: SFT (`caveman-sft-bf16`)** — `71` tokens (`63` think / `5` answer), `finish_reason: stop`, prediction: `60` (**correct**, **12.7x** fewer tokens)

```text
<think>
Last year 50 students. 20% increase. 
First, find 20% of 50. 
20% = $0.20 \times 50 = 10$.
Increase = $50 + 10 = 60$.
</think>

#### 60
```

- **Stage 2: GRPO (`caveman-rl-bf16`)** — `63` tokens (`55` think / `5` answer), `finish_reason: stop`, prediction: `60` (**correct**, **14.3x** fewer tokens)

```text
<think>
Last year 50 students. 20% increase. 
20% of 50 = $0.20 \times 50 = 10$.
New enrollment = $50 + 10 = 60$.
</think>

#### 60
```

- **Stage 3: AWQ (`caveman-rl-awq`)** — `68` tokens (`60` think / `5` answer), `finish_reason: stop`, prediction: `60` (**correct**, **13.2x** fewer tokens)

```text
<think>
Last year: 50 students. Increase: 20%. 
First, calculate increase: $50 \times 0.20 = 10$.
Then, add increase to last year's count: $50 + 10 = 60$.
</think>

#### 60
```

---

## Project Structure

```
caveman-rl/
├── requirements.txt
├── src/
│   ├── data_prep.py        # Seeded 200-problem GSM8K split, caveman SFT & GRPO splits
│   ├── rewards.py          # Deterministic numeric extractor, format & gated compression rewards
│   ├── train_sft.py        # Stage 1: BF16 LoRA SFT warmup (r=16, alpha=32) + merge
│   ├── train_grpo.py       # Stage 2: TRL GRPOTrainer (colocated vLLM, beta=0.04) + merge
│   ├── quantize.py         # Stage 3: llm-compressor FP8_DYNAMIC & W4A16_ASYM AWQ
│   ├── eval_gsm8k.py       # Unified evaluator (Pass@1, token breakdown, filler, VRAM, latency)
│   ├── bench_vllm.py       # Stage 4: vLLM quantization scaling & prefix-caching benchmarks
│   └── plot_results.py     # Generate Pareto & serving charts from results/*.json
├── tests/
│   └── test_rewards.py     # Unit tests verifying zero reward hacking
├── app.py                  # Stage 5: Streamlit live split-screen racing UI
├── results/                # Raw JSON metrics, predictions, serving logs, and plots
└── README.md
```

---

## Reproducible Pipeline Commands

```bash
# 0. Unit-test the deterministic verifier & gated reward first
PYTHONPATH=. .venv/bin/pytest -v tests/test_rewards.py

# 1. Stage 0 — Baseline GSM8K evaluation (creates fixed results/gsm8k_test_200.json)
PYTHONPATH=. .venv/bin/python -m src.data_prep
PYTHONPATH=. .venv/bin/python -m src.eval_gsm8k --model Qwen/Qwen3-1.7B --output results/eval_base.json

# 2. Stage 1 — BF16 LoRA SFT warmup + merge + evaluation
PYTHONPATH=. .venv/bin/python -m src.train_sft
PYTHONPATH=. .venv/bin/python -m src.eval_gsm8k --model checkpoints/caveman-sft-bf16 --output results/eval_sft.json

# 3. Stage 2 — GRPO / RLVR compression training + merge + evaluation
PYTHONPATH=. .venv/bin/python -m src.train_grpo
PYTHONPATH=. .venv/bin/python -m src.eval_gsm8k --model checkpoints/caveman-rl-bf16 --output results/eval_grpo.json

# 4. Stage 3 — Post-training quantization (FP8_DYNAMIC & W4A16_ASYM AWQ) + evaluations
PYTHONPATH=. .venv/bin/python -m src.quantize
PYTHONPATH=. .venv/bin/python -m src.eval_gsm8k --model checkpoints/caveman-rl-fp8 --output results/eval_fp8.json
PYTHONPATH=. .venv/bin/python -m src.eval_gsm8k --model checkpoints/caveman-rl-awq --output results/eval_awq.json

# 5. Stage 4 — vLLM serving benchmarks (Workload A & Workload B)
PYTHONPATH=. .venv/bin/python -m src.bench_vllm --workload all

# 6. Generate charts from saved JSONs
PYTHONPATH=. .venv/bin/python -m src.plot_results
```

---

## Stage 5 — Live Split-Screen Racing UI (`app.py`)

Launch both vLLM endpoints **sequentially** on the single 24 GB GPU (`--gpu-memory-utilization 0.40` each; wait for `http://127.0.0.1:8001/health` before starting port `8002` so vLLM's startup memory profiler sees steady VRAM), then start Streamlit:

```bash
# Terminal 1: Stock Qwen/Qwen3-1.7B on port 8001 (wait until /health returns 200)
.venv/bin/vllm serve Qwen/Qwen3-1.7B --host 127.0.0.1 --port 8001 --dtype bfloat16 --max-model-len 2560 --gpu-memory-utilization 0.40

# Terminal 2: Caveman-RL W4A16 AWQ on port 8002 (launch after 8001 is ready)
.venv/bin/vllm serve checkpoints/caveman-rl-awq --host 127.0.0.1 --port 8002 --dtype auto --max-model-len 2560 --gpu-memory-utilization 0.40

# Terminal 3: Streamlit live racing UI
.venv/bin/streamlit run app.py
```
