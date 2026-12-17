"""Stage 4: Automated vLLM serving benchmarks (Quantization Scaling & Prefix Caching)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any

from openai import AsyncOpenAI
import requests

from src.data_prep import GSM8K_TEST_SPLIT_PATH, PROJECT_ROOT, load_or_create_gsm8k_test_split

SERVING_DIR = PROJECT_ROOT / "results" / "serving"
VLLM_BIN = str(Path(sys.executable).parent / "vllm")


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    xs = sorted(vals)
    return xs[min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))]


def _start_server(model_path: str, port: int, prefix_caching: bool, log_path: Path) -> tuple[subprocess.Popen, Any]:
    cmd = [
        VLLM_BIN, "serve", model_path, "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "auto", "--max-model-len", "4096", "--gpu-memory-utilization", "0.80",
        "--served-model-name", model_path,
    ]
    if not prefix_caching:
        cmd.append("--no-enable-prefix-caching")
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + 240.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {proc.returncode}; see {log_path}")
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2.0).status_code == 200:
                return proc, log_f
        except requests.RequestException:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"vllm serve health timeout for {model_path}")


def _stop_server(proc: subprocess.Popen, log_f: Any) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    log_f.close()
    time.sleep(3.0)


def _scrape_prefix_metrics(base_url: str) -> tuple[float, float]:
    hits, queries = 0.0, 0.0
    for line in requests.get(f"{base_url}/metrics", timeout=5.0).text.splitlines():
        if line.startswith("#") or not (m := re.search(r"([0-9eE.+\-]+)\s*$", line)):
            continue
        if line.startswith("vllm:prefix_cache_hits"):
            hits += float(m.group(1))
        elif line.startswith("vllm:prefix_cache_queries"):
            queries += float(m.group(1))
    return hits, queries


async def _run_gsm8k_async(base_url: str, model_name: str, questions: list[str], conc: int) -> dict[str, Any]:
    client = AsyncOpenAI(base_url=f"{base_url}/v1", api_key="EMPTY")
    sem = asyncio.Semaphore(conc)
    for q in questions[:3]:
        await client.chat.completions.create(
            model=model_name, messages=[{"role": "user", "content": q}], temperature=0.0, max_tokens=64
        )

    async def one(q: str) -> tuple[float, float, int]:
        async with sem:
            t0 = time.perf_counter()
            ttft, n_toks = None, 0
            stream = await client.chat.completions.create(
                model=model_name, messages=[{"role": "user", "content": q}],
                temperature=0.0, max_tokens=2048, stream=True, stream_options={"include_usage": True},
            )
            async for chunk in stream:
                if chunk.choices:
                    d = chunk.choices[0].delta
                    if (getattr(d, "content", None) or getattr(d, "reasoning_content", None)) and ttft is None:
                        ttft = time.perf_counter() - t0
                if chunk.usage and chunk.usage.completion_tokens:
                    n_toks = chunk.usage.completion_tokens
            e2e = time.perf_counter() - t0
            return (ttft if ttft is not None else e2e), e2e, max(1, n_toks)

    wall_t0 = time.perf_counter()
    res = await asyncio.gather(*(one(q) for q in questions))
    wall_s = time.perf_counter() - wall_t0
    await client.close()

    ttfts = [r[0] * 1000.0 for r in res]
    e2es = [r[1] for r in res]
    itls = [((r[1] - r[0]) * 1000.0) / max(1, r[2] - 1) for r in res]
    tot_toks = sum(r[2] for r in res)
    return {
        "concurrency": conc, "num_requests": len(questions), "total_output_tokens": tot_toks,
        "wall_time_s": round(wall_s, 3), "output_throughput_tok_s": round(tot_toks / wall_s, 2),
        "ttft_p50_ms": round(_pct(ttfts, 50), 2), "ttft_p99_ms": round(_pct(ttfts, 99), 2),
        "mean_itl_ms": round(sum(itls) / len(itls), 2),
        "mean_e2e_latency_s": round(sum(e2es) / len(e2es), 4),
        "p50_e2e_latency_s": round(_pct(e2es, 50), 4), "p99_e2e_latency_s": round(_pct(e2es, 99), 4),
    }


def run_workload_a(port: int = 8000, resume: bool = False) -> list[dict[str, Any]]:
    """Workload A: GSM8K serving scaling across Base, GRPO-BF16, FP8, and AWQ."""
    questions = [r["question"] for r in load_or_create_gsm8k_test_split(output_path=GSM8K_TEST_SPLIT_PATH)]
    models = [
        ("grpo_awq", str(PROJECT_ROOT / "checkpoints" / "caveman-rl-awq")),
        ("grpo_fp8", str(PROJECT_ROOT / "checkpoints" / "caveman-rl-fp8")),
        ("grpo_bf16", str(PROJECT_ROOT / "checkpoints" / "caveman-rl-bf16")),
        ("base", "Qwen/Qwen3-1.7B"),
    ]
    rows: list[dict[str, Any]] = []
    for tag, model_path in models:
        if tag != "base" and not Path(model_path).exists():
            continue
        if resume and all((SERVING_DIR / f"workload_a_{tag}_c{c}.json").exists() for c in (1, 8, 32)):
            rows.extend(json.loads((SERVING_DIR / f"workload_a_{tag}_c{c}.json").read_text()) for c in (1, 8, 32))
            continue
        proc, log_f = _start_server(model_path, port, True, SERVING_DIR / f"server_a_{tag}.log")
        try:
            for conc in (1, 8, 32):
                out_file = SERVING_DIR / f"workload_a_{tag}_c{conc}.json"
                if resume and out_file.exists():
                    rows.append(json.loads(out_file.read_text()))
                    continue
                row = asyncio.run(_run_gsm8k_async(f"http://127.0.0.1:{port}", model_path, questions, conc))
                row.update({"tag": tag, "model": model_path})
                rows.append(row)
                out_file.write_text(json.dumps(row, indent=2))
                print(f"[Workload A] {tag} c={conc}:", row)
        finally:
            _stop_server(proc, log_f)
    (SERVING_DIR / "workload_a_summary.json").write_text(json.dumps(rows, indent=2))
    return rows


def run_workload_b(port: int = 8000) -> list[dict[str, Any]]:
    """Workload B: Automatic Prefix Caching ON vs OFF on caveman-rl-awq."""
    awq_path = str(PROJECT_ROOT / "checkpoints" / "caveman-rl-awq")
    rows: list[dict[str, Any]] = []
    for mode, apc in (("off", False), ("on", True)):
        proc, log_f = _start_server(awq_path, port, apc, SERVING_DIR / f"server_b_{mode}.log")
        try:
            for conc in (1, 16):
                h0, q0 = _scrape_prefix_metrics(f"http://127.0.0.1:{port}")
                out_name = f"workload_b_{mode}_c{conc}.json"
                subprocess.run([
                    VLLM_BIN, "bench", "serve", "--backend", "openai", "--host", "127.0.0.1",
                    "--port", str(port), "--model", awq_path, "--dataset-name", "prefix_repetition",
                    "--prefix-repetition-prefix-len", "2048", "--prefix-repetition-suffix-len", "256",
                    "--prefix-repetition-num-prefixes", "4", "--prefix-repetition-output-len", "128",
                    "--num-prompts", "64", "--max-concurrency", str(conc), "--ignore-eos",
                    "--metric-percentiles", "50,95,99", "--save-result",
                    "--result-dir", str(SERVING_DIR), "--result-filename", out_name,
                ], check=True)
                h1, q1 = _scrape_prefix_metrics(f"http://127.0.0.1:{port}")
                dh, dq = max(0.0, h1 - h0), max(0.0, q1 - q0)
                hit_pct = round(100.0 * dh / dq, 2) if dq > 0 else 0.0
                data = json.loads((SERVING_DIR / out_name).read_text())
                data.update({
                    "prefix_cache_mode": mode, "max_concurrency": conc,
                    "prefix_cache_hits_delta": dh, "prefix_cache_queries_delta": dq,
                    "prefix_cache_hit_rate_pct": hit_pct,
                })
                (SERVING_DIR / out_name).write_text(json.dumps(data, indent=2))
                rows.append(data)
                print(f"[Workload B] APC={mode} c={conc}: hit={hit_pct}%, ttft={data.get('median_ttft_ms')}ms")
        finally:
            _stop_server(proc, log_f)
    (SERVING_DIR / "workload_b_summary.json").write_text(json.dumps(rows, indent=2))
    return rows


def main() -> None:
    SERVING_DIR.mkdir(parents=True, exist_ok=True)
    p = argparse.ArgumentParser()
    p.add_argument("--workload", choices=["all", "a", "b"], default="all")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.workload in ("all", "a"):
        run_workload_a(port=args.port, resume=args.resume)
    if args.workload in ("all", "b"):
        run_workload_b(port=args.port)


if __name__ == "__main__":
    main()
