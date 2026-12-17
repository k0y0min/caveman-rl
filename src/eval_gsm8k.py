"""Unified GSM8K evaluator for base, SFT, GRPO, FP8, and AWQ checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from src.data_prep import GSM8K_TEST_SPLIT_PATH, load_or_create_gsm8k_test_split
from src.rewards import (
    compute_filler_density,
    extract_numeric_answer,
    numbers_match,
    split_think_and_answer,
)


def evaluate_model(
    model_path: str,
    output_path: Path,
    max_tokens: int = 2048,
    max_model_len: int = 2560,
    kv_cache_gb: float = 4.0,
    seed: int = 42,
) -> dict:
    """Evaluate a checkpoint on the fixed 200-problem GSM8K split via vLLM."""
    records = load_or_create_gsm8k_test_split(output_path=GSM8K_TEST_SPLIT_PATH)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": r["question"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for r in records
    ]

    llm = LLM(
        model=model_path,
        dtype="auto",
        max_model_len=max_model_len,
        kv_cache_memory_bytes=int(kv_cache_gb * (1024**3)),
        seed=seed,
    )
    try:
        # Warmup 1 request so compilation/warmup isn't billed to latency
        llm.generate(prompts[:1], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens))
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    correct = 0
    truncated = 0
    total_toks, think_toks, ans_toks, fillers = [], [], [], []
    predictions = []

    for rec, out in zip(records, outputs, strict=True):
        gen = out.outputs[0]
        text = gen.text
        n_total = len(gen.token_ids)
        think_text, ans_text, _ = split_think_and_answer(text)
        n_think = len(tokenizer.encode(think_text, add_special_tokens=False)) if think_text else 0
        n_ans = len(tokenizer.encode(ans_text, add_special_tokens=False)) if ans_text else 0
        pred = extract_numeric_answer(text, allow_fallback=True)
        is_ok = numbers_match(pred, rec["ground_truth"])

        correct += int(is_ok)
        truncated += int(gen.finish_reason == "length")
        total_toks.append(n_total)
        think_toks.append(n_think)
        ans_toks.append(n_ans)
        fillers.append(compute_filler_density(text))
        predictions.append({
            "index": rec["index"],
            "ground_truth": rec["ground_truth"],
            "prediction": pred,
            "correct": is_ok,
            "total_tokens": n_total,
            "think_tokens": n_think,
            "answer_tokens": n_ans,
            "finish_reason": gen.finish_reason,
            "response": text,
        })

    n = len(records)
    metrics = {
        "model": model_path,
        "num_samples": n,
        "correct": correct,
        "pass_at_1": round(100.0 * correct / n, 2),
        "truncated_count": truncated,
        "avg_total_tokens": round(sum(total_toks) / n, 2),
        "avg_think_tokens": round(sum(think_toks) / n, 2),
        "avg_answer_tokens": round(sum(ans_toks) / n, 2),
        "avg_filler_density": round(sum(fillers) / n, 4),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "mean_latency_s": round(elapsed_s / n, 4),
        "total_eval_s": round(elapsed_s, 2),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2))
    preds_path = output_path.with_name(output_path.stem.replace("eval_", "preds_") + ".json")
    preds_path.write_text(json.dumps(predictions, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="HF repo id or local checkpoint path")
    parser.add_argument("--output", required=True, help="Output JSON path, e.g. results/eval_base.json")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=2560)
    parser.add_argument("--kv-cache-gb", type=float, default=4.0)
    args = parser.parse_args()
    evaluate_model(
        model_path=args.model,
        output_path=Path(args.output),
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        kv_cache_gb=args.kv_cache_gb,
    )


if __name__ == "__main__":
    main()
