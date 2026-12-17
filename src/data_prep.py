"""Dataset inspection, deterministic splits, and Qwen3 chat formatting helpers."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
from typing import Any

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer

from src.rewards import extract_numeric_answer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
GSM8K_TEST_SPLIT_PATH = RESULTS_DIR / "gsm8k_test_200.json"

BASE_MODEL_ID = "Qwen/Qwen3-1.7B"


def load_or_create_gsm8k_test_split(
    num_samples: int = 200,
    seed: int = 42,
    output_path: Path = GSM8K_TEST_SPLIT_PATH,
) -> list[dict[str, Any]]:
    """Load or deterministically create the fixed 200-problem GSM8K held-out split."""
    if output_path.exists():
        data = json.loads(output_path.read_text())
        if len(data) == num_samples:
            return data

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    indices = random.Random(seed).sample(range(len(ds)), num_samples)
    records: list[dict[str, Any]] = []
    for idx in indices:
        row = ds[idx]
        gold = extract_numeric_answer(row["answer"], allow_fallback=False)
        if gold is None:
            raise ValueError(f"Failed to parse gold answer for GSM8K test idx={idx}: {row['answer']}")
        records.append({
            "index": idx,
            "question": row["question"].strip(),
            "answer": row["answer"].strip(),
            "ground_truth": gold,
        })
    output_path.write_text(json.dumps(records, indent=2))
    return records


def build_sft_dataset(num_samples: int = 1000, seed: int = 42, max_chars: int = 1500) -> Dataset:
    """Pull clean <think>...</think> caveman examples with zero system prompt."""
    ds = load_dataset("catsaresupercool/synthetic-caveman-thinking", split="train")
    clean_rows: list[dict[str, Any]] = []
    bad_phrases = ("can't answer", "incomplete", "provide complete problem", "provide problem again")

    for row in ds:
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()
        if not q or len(a) > max_chars or "<think>" not in a or "</think>" not in a:
            continue
        think_body = a.split("</think>")[0].split("<think>")[-1].strip()
        ans_body = a.split("</think>")[-1].strip()
        if len(think_body) < 15 or not ans_body:
            continue
        if any(phrase in a.lower() for phrase in bad_phrases):
            continue
        if (
            len(ans_body) <= 90
            and not re.search(r"\*\*([A-Da-d]|yes|no|i+)\*\*|\([a-d]|[ivx]+\)", ans_body)
            and not re.search(r"[A-D]:|Generate a sentence", q)
        ):
            num = extract_numeric_answer(a, allow_fallback=True)
            if num is not None:
                a = f"<think>\n{think_body}\n</think>\n\n#### {num}"
        clean_rows.append({
            "prompt": [{"role": "user", "content": q}],
            "completion": [{"role": "assistant", "content": a}],
        })

    if len(clean_rows) > num_samples:
        clean_rows = random.Random(seed).sample(clean_rows, num_samples)
    return Dataset.from_list(clean_rows)


def build_grpo_dataset(num_samples: int = 1800, seed: int = 42) -> Dataset:
    """Build GSM8K train prompt dataset with ground-truth numeric targets."""
    ds = load_dataset("openai/gsm8k", "main", split="train")
    indices = random.Random(seed).sample(range(len(ds)), min(num_samples, len(ds)))
    rows: list[dict[str, Any]] = []
    for idx in indices:
        row = ds[idx]
        gold = extract_numeric_answer(row["answer"], allow_fallback=False)
        if gold is None:
            continue
        rows.append({
            "prompt": [{"role": "user", "content": row["question"].strip()}],
            "ground_truth": gold,
        })
    return Dataset.from_list(rows)


def build_awq_calibration_texts(
    tokenizer_path: str = BASE_MODEL_ID,
    num_samples: int = 256,
    seed: int = 42,
) -> list[str]:
    """Create 256 formatted GSM8K + caveman chat texts for AWQ calibration."""
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    sft_ds = build_sft_dataset(num_samples=num_samples // 2, seed=seed)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="train")
    gsm_indices = random.Random(seed + 1).sample(range(len(gsm_ds)), num_samples - len(sft_ds))

    texts: list[str] = []
    for row in sft_ds:
        msgs = row["prompt"] + row["completion"]
        texts.append(tok.apply_chat_template(msgs, tokenize=False))
    for idx in gsm_indices:
        row = gsm_ds[idx]
        gold = extract_numeric_answer(row["answer"], allow_fallback=False) or ""
        msgs = [
            {"role": "user", "content": row["question"].strip()},
            {"role": "assistant", "content": f"<think>\n{row['answer'].split('####')[0].strip()}\n</think>\n\n#### {gold}"},
        ]
        texts.append(tok.apply_chat_template(msgs, tokenize=False))
    random.Random(seed).shuffle(texts)
    return texts[:num_samples]


def main() -> None:
    test_rows = load_or_create_gsm8k_test_split()
    sft_ds = build_sft_dataset()
    grpo_ds = build_grpo_dataset()
    summary = {
        "gsm8k_test_count": len(test_rows),
        "gsm8k_test_sample_indices": [r["index"] for r in test_rows[:10]],
        "sft_count": len(sft_ds),
        "grpo_count": len(grpo_ds),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "data_prep_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
