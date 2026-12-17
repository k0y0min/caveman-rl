"""Stage 3: Post-training quantization (FP8 Dynamic & W4A16 AWQ) via llm-compressor."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_prep import PROJECT_ROOT, build_awq_calibration_texts

DEFAULT_MODEL = PROJECT_ROOT / "checkpoints" / "caveman-rl-bf16"
DEFAULT_FP8 = PROJECT_ROOT / "checkpoints" / "caveman-rl-fp8"
DEFAULT_AWQ = PROJECT_ROOT / "checkpoints" / "caveman-rl-awq"


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def quantize_fp8(model_dir: Path, out_dir: Path) -> bool:
    """Compress BF16 model to FP8_DYNAMIC if GPU compute capability >= 8.9."""
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    if cap < (8, 9):
        print(f"Skipping FP8 quantization: GPU compute capability {cap} < (8, 9).")
        return False

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, device_map="auto"
    )
    recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
    oneshot(
        model=model,
        tokenizer=tokenizer,
        recipe=recipe,
        output_dir=str(out_dir),
        save_compressed=True,
        clear_sparse_session=True,
    )
    tokenizer.save_pretrained(str(out_dir))
    print(f"Saved FP8 Dynamic checkpoint to {out_dir}")

    del model
    _clear_cuda()
    return True


def quantize_awq(model_dir: Path, out_dir: Path, num_samples: int = 256, seed: int = 42) -> None:
    """Compress BF16 model to W4A16_ASYM using AWQ calibration on 256 samples."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    cal_texts = build_awq_calibration_texts(
        tokenizer_path=str(model_dir), num_samples=num_samples, seed=seed
    )
    cal_ds = Dataset.from_dict({"text": cal_texts})
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, device_map="auto"
    )

    recipe = [
        AWQModifier(duo_scaling="both"),
        QuantizationModifier(targets=["Linear"], scheme="W4A16_ASYM", ignore=["lm_head"]),
    ]
    oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset=cal_ds,
        recipe=recipe,
        max_seq_length=512,
        pad_to_max_length=False,
        num_calibration_samples=num_samples,
        output_dir=str(out_dir),
        save_compressed=True,
        clear_sparse_session=True,
    )
    tokenizer.save_pretrained(str(out_dir))
    print(f"Saved W4A16 AWQ checkpoint to {out_dir}")

    del model
    _clear_cuda()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fp8-dir", type=Path, default=DEFAULT_FP8)
    parser.add_argument("--awq-dir", type=Path, default=DEFAULT_AWQ)
    parser.add_argument("--num-cal-samples", type=int, default=256)
    parser.add_argument("--only", choices=["all", "fp8", "awq"], default="all")
    args = parser.parse_args()

    if args.only in ("all", "fp8"):
        quantize_fp8(args.model_dir, args.fp8_dir)
    if args.only in ("all", "awq"):
        quantize_awq(args.model_dir, args.awq_dir, num_samples=args.num_cal_samples)


if __name__ == "__main__":
    main()
