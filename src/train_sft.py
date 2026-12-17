"""Stage 1: BF16 LoRA SFT warmup on caveman thinking data + merge into BF16."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from peft import LoraConfig
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from src.data_prep import BASE_MODEL_ID, PROJECT_ROOT, build_sft_dataset

DEFAULT_OUT = PROJECT_ROOT / "checkpoints" / "caveman-sft-bf16"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def train_sft(
    base_model: str = BASE_MODEL_ID,
    output_dir: Path = DEFAULT_OUT,
    num_samples: int = 1000,
    epochs: int = 2,
    lr: float = 2e-4,
    batch_size: int = 4,
    grad_accum: int = 4,
    max_length: int = 1024,
    seed: int = 42,
) -> None:
    """Run BF16 LoRA SFT with masked prompt tokens and merge adapter to BF16."""
    dataset = build_sft_dataset(num_samples=num_samples, seed=seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )

    tmp_ckpt_dir = output_dir.parent / "_tmp_sft_adapter"
    args = SFTConfig(
        output_dir=str(tmp_ckpt_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_length=max_length,
        completion_only_loss=True,
        packing=False,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged = trainer.model.merge_and_unload()
    merged.to(dtype=torch.bfloat16)
    merged.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved merged BF16 SFT checkpoint to {output_dir}")

    del trainer, merged, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    train_sft(
        base_model=args.base_model,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        epochs=args.epochs,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
