"""Stage 2: GRPO (RLVR) compression training from SFT checkpoint + BF16 merge."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from peft import LoraConfig
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from src.data_prep import PROJECT_ROOT, build_grpo_dataset
from src.rewards import accuracy_reward, compression_reward, format_reward

DEFAULT_SFT = PROJECT_ROOT / "checkpoints" / "caveman-sft-bf16"
DEFAULT_OUT = PROJECT_ROOT / "checkpoints" / "caveman-rl-bf16"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _build_grpo_trainer(
    model_path: str,
    output_dir: Path,
    dataset,
    tokenizer,
    lora_config: LoraConfig,
    use_vllm: bool,
    vllm_gpu_util: float,
    max_steps: int,
    lr: float,
    seed: int,
) -> GRPOTrainer:
    def comp_reward_fn(completions, ground_truth=None, answer=None, completion_ids=None, **kwargs):
        return compression_reward(
            completions=completions,
            ground_truth=ground_truth,
            answer=answer,
            completion_ids=completion_ids,
            tokenizer=tokenizer,
            **kwargs,
        )

    comp_reward_fn.__name__ = "compression_reward"

    tmp_dir = output_dir.parent / "_tmp_grpo_adapter"
    args = GRPOConfig(
        output_dir=str(tmp_dir),
        num_train_epochs=1,
        max_steps=max_steps,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=16,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        num_generations=8,
        max_completion_length=512,
        beta=0.04,
        bf16=True,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        use_vllm=use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=vllm_gpu_util,
        vllm_max_model_length=1024,
        vllm_enable_sleep_mode=False,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=seed,
    )

    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    model.config.use_cache = False

    return GRPOTrainer(
        model=model,
        reward_funcs=[accuracy_reward, format_reward, comp_reward_fn],
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )


def train_grpo(
    sft_model: Path = DEFAULT_SFT,
    output_dir: Path = DEFAULT_OUT,
    num_samples: int = 1600,
    max_steps: int = -1,
    lr: float = 1e-5,
    vllm_gpu_util: float = 0.30,
    use_vllm: bool = True,
    seed: int = 42,
) -> None:
    """Run GRPO with gated accuracy+format+compression rewards and merge to BF16."""
    dataset = build_grpo_dataset(num_samples=num_samples, seed=seed)
    tokenizer = AutoTokenizer.from_pretrained(str(sft_model))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )

    trainer = None
    try:
        trainer = _build_grpo_trainer(
            str(sft_model), output_dir, dataset, tokenizer, lora_config,
            use_vllm=use_vllm, vllm_gpu_util=vllm_gpu_util, max_steps=max_steps, lr=lr, seed=seed,
        )
        trainer.train()
    except Exception as exc:
        if not use_vllm:
            raise
        print(f"Colocated vLLM GRPO failed ({exc}); falling back to batched HF generation.")
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
        trainer = _build_grpo_trainer(
            str(sft_model), output_dir, dataset, tokenizer, lora_config,
            use_vllm=False, vllm_gpu_util=vllm_gpu_util, max_steps=max_steps, lr=lr, seed=seed,
        )
        trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged = trainer.model.merge_and_unload()
    merged.to(dtype=torch.bfloat16)
    merged.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))

    log_path = PROJECT_ROOT / "results" / "grpo_train_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(trainer.state.log_history, indent=2))
    print(f"Saved merged BF16 GRPO checkpoint to {output_dir}")

    del trainer, merged
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-model", type=Path, default=DEFAULT_SFT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--num-samples", type=int, default=1600)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--vllm-gpu-util", type=float, default=0.30)
    parser.add_argument("--no-vllm", action="store_true")
    args = parser.parse_args()
    train_grpo(
        sft_model=args.sft_model,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        max_steps=args.max_steps,
        lr=args.lr,
        vllm_gpu_util=args.vllm_gpu_util,
        use_vllm=not args.no_vllm,
    )


if __name__ == "__main__":
    main()
