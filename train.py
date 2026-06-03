#!/usr/bin/env python3
"""
CLI entry point for LLM fine-tuning.
Supports AMD ROCm and NVIDIA CUDA.
"""

import argparse
from src.trainer import LLMTrainer


def main():
    parser = argparse.ArgumentParser(description="Fine-tune LLMs with LoRA/QLoRA")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model name or path")
    parser.add_argument("--dataset", type=str, required=True, help="HuggingFace dataset name")
    parser.add_argument("--method", type=str, default="lora", choices=["full", "lora", "qlora"])
    parser.add_argument("--lora-r", type=int, default=64, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=128, help="LoRA alpha")
    parser.add_argument("--bits", type=int, default=None, choices=[4, 8], help="Quantization bits for QLoRA")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 precision")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=str, default="./checkpoints")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    args = parser.parse_args()

    if args.method == "qlora" and args.bits is None:
        args.bits = 4

    trainer = LLMTrainer(
        model_name=args.model,
        method=args.method,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        bits=args.bits,
        device=args.device,
        bf16=args.bf16,
        max_seq_len=args.max_seq_len,
    )

    # Load dataset from HuggingFace
    from datasets import load_dataset
    print(f"Loading dataset: {args.dataset}")
    dataset = load_dataset(args.dataset, split="train")

    trainer.train(
        dataset=dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        lr=args.lr,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
