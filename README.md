# 🧠 LLM Fine-tune Framework

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org)
[![ROCm](https://img.shields.io/badge/ROCm-6.0+-e63946.svg)](https://rocm.docs.amd.com)
[![Transformers](https://img.shields.io/badge/🤗Transformers-4.36+-yellow.svg)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Production-ready LLM fine-tuning framework with full **AMD ROCm** support. Fine-tune Llama, Mistral, Qwen, and other open-source models on AMD Instinct MI300X GPUs.

## Features

- **ROCm native** — tested on MI300X with flash attention, BF16 training
- **LoRA / QLoRA** — parameter-efficient fine-tuning for 7B-70B models
- **Multi-GPU** — FSDP and DeepSpeed ZeRO-3 support
- **RLHF pipeline** — DPO and PPO reward model training
- **Dataset streaming** — HuggingFace datasets integration
- **W&B logging** — experiment tracking out of the box

## Supported Models

| Model | Size | MI300X (48GB) | MI300X (192GB) |
|-------|------|---------------|-----------------|
| Llama 3.1 | 8B | ✅ Full / LoRA | ✅ Full |
| Llama 3.1 | 70B | ✅ QLoRA | ✅ Full / LoRA |
| Mistral | 7B | ✅ Full / LoRA | ✅ Full |
| Qwen 2.5 | 72B | ✅ QLoRA | ✅ Full / LoRA |
| DeepSeek V3 | 671B | ❌ | ✅ QLoRA |

## Installation

```bash
# ROCm setup
sudo apt install rocm-hip-sdk rocm-libs
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.0

# Project
git clone https://github.com/wibisonoandrian/llm-finetune-framework.git
cd llm-finetune-framework
pip install -r requirements.txt
```

## Quick Start

### LoRA Fine-tuning

```bash
python train.py \
  --model meta-llama/Llama-3.1-8B \
  --dataset tatsu-lab/alpaca \
  --method lora \
  --lora-r 64 \
  --lora-alpha 128 \
  --epochs 3 \
  --batch-size 4 \
  --gradient-accumulation 8 \
  --bf16 \
  --device cuda:0
```

### QLoRA (4-bit quantization)

```bash
python train.py \
  --model meta-llama/Llama-3.1-70B \
  --dataset HuggingFaceH4/ultrachat_200k \
  --method qlora \
  --bits 4 \
  --epochs 1 \
  --batch-size 1 \
  --gradient-accumulation 32 \
  --bf16 \
  --device cuda:0
```

### DPO Training

```bash
python train_dpo.py \
  --model ./checkpoints/lora-llama-8b \
  --dataset argilla/ultrafeedback-binarized \
  --beta 0.1 \
  --epochs 1 \
  --device cuda:0
```

## Benchmark: MI300X Performance

| Config | Model | Method | Tokens/sec | GPU Mem |
|--------|-------|--------|------------|---------|
| 1x MI300X | Llama-8B | Full FT | 4,200 | 32 GB |
| 1x MI300X | Llama-8B | LoRA r=64 | 6,800 | 18 GB |
| 1x MI300X | Llama-70B | QLoRA 4-bit | 890 | 42 GB |
| 4x MI300X | Llama-70B | Full FT (FSDP) | 2,400 | 4×44 GB |
| 8x MI300X | Llama-70B | Full FT (DeepSpeed) | 4,100 | 8×28 GB |

## Project Structure

```
llm-finetune-framework/
├── src/
│   ├── __init__.py
│   ├── trainer.py        # Main training loop
│   ├── lora.py           # LoRA / QLoRA implementation
│   ├── data.py           # Dataset loading & preprocessing
│   ├── dpo.py            # DPO trainer
│   └── utils.py          # Helpers
├── configs/              # YAML configs for common setups
├── train.py              # CLI entry point
├── train_dpo.py          # DPO entry point
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10+
- PyTorch 2.1+ (ROCm 6.0+ recommended)
- transformers >= 4.36
- peft >= 0.7
- AMD Instinct MI300X (or NVIDIA A100/H100)

## License

MIT
