"""
LLM Fine-tune Framework — Training Loop with ROCm Support
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from pathlib import Path
from tqdm import tqdm
import json
import time
from typing import Optional, Dict, Any


class LLMTrainer:
    """Production-ready LLM trainer with LoRA/QLoRA and ROCm support."""

    def __init__(
        self,
        model_name: str,
        method: str = "lora",
        lora_r: int = 64,
        lora_alpha: int = 128,
        lora_dropout: float = 0.05,
        lora_target_modules: list = None,
        bits: int = None,
        device: str = "cuda:0",
        bf16: bool = True,
        max_seq_len: int = 2048,
    ):
        self.device = torch.device(device)
        self.bf16 = bf16
        self.method = method
        self.max_seq_len = max_seq_len

        # Quantization config for QLoRA
        bnb_config = None
        if bits == 4:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        elif bits == 8:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)

        # Load model
        print(f"Loading model: {model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto" if bnb_config else None,
            torch_dtype=torch.bfloat16 if bf16 else torch.float16,
            trust_remote_code=True,
        )

        if not bnb_config:
            self.model = self.model.to(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Apply LoRA
        if method in ("lora", "qlora"):
            if bnb_config:
                self.model = prepare_model_for_kbit_training(self.model)

            if lora_target_modules is None:
                lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj"]

            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-5, weight_decay=0.01)
        self.scaler = GradScaler(enabled=not bf16)

    def train(
        self,
        dataset,
        epochs: int = 3,
        batch_size: int = 4,
        gradient_accumulation: int = 8,
        lr: float = 2e-5,
        warmup_ratio: float = 0.1,
        output_dir: str = "./checkpoints",
        wandb_project: str = None,
    ):
        """Run training loop."""
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=self._collate)
        total_steps = len(loader) * epochs // gradient_accumulation
        warmup_steps = int(total_steps * warmup_ratio)

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=lr, total_steps=total_steps,
            pct_start=warmup_ratio, anneal_strategy="cos"
        )

        print(f"Training: {epochs} epochs, {len(loader)} steps/epoch, {total_steps} total steps")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Method: {self.method.upper()}")

        global_step = 0
        best_loss = float("inf")

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0
            pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")

            for step, batch in enumerate(pbar):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                with autocast(device_type="cuda", enabled=self.bf16):
                    outputs = self.model(**batch)
                    loss = outputs.loss / gradient_accumulation

                self.scaler.scale(loss).backward()

                if (step + 1) % gradient_accumulation == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    scheduler.step()
                    global_step += 1

                epoch_loss += loss.item() * gradient_accumulation
                pbar.set_postfix(loss=f"{loss.item() * gradient_accumulation:.4f}",
                                 lr=f"{scheduler.get_last_lr()[0]:.2e}")

            avg_loss = epoch_loss / len(loader)
            print(f"Epoch {epoch+1} — Avg Loss: {avg_loss:.4f}")

            if avg_loss < best_loss:
                best_loss = avg_loss
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                self.model.save_pretrained(f"{output_dir}/best")
                self.tokenizer.save_pretrained(f"{output_dir}/best")
                print(f"Saved best model (loss: {best_loss:.4f})")

        print(f"\nTraining complete. Best loss: {best_loss:.4f}")
        return best_loss

    def _collate(self, batch):
        """Tokenize and collate batch."""
        texts = [item.get("text", item.get("instruction", "")) for item in batch]
        encoded = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=self.max_seq_len, return_tensors="pt"
        )
        encoded["labels"] = encoded["input_ids"].clone()
        return encoded

    def inference(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7) -> str:
        """Run inference on a single prompt."""
        self.model.eval()
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                temperature=temperature, do_sample=True,
                top_p=0.9, top_k=50
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
