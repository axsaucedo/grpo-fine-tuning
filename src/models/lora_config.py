from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
from typing import Optional


def create_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: list = None,
    bias: str = "none",
    task_type: str = "CAUSAL_LM",
) -> LoraConfig:
    """Create LoRA configuration."""

    if target_modules is None:
        target_modules = ["q_proj", "v_proj", "k_proj", "out_proj"]

    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias=bias,
        task_type=task_type,
    )
    return config


def apply_lora(model, lora_config: LoraConfig):
    """Apply LoRA adapter to model."""
    peft_model = get_peft_model(model, lora_config)
    return peft_model


def get_trainable_params(model) -> dict:
    """Get trainable parameters count for LoRA model."""

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": 100 * trainable / total if total > 0 else 0,
    }
