import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from typing import Tuple, Optional


class ModelLoader:
    """Load and configure models with quantization support."""

    def __init__(self, model_id: str, use_quantization: bool = True):
        self.model_id = model_id
        self.use_quantization = use_quantization
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Using device: {self.device}")

    def get_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """Create BitsAndBytes quantization config for 4-bit loading."""
        if not self.use_quantization:
            return None

        try:
            config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            return config
        except Exception as e:
            print(f"Quantization not available: {e}. Loading without quantization.")
            return None

    def load_model(self) -> Tuple:
        """Load model and tokenizer."""
        print(f"Loading model: {self.model_id}")

        quantization_config = self.get_quantization_config()

        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16 if self.use_quantization else torch.float32,
                quantization_config=quantization_config,
                device_map="auto",
            )
        except Exception as e:
            print(f"Failed to load with device_map='auto': {e}")
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16 if self.use_quantization else torch.float32,
                quantization_config=quantization_config,
            )
            model = model.to(self.device)

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"Model loaded successfully. Device: {next(model.parameters()).device}")
        return model, tokenizer

    def get_model_info(self) -> dict:
        """Get model parameter count without loading full model."""
        try:
            config = AutoModelForCausalLM.from_pretrained(self.model_id, config_only=True)
            num_params = config.num_parameters if hasattr(config, "num_parameters") else None
            return {
                "model_id": self.model_id,
                "hidden_size": config.hidden_size,
                "num_layers": getattr(config, "num_hidden_layers", "unknown"),
                "vocab_size": config.vocab_size,
            }
        except Exception as e:
            print(f"Could not get model info: {e}")
            return {"model_id": self.model_id, "error": str(e)}
