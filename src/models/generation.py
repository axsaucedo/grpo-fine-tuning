import torch
from typing import List, Dict
import numpy as np


class ResponseGenerator:
    """Generate responses from a model."""

    def __init__(self, model, tokenizer, device: str = "cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def generate_batch(
        self,
        prompts: List[str],
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_p: float = 0.95,
        num_return_sequences: int = 1,
    ) -> List[str]:
        """Generate responses for a batch of prompts."""

        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        responses = self.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True,
        )

        return responses

    def extract_assistant_response(self, full_response: str, prompt: str) -> str:
        """Extract just the generated part from the full response."""
        if prompt in full_response:
            return full_response[len(prompt) :].strip()
        return full_response

    def get_logits_and_tokens(
        self,
        prompt: str,
        response: str,
    ) -> Dict:
        """Get logits and token information for a response."""

        full_text = prompt + response
        inputs = self.tokenizer(full_text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=False)

        logits = outputs.logits
        input_ids = inputs["input_ids"]
        prompt_tokens = len(self.tokenizer.encode(prompt))

        return {
            "logits": logits,
            "input_ids": input_ids,
            "prompt_tokens": prompt_tokens,
            "total_tokens": len(input_ids[0]),
        }
