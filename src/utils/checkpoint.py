import os
import json
import torch
from pathlib import Path
from typing import Dict, Any, Optional


class CheckpointManager:
    """Manage model checkpoints and training artifacts."""

    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        model,
        tokenizer,
        epoch: int,
        step: int,
        metrics: Dict[str, Any],
        name: str = "checkpoint",
    ) -> Path:
        """Save model checkpoint with metadata."""

        checkpoint_path = self.checkpoint_dir / f"{name}_epoch{epoch}_step{step}"
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # Save model and tokenizer
        model.save_pretrained(str(checkpoint_path))
        tokenizer.save_pretrained(str(checkpoint_path))

        # Save metrics
        metrics_file = checkpoint_path / "metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"Checkpoint saved: {checkpoint_path}")
        return checkpoint_path

    def save_lora_checkpoint(
        self,
        model,
        epoch: int,
        step: int,
        metrics: Dict[str, Any],
        name: str = "lora_checkpoint",
    ) -> Path:
        """Save LoRA adapter checkpoint."""

        checkpoint_path = self.checkpoint_dir / f"{name}_epoch{epoch}_step{step}"
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(str(checkpoint_path))

        # Save metrics
        metrics_file = checkpoint_path / "metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"LoRA checkpoint saved: {checkpoint_path}")
        return checkpoint_path

    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        print(f"Loading checkpoint: {checkpoint_path}")
        return checkpoint_path

    def get_latest_checkpoint(self, name: str = "checkpoint") -> Optional[Path]:
        """Find the latest checkpoint by epoch and step."""
        checkpoints = list(self.checkpoint_dir.glob(f"{name}_epoch*"))
        if not checkpoints:
            return None

        latest = sorted(checkpoints, key=lambda p: (
            int(p.name.split("epoch")[1].split("_")[0]),
            int(p.name.split("step")[1])
        ))[-1]

        return latest

    def save_training_state(
        self,
        state: Dict[str, Any],
        filename: str = "training_state.json",
    ) -> None:
        """Save training state (metrics, loss, etc)."""

        state_file = self.checkpoint_dir / filename
        with open(state_file, "w") as f:
            json.dump(state, f, indent=2)

        print(f"Training state saved: {state_file}")

    def load_training_state(self, filename: str = "training_state.json") -> Dict[str, Any]:
        """Load training state."""

        state_file = self.checkpoint_dir / filename
        if not state_file.exists():
            return {}

        with open(state_file, "r") as f:
            return json.load(f)
