import re
from typing import Dict, List, Tuple


class RewardCalculator:
    """Calculate rewards based on format compliance and correctness."""

    def __init__(self, format_weight: float = 0.2, correctness_weight: float = 0.8):
        self.format_weight = format_weight
        self.correctness_weight = correctness_weight

    def calculate_format_score(self, response: str) -> float:
        """Check if response has required XML-like tags."""
        has_think_open = "<think>" in response
        has_think_close = "</think>" in response
        has_answer_open = "<answer>" in response
        has_answer_close = "</answer>" in response

        format_checks = [has_think_open, has_think_close, has_answer_open, has_answer_close]
        score = sum(format_checks) / len(format_checks)
        return score

    def extract_answer(self, response: str) -> str:
        """Extract answer from response between answer tags."""
        match = re.search(r"<answer>\s*(.+?)\s*</answer>", response, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip().lower()
        return ""

    def calculate_correctness_score(self, response: str, ground_truth: str) -> float:
        """Calculate correctness by comparing extracted answer with ground truth."""
        extracted = self.extract_answer(response)
        ground_truth = ground_truth.strip().lower()

        if not extracted:
            return 0.0
        if extracted == ground_truth:
            return 1.0
        return 0.0

    def calculate_reward(self, response: str, example: Dict) -> float:
        """Calculate combined reward for a response."""
        format_score = self.calculate_format_score(response)
        correctness_score = self.calculate_correctness_score(response, example["label"])

        reward = (
            self.format_weight * format_score
            + self.correctness_weight * correctness_score
        )
        return reward

    def calculate_batch_rewards(self, responses: List[str], examples: List[Dict]) -> List[float]:
        """Calculate rewards for a batch of responses."""
        rewards = []
        for response, example in zip(responses, examples):
            reward = self.calculate_reward(response, example)
            rewards.append(reward)
        return rewards

    def calculate_advantages(self, rewards: List[float]) -> List[float]:
        """Calculate group-relative advantages from rewards."""
        if not rewards:
            return []

        rewards = [float(r) for r in rewards]
        mean_reward = sum(rewards) / len(rewards)
        variance = sum((r - mean_reward) ** 2 for r in rewards) / len(rewards)

        if variance == 0:
            return [0.0] * len(rewards)

        std = variance ** 0.5
        advantages = [(r - mean_reward) / (std + 1e-8) for r in rewards]
        return advantages
