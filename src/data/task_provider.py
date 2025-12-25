import random
from typing import Dict, List, Tuple


class TaskProvider:
    """Generates reasoning tasks for fine-tuning."""

    def __init__(self, task_type: str, num_examples: int = 100):
        self.task_type = task_type
        self.num_examples = num_examples
        self.examples = self._generate_examples()

    def _generate_examples(self) -> List[Dict]:
        """Generate task examples based on task type."""
        if self.task_type == "syllogism":
            return self._generate_syllogisms()
        elif self.task_type == "propositional_logic":
            return self._generate_prop_logic()
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")

    def _generate_syllogisms(self) -> List[Dict]:
        """Generate simple syllogism problems."""
        syllogisms = []
        premises = [
            ("All humans are mortal", "Socrates is human"),
            ("All cats are animals", "Fluffy is a cat"),
            ("All plants need water", "A rose is a plant"),
            ("No reptiles have fur", "A snake is a reptile"),
            ("All birds can fly", "A penguin is a bird"),
        ]
        conclusions = [
            ("Socrates is mortal", True),
            ("Socrates is human", False),
            ("Fluffy is an animal", True),
            ("Fluffy is human", False),
            ("A rose needs water", True),
            ("A rose needs sunlight", False),
            ("A snake has fur", False),
            ("A snake is a reptile", True),
            ("A penguin can fly", True),
            ("A penguin is human", False),
        ]

        for _ in range(self.num_examples):
            premise1, premise2 = random.choice(premises)
            conclusion, label = random.choice(conclusions)
            syllogisms.append({
                "premise1": premise1,
                "premise2": premise2,
                "conclusion": conclusion,
                "label": "yes" if label else "no",
                "question": f"Given:\n{premise1}\n{premise2}\n\nIs the following conclusion correct?\n{conclusion}",
            })
        return syllogisms

    def _generate_prop_logic(self) -> List[Dict]:
        """Generate propositional logic problems."""
        problems = []
        logic_problems = [
            {
                "setup": "If p=True and q=True",
                "problem": "(p AND q) OR (NOT p AND NOT q)",
                "answer": "True",
            },
            {
                "setup": "If p=True and q=False",
                "problem": "(p AND q) OR (NOT p AND NOT q)",
                "answer": "False",
            },
            {
                "setup": "If p=False and q=True",
                "problem": "(p OR q) AND (NOT p OR q)",
                "answer": "True",
            },
            {
                "setup": "If p=False and q=False",
                "problem": "(p AND q) OR (NOT p AND NOT q)",
                "answer": "True",
            },
            {
                "setup": "If p=True and q=True",
                "problem": "NOT (p AND q) OR (p OR q)",
                "answer": "True",
            },
        ]

        for _ in range(self.num_examples):
            prob = random.choice(logic_problems)
            problems.append({
                "setup": prob["setup"],
                "problem": prob["problem"],
                "answer": prob["answer"],
                "question": f"{prob['setup']}, evaluate:\n{prob['problem']}",
            })
        return problems

    def get_examples(self) -> List[Dict]:
        """Return all examples."""
        return self.examples

    def get_train_test_split(self, test_ratio: float = 0.2) -> Tuple[List[Dict], List[Dict]]:
        """Split examples into train and test sets."""
        split_idx = int(len(self.examples) * (1 - test_ratio))
        return self.examples[:split_idx], self.examples[split_idx:]

    def get_batch(self, batch_size: int = 4, split: str = "train") -> List[Dict]:
        """Get a random batch of examples."""
        train_set, test_set = self.get_train_test_split()
        examples = train_set if split == "train" else test_set
        return random.sample(examples, min(batch_size, len(examples)))
