# GRPO Fine-Tuning Demo

Educational project demonstrating GRPO (Group Relative Policy Optimization) for fine-tuning small LLMs. Built for M1/M2/M3 Mac with local models using Marimo notebooks.

## Quick Start

### Prerequisites
- Python 3.11+
- M1/M2/M3 Mac (or Linux with GPU)
- 32GB RAM recommended

### Installation

```bash
cd grpo-fine-tuning
uv sync
```

## Project Structure

```
grpo-fine-tuning/
├── notebooks/
│   ├── phase_1_setup.py        # Environment, data loading
│   ├── phase_2_rewards.py      # Reward functions
│   ├── phase_3_baseline.py     # Baseline evaluation
│   ├── phase_4_generation.py   # Response generation
│   ├── phase_5_grpo_concepts.py # GRPO theory
│   ├── phase_6_grpo_toy.py     # Manual GRPO training
│   └── (phase_7_grpo_trl.py)   # TRL integration (pending)
├── data/
│   └── counting_tasks.json     # Training/test data
├── SESSION_CONTEXT.md          # Session notes and plan
└── pyproject.toml              # Dependencies
```

## Usage

Run each phase in order. Each notebook imports from previous phases.

```bash
# Phase 1: Setup and data loading
python notebooks/phase_1_setup.py

# Phase 2: Reward function mechanics
python notebooks/phase_2_rewards.py

# Phase 3: Baseline model evaluation
python notebooks/phase_3_baseline.py

# Phase 4: Group generation and log probs
python notebooks/phase_4_generation.py

# Phase 5: GRPO concepts explained
python notebooks/phase_5_grpo_concepts.py

# Phase 6: Toy GRPO training loop
python notebooks/phase_6_grpo_toy.py
```

Or run interactively with Marimo:
```bash
marimo edit notebooks/phase_1_setup.py
```

## Phases Overview

| Phase | Purpose | Key Exports |
|-------|---------|-------------|
| 1 | Setup | `load_tasks()`, `format_prompt()`, `get_device()` |
| 2 | Rewards | `calculate_reward()`, `extract_answer()` |
| 3 | Baseline | `load_model()`, `generate_response()`, `evaluate_model()` |
| 4 | Generation | `generate_group()`, `collect_log_probs()` |
| 5 | GRPO Concepts | `calculate_advantages()`, `compute_policy_loss()` |
| 6 | Toy Training | `grpo_train_step()`, `run_toy_grpo()` |

## Model

- **SmolLM2-135M-Instruct** - Small enough to train on M1 Mac
- Uses LoRA for parameter-efficient fine-tuning
- ~134.5M parameters, ~0.5% trainable with LoRA

## Task

Simple counting and yes/no questions - designed for the small model:
```json
{"prompt": "Count the items: apple, banana, orange", "answer": "3"}
{"prompt": "Is 2 + 2 equal to 4?", "answer": "yes"}
```

## Memory Usage on M1 32GB

- Model (fp32): ~500MB
- Training buffers: ~2-4GB
- Total: Well within limits

## References

- [DeepSeekMath GRPO Paper](https://arxiv.org/abs/2402.03300)
- [TRL Library](https://huggingface.co/docs/trl/grpo_trainer)
- [Minimal-GRPO](https://github.com/Bharath2/Minimal-GRPO)
