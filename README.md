# GRPO Fine-Tuning Demo

Educational project demonstrating GRPO (Group Relative Policy Optimization) for fine-tuning small LLMs on reasoning tasks. Built for M1 Mac with local models.

## Quick Start

### Prerequisites
- Python 3.11+
- M1/M2/M3 Mac or Linux with GPU
- 32GB RAM recommended

### Installation

1. Clone the repository:
```bash
cd grpo-fine-tuning
```

2. Install with uv:
```bash
uv sync
uv pip install -e .
```

3. Install optional dependencies:
```bash
uv pip install -e ".[reasoning,marimo]"
```

## Project Structure

```
grpo-fine-tuning/
├── config/                 # Configuration files
│   ├── base_model.yaml    # Base model settings
│   ├── tasks.yaml         # Task definitions
│   ├── training.yaml      # Training hyperparameters
│   └── judge.yaml         # Judge model config
├── src/
│   ├── data/              # Task and reward logic
│   ├── models/            # Model loading and generation
│   ├── rl/                # GRPO training
│   ├── evaluation/        # Evaluation utilities
│   └── utils/             # Checkpoint management
├── notebooks/             # Marimo interactive apps
├── scripts/               # Training and evaluation scripts
└── checkpoints/           # Saved model checkpoints
```

## Usage

### 1. Explore Tasks and Rewards

Start with the setup notebook to understand the tasks:
```bash
marimo run notebooks/01_setup_and_data.py
```

### 2. Baseline Evaluation

See untrained model performance:
```bash
marimo run notebooks/02_baseline_eval.py
```

### 3. Supervised Fine-Tuning

Train with LoRA adapter:
```bash
marimo run notebooks/03_sft_training.py
```

### 4. GRPO Training (Toy Example)

Quick live demo:
```bash
marimo run notebooks/04_grpo_toy_example.py
```

### 5. Full GRPO Results

View pre-computed results:
```bash
marimo run notebooks/05_grpo_full_results.py
```

### 6. Judge Evaluation

Compare responses with judge model:
```bash
marimo run notebooks/06_judge_evaluation.py
```

### 7. Summary and Insights

Recap of results and practical tips:
```bash
marimo run notebooks/07_summary_and_tips.py
```

## Key Components

### Task Provider (`src/data/task_provider.py`)
- Syllogism: Deductive reasoning problems
- Propositional Logic: Symbolic reasoning tasks

### Reward Calculator (`src/data/reward_calculator.py`)
- Format scoring: Checks for required XML tags
- Correctness scoring: Compares answers to ground truth
- Advantage calculation: Group-relative standardization

### Model Loader (`src/models/loader.py`)
- 4-bit quantization support
- M1/MPS device support
- Automatic device mapping

### Response Generation (`src/models/generation.py`)
- Batch generation with temperature sampling
- Logit extraction for policy gradients

## Configuration

All settings are in YAML files under `config/`. Key configurations:

- **base_model.yaml**: Model quantization and generation params
- **tasks.yaml**: Task definitions and reward weights
- **training.yaml**: SFT and GRPO hyperparameters
- **judge.yaml**: Judge model settings

## Demo Notes

- **Toy Example**: 2-3 examples per task, 1-2 epochs, ~2-5 min on M1
- **Full Training**: 100-200 examples, 10-50 epochs, pre-computed results

## Memory Usage on M1 32GB

- SmallLM-135M (4-bit): ~500MB
- Mistral 7B judge (4-bit): ~4-5GB
- Training buffers: ~8GB
- Total with headroom: Well within limits

## References

- GRPO paper concepts from the video walkthrough
- Implemented with transformers, peft, torch
- Reasoning tasks via task_provider

## Architecture Notes

- Keep It Simple: Direct, functional code
- No elaborate abstractions or logging frameworks
- Explicit print statements for monitoring
- Single-purpose functions and modules
