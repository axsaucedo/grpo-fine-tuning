# GRPO Fine-Tuning Demo

Educational project demonstrating **GRPO (Group Relative Policy Optimization)** for fine-tuning small LLMs. Built for M1/M2/M3 Mac using interactive Marimo notebooks.

## Results

| Stage | Accuracy | Reward |
|-------|----------|--------|
| Baseline | 0.0% | 0.000 |
| After GRPO | **41.7%** | 0.592 |

## Quick Start

```bash
uv sync
marimo edit notebooks/phase_7_results.py
```

## Project Structure

```
notebooks/
├── phase_1_setup.py         # Data loading, device setup
├── phase_2_rewards.py       # Reward functions
├── phase_3_baseline.py      # Baseline evaluation
├── phase_4_generation.py    # Group generation
├── phase_5_grpo_concepts.py # GRPO theory
├── phase_6_grpo_toy.py      # GRPO training loop
└── phase_7_results.py       # Interactive results dashboard
```

## Phase 7: Interactive Dashboard

The results phase features:
- 📊 **Interactive Altair charts** - hover for details on training curves
- 📈 **Plotly pie chart** - explore correct/incorrect predictions
- 📋 **Data tables** - browse all predictions with filtering
- 🎛️ **Accordion panels** - expandable detailed metrics
- 🎨 **Statistics cards** - key metrics at a glance

Run interactively:
```bash
marimo edit notebooks/phase_7_results.py
```

## Key GRPO Insights

1. **Batch-level advantage normalization** - Per-task normalization fails when all samples get same reward
2. **Entropy bonus** - Prevents mode collapse to single response
3. **Group generation** - Multiple samples per prompt provide comparative signal
4. **No critic needed** - The group provides its own baseline

## Phases Overview

| Phase | Purpose | Key Exports |
|-------|---------|-------------|
| 1 | Setup | `load_tasks()`, `format_prompt()` |
| 2 | Rewards | `calculate_reward()`, `extract_answer()` |
| 3 | Baseline | `load_model()`, `evaluate_model()` |
| 4 | Generation | `generate_group()`, `collect_log_probs()` |
| 5 | Theory | `calculate_advantages()`, `compute_policy_loss()` |
| 6 | Training | `run_toy_grpo()` |
| 7 | Results | Interactive dashboard with visualizations |

## Model & Task

- **Model**: SmolLM2-135M-Instruct (~135M params, ~1% trainable with LoRA)
- **Task**: Yes/no arithmetic ("Is 2+2=4?" → "yes")
- **Training**: ~90 seconds on Apple Silicon

## References

- [DeepSeekMath GRPO Paper](https://arxiv.org/abs/2402.03300)
- [Minimal-GRPO](https://github.com/Bharath2/Minimal-GRPO)
- [Marimo](https://marimo.io) - Interactive Python notebooks
