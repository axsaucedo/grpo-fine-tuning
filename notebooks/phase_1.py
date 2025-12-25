import marimo

__generated_with = "0.18.4"
app = marimo.App()

with app.setup:
    import pandas as pd
    import re
    import random
    from pathlib import Path
    import json


@app.function
def load_reasoning_tasks():
    """Load reasoning tasks from JSON and return as separate DataFrames."""
    data_path = Path(__file__).parent.parent / "data" / "reasoning_tasks.json"
    df_all = pd.read_json(data_path)
    df_syllogisms = df_all[df_all["task_type"] == "syllogism"].reset_index(drop=True)
    df_prop_logic = df_all[df_all["task_type"] == "propositional_logic"].reset_index(drop=True)
    return df_all, df_syllogisms, df_prop_logic


@app.function
def extract_answer(response):
    """Extract answer from response between answer tags."""
    match = re.search(r"<answer>\s*(.+?)\s*</answer>", response, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip().lower() if match else ""


@app.function
def calculate_format_score(response):
    """Check if response has required XML-like tags."""
    checks = [
        "<think>" in response,
        "</think>" in response,
        "<answer>" in response,
        "</answer>" in response,
    ]
    return sum(checks) / len(checks)


@app.function
def calculate_correctness_score(response, ground_truth):
    """Calculate correctness by comparing extracted answer with ground truth."""
    extracted = extract_answer(response)
    ground_truth = ground_truth.strip().lower()
    return 1.0 if extracted and extracted == ground_truth else 0.0


@app.function
def calculate_reward(response, ground_truth, format_weight=0.2, correctness_weight=0.8):
    """Calculate combined reward for a response."""
    format_score = calculate_format_score(response)
    correctness_score = calculate_correctness_score(response, ground_truth)
    return format_weight * format_score + correctness_weight * correctness_score


@app.function
def calculate_batch_rewards(responses, ground_truths):
    """Calculate rewards for a batch of responses."""
    return [calculate_reward(r, gt) for r, gt in zip(responses, ground_truths)]


@app.function
def calculate_advantages(rewards):
    """Calculate group-relative advantages from rewards (standardized by mean/std)."""
    if not rewards:
        return []
    rewards = [float(r) for r in rewards]
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    if variance == 0:
        return [0.0] * len(rewards)
    std = variance ** 0.5
    return [(r - mean) / (std + 1e-8) for r in rewards]


@app.cell
def _():
    print("✓ Module setup: pandas, re, random, pathlib, json")
    print("✓ All functions defined as @app.function (importable)")
    return


@app.cell
def _():
    # Load reasoning tasks
    df_all, df_syllogisms, df_prop_logic = load_reasoning_tasks()
    return df_prop_logic, df_syllogisms


@app.cell
def _(df_prop_logic, df_syllogisms):
    print("\n" + "="*60)
    print("PHASE 1: SETUP & ENVIRONMENT")
    print("Task Generation and Reward Mechanics")
    print("="*60)

    print(f"\nLoaded {len(df_syllogisms)} syllogism tasks")
    print(f"Loaded {len(df_prop_logic)} propositional logic tasks")
    print(f"Total: {len(df_syllogisms) + len(df_prop_logic)} tasks")
    return


@app.cell
def _(df_syllogisms):
    print("\n" + "-"*60)
    print("SYLLOGISM TASK EXAMPLE")
    print("-"*60)

    _row_syll = df_syllogisms.iloc[0]
    print(f"\nPremise 1: {_row_syll['premise1']}")
    print(f"Premise 2: {_row_syll['premise2']}")
    print(f"Conclusion: {_row_syll['conclusion']}")
    print(f"Correct Answer: {_row_syll['label']}")
    return


@app.cell
def _(df_prop_logic):
    print("\n" + "-"*60)
    print("PROPOSITIONAL LOGIC TASK EXAMPLE")
    print("-"*60)

    _row_prop = df_prop_logic.iloc[0]
    print(f"\nSetup: {_row_prop['setup']}")
    print(f"Problem: {_row_prop['problem']}")
    print(f"Correct Answer: {_row_prop['answer']}")
    return


@app.cell
def _(df_syllogisms):
    print("\n" + "="*60)
    print("REWARD MECHANICS")
    print("="*60)

    _task_reward = df_syllogisms.iloc[0]
    _ground_truth_reward = _task_reward['label']

    print("\n" + "-"*60)
    print("Example 1: Correct Response with Proper Format")
    print("-"*60)

    _response1 = f"<think>This reasoning follows logically from the premises.</think>\n<answer>{_ground_truth_reward}</answer>"
    _reward1 = calculate_reward(_response1, _ground_truth_reward)

    print(f"Response: {_response1[:70]}...")
    print(f"Reward: {_reward1:.2f}")

    print("\n" + "-"*60)
    print("Example 2: Incorrect Response with Proper Format")
    print("-"*60)

    _wrong_answer = "no" if _ground_truth_reward == "yes" else "yes"
    _response2 = f"<think>Wrong reasoning here.</think>\n<answer>{_wrong_answer}</answer>"
    _reward2 = calculate_reward(_response2, _ground_truth_reward)

    print(f"Response: {_response2[:70]}...")
    print(f"Reward: {_reward2:.2f}")

    print("\n" + "-"*60)
    print("Example 3: Correct Answer but Missing Format Tags")
    print("-"*60)

    _response3 = f"The answer is {_ground_truth_reward}"
    _reward3 = calculate_reward(_response3, _ground_truth_reward)

    print(f"Response: {_response3}")
    print(f"Reward: {_reward3:.2f}")
    print("(Penalized: answer cannot be extracted)")
    return


@app.cell
def _(df_syllogisms):
    print("\n" + "="*60)
    print("ADVANTAGE CALCULATION (Group Relative)")
    print("="*60)

    _task_adv = df_syllogisms.iloc[0]
    _ground_truth_adv = _task_adv['label']

    _responses = [
        f"<think>Correct</think>\n<answer>{_ground_truth_adv}</answer>",
        f"<think>Wrong</think>\n<answer>{'no' if _ground_truth_adv == 'yes' else 'yes'}</answer>",
        f"<think>Correct</think>\n<answer>{_ground_truth_adv}</answer>",
    ]

    _rewards = calculate_batch_rewards(_responses, [_ground_truth_adv] * 3)
    _advantages = calculate_advantages(_rewards)

    print(f"\nResponses for same task: {len(_responses)}")
    print(f"Rewards: {[f'{r:.2f}' for r in _rewards]}")
    print(f"Advantages: {[f'{a:.2f}' for a in _advantages]}")
    print("\n→ Positive advantage: better than average for this group")
    print("→ Negative advantage: worse than average for this group")
    return


@app.cell
def _(df_prop_logic, df_syllogisms):
    print("\n" + "="*60)
    print("DATA INSPECTION: TRAIN/TEST SPLIT")
    print("="*60)

    syll_total = len(df_syllogisms)
    prop_total = len(df_prop_logic)
    syll_train = int(syll_total * 0.8)
    prop_train = int(prop_total * 0.8)

    print(f"\nSyllogism Dataset:")
    print(f"  Total: {syll_total}")
    print(f"  Train: {syll_train}")
    print(f"  Test: {syll_total - syll_train}")
    print(f"  Split: 80/20")

    print(f"\nPropositional Logic Dataset:")
    print(f"  Total: {prop_total}")
    print(f"  Train: {prop_train}")
    print(f"  Test: {prop_total - prop_train}")
    print(f"  Split: 80/20")

    print("\n" + "="*60)
    print("SAMPLE BATCH (3 random syllogisms)")
    print("="*60)

    _batch = df_syllogisms.sample(min(3, len(df_syllogisms)))
    for i, (_idx, _batch_row) in enumerate(_batch.iterrows(), 1):
        print(f"\n  Example {i}:")
        print(f"    Premise 1: {_batch_row['premise1']}")
        print(f"    Premise 2: {_batch_row['premise2']}")
        print(f"    Conclusion: {_batch_row['conclusion'][:50]}...")
        print(f"    Label: {_batch_row['label']}")
    return


@app.cell
def _():
    print("\n" + "="*60)
    print("PHASE 1 SUMMARY")
    print("="*60)
    print("""
    ✓ Dataset: Loaded from JSON with correct reasoning tasks
    ✓ Format: Clean DataFrames (syllogisms and propositional logic)
    ✓ Reward Mechanics: Format scoring + Correctness scoring
    ✓ Group-Relative Advantages: Normalized by mean/std
    ✓ Data Pipeline: Simple filtering and sampling via pandas
    ✓ Reusable Functions: @app.function (importable from other modules)
    ✓ Setup Cell: Declares all global dependencies with app.setup

    Ready for Phase 2: Baseline Evaluation
    """)
    return


if __name__ == "__main__":
    app.run()
