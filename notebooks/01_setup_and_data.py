import marimo

__generated_with = "0.18.4"
app = marimo.App()


@app.cell
def _():
    import sys
    sys.path.insert(0, "/Users/asaucedo/Programming/grpo-fine-tuning")

    from src.data.task_provider import TaskProvider
    from src.data.reward_calculator import RewardCalculator
    print("✓ Imports successful")
    import inspect, pydoc
    return RewardCalculator, TaskProvider, inspect


@app.cell
def _(TaskProvider):
    print("\n" + "="*60)
    print("PHASE 1: SETUP & ENVIRONMENT")
    print("Task Generation and Reward Mechanics")
    print("="*60)

    print("\nGenerating Syllogism tasks...")
    syllogism_provider = TaskProvider("syllogism", num_examples=10)
    syllogism_examples = syllogism_provider.get_examples()
    print(f"✓ Generated {len(syllogism_examples)} syllogism examples")

    print("\nGenerating Propositional Logic tasks...")
    prop_logic_provider = TaskProvider("propositional_logic", num_examples=10)
    prop_logic_examples = prop_logic_provider.get_examples()
    print(f"✓ Generated {len(prop_logic_examples)} propositional logic examples")
    return (
        prop_logic_examples,
        prop_logic_provider,
        syllogism_examples,
        syllogism_provider,
    )


@app.cell
def _(TaskProvider, inspect):
    print(inspect.getsource(TaskProvider))
    return


@app.cell
def _(syllogism_examples):
    print("\n" + "-"*60)
    print("SYLLOGISM TASK EXAMPLE")
    print("-"*60)

    _example_syll = syllogism_examples[0]
    print(f"\nQuestion:\n{_example_syll['question']}")
    print(f"\nCorrect Answer: {_example_syll['label']}")
    print(f"Label: {_example_syll['label']}")
    return


@app.cell
def _(prop_logic_examples):
    print("\n" + "-"*60)
    print("PROPOSITIONAL LOGIC TASK EXAMPLE")
    print("-"*60)

    _example_prop = prop_logic_examples[0]
    print(f"\nQuestion:\n{_example_prop['question']}")
    print(f"\nCorrect Answer: {_example_prop['answer']}")
    return


@app.cell
def _(RewardCalculator, syllogism_examples):
    print("\n" + "="*60)
    print("REWARD MECHANICS")
    print("="*60)

    _reward_calc = RewardCalculator(format_weight=0.2, correctness_weight=0.8)

    print("\n" + "-"*60)
    print("Example 1: Correct Response with Proper Format")
    print("-"*60)

    _correct_response = "<think>This is a logical deduction. If all humans are mortal and Socrates is human, then Socrates must be mortal.</think>\n<answer>yes</answer>"
    _example1 = syllogism_examples[0]

    _format_score1 = _reward_calc.calculate_format_score(_correct_response)
    _correctness_score1 = _reward_calc.calculate_correctness_score(_correct_response, _example1["label"])
    _total_reward1 = _reward_calc.calculate_reward(_correct_response, _example1)

    print(f"Response: {_correct_response[:80]}...")
    print(f"Format Score: {_format_score1:.2f}")
    print(f"Correctness Score: {_correctness_score1:.2f}")
    print(f"Total Reward: {_total_reward1:.2f}")
    return


@app.cell
def _(RewardCalculator, syllogism_examples):
    print("\n" + "-"*60)
    print("Example 2: Incorrect Response with Proper Format")
    print("-"*60)

    _reward_calc2 = RewardCalculator(format_weight=0.2, correctness_weight=0.8)
    _incorrect_response = "<think>This is a logical deduction. Let me think...</think>\n<answer>no</answer>"
    _example2 = syllogism_examples[0]

    _format_score2 = _reward_calc2.calculate_format_score(_incorrect_response)
    _correctness_score2 = _reward_calc2.calculate_correctness_score(_incorrect_response, _example2["label"])
    _total_reward2 = _reward_calc2.calculate_reward(_incorrect_response, _example2)

    print(f"Response: {_incorrect_response[:80]}...")
    print(f"Format Score: {_format_score2:.2f}")
    print(f"Correctness Score: {_correctness_score2:.2f}")
    print(f"Total Reward: {_total_reward2:.2f}")
    return


@app.cell
def _(RewardCalculator, syllogism_examples):
    print("\n" + "-"*60)
    print("Example 3: Correct Answer but Missing Format Tags")
    print("-"*60)

    _reward_calc3 = RewardCalculator(format_weight=0.2, correctness_weight=0.8)
    _malformed_response = "The answer is yes"
    _example3 = syllogism_examples[0]

    _format_score3 = _reward_calc3.calculate_format_score(_malformed_response)
    _correctness_score3 = _reward_calc3.calculate_correctness_score(_malformed_response, _example3["label"])
    _total_reward3 = _reward_calc3.calculate_reward(_malformed_response, _example3)

    print(f"Response: {_malformed_response}")
    print(f"Format Score: {_format_score3:.2f}")
    print(f"Correctness Score: {_correctness_score3:.2f}")
    print(f"Total Reward: {_total_reward3:.2f}")
    print("\nNote: No reward because answer cannot be extracted from response")
    return


@app.cell
def _(RewardCalculator, syllogism_examples):
    print("\n" + "="*60)
    print("ADVANTAGE CALCULATION (Group Relative)")
    print("="*60)

    _reward_calc_adv = RewardCalculator()

    # Simulate multiple responses to same prompt with different rewards
    _example_adv = syllogism_examples[0]
    _responses_adv = [
        "<think>Correct reasoning</think>\n<answer>yes</answer>",
        "<think>Wrong reasoning</think>\n<answer>no</answer>",
        "<think>Correct reasoning</think>\n<answer>yes</answer>",
    ]

    _rewards_adv = _reward_calc_adv.calculate_batch_rewards(_responses_adv, [_example_adv] * 3)
    _advantages_adv = _reward_calc_adv.calculate_advantages(_rewards_adv)

    print(f"\nResponses for same prompt: {len(_responses_adv)}")
    print(f"Rewards: {[f'{r:.2f}' for r in _rewards_adv]}")
    print(f"Advantages (standardized): {[f'{a:.2f}' for a in _advantages_adv]}")
    print("\nNote: Advantages show relative quality - positive means better than average, negative means worse")
    return


@app.cell
def _(prop_logic_provider, syllogism_provider):
    print("\n" + "="*60)
    print("DATA INSPECTION: TRAIN/TEST SPLIT")
    print("="*60)

    _syll_train, _syll_test = syllogism_provider.get_train_test_split(test_ratio=0.2)
    _prop_train, _prop_test = prop_logic_provider.get_train_test_split(test_ratio=0.2)

    print(f"\nSyllogism Dataset:")
    print(f"  Total: {len(_syll_train) + len(_syll_test)}")
    print(f"  Train: {len(_syll_train)}")
    print(f"  Test: {len(_syll_test)}")
    print(f"  Split: 80/20")

    print(f"\nPropositional Logic Dataset:")
    print(f"  Total: {len(_prop_train) + len(_prop_test)}")
    print(f"  Train: {len(_prop_train)}")
    print(f"  Test: {len(_prop_test)}")
    print(f"  Split: 80/20")
    return


@app.cell
def _(syllogism_provider):
    print("\n" + "="*60)
    print("BATCH SAMPLING")
    print("="*60)

    _batch = syllogism_provider.get_batch(batch_size=3, split="train")
    print(f"\nSampled batch of {len(_batch)} examples:")
    for _i, _ex in enumerate(_batch, 1):
        print(f"\n  Example {_i}:")
        print(f"    Question: {_ex['question'][:60]}...")
        print(f"    Label: {_ex['label']}")
    return


@app.cell
def _():
    print("\n" + "="*60)
    print("PHASE 1 SUMMARY")
    print("="*60)
    print("""
    ✓ Task Generation: Syllogism and Propositional Logic tasks
    ✓ Reward Mechanics: Format scoring + Correctness scoring
    ✓ Group-Relative Advantages: Normalized by mean/std
    ✓ Data Pipeline: Train/test split and batch sampling

    Ready for Phase 2: Baseline Evaluation
    """)
    return


if __name__ == "__main__":
    app.run()
