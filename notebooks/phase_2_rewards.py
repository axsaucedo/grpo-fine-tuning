import marimo

__generated_with = "0.18.4"
app = marimo.App()

with app.setup:
    import re
    from phase_1_setup import load_tasks, format_prompt, get_device


@app.function
def extract_answer(response):
    """Extract answer from response between <answer> tags."""
    match = re.search(r"<answer>\s*(.+?)\s*</answer>", response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip().lower()
    return ""


@app.function
def calculate_format_score(response):
    """Check if response has required <answer> tags. Returns 0.0 or 1.0."""
    has_open = "<answer>" in response.lower()
    has_close = "</answer>" in response.lower()
    return 1.0 if (has_open and has_close) else 0.0


@app.function
def calculate_correctness_score(response, ground_truth):
    """Check if extracted answer matches ground truth. Returns 0.0 or 1.0."""
    extracted = extract_answer(response)
    ground_truth = str(ground_truth).strip().lower()
    return 1.0 if (extracted and extracted == ground_truth) else 0.0


@app.function
def calculate_reward(response, ground_truth, format_weight=0.3, correctness_weight=0.7):
    """Calculate combined reward: format + correctness."""
    format_score = calculate_format_score(response)
    correctness_score = calculate_correctness_score(response, ground_truth)
    return format_weight * format_score + correctness_weight * correctness_score


@app.cell
def _():
    print("=" * 60)
    print("PHASE 2: REWARD FUNCTIONS")
    print("=" * 60)
    return


@app.cell
def _():
    # Test data loading from phase 1
    df_all, train_df, test_df = load_tasks()
    print(f"\n✓ Imported from Phase 1: {len(train_df)} train, {len(test_df)} test")
    return (train_df,)


@app.cell
def _(train_df):
    print("\n" + "-" * 60)
    print("REWARD MECHANICS DEMONSTRATION")
    print("-" * 60)

    # Get a sample task
    _sample = train_df.iloc[0]
    _ground_truth = _sample["answer"]

    print(f"\nTask: {_sample['prompt']}")
    print(f"Ground truth: {_ground_truth}")

    # Test case 1: Correct format, correct answer
    _response1 = f"Let me count... <answer>{_ground_truth}</answer>"
    _reward1 = calculate_reward(_response1, _ground_truth)
    print(f"\n1. Correct format + correct answer:")
    print(f"   Response: '{_response1}'")
    print(f"   Format score: {calculate_format_score(_response1)}")
    print(f"   Correctness: {calculate_correctness_score(_response1, _ground_truth)}")
    print(f"   Total reward: {_reward1:.2f}")

    # Test case 2: Correct format, wrong answer
    _response2 = "<answer>999</answer>"
    _reward2 = calculate_reward(_response2, _ground_truth)
    print(f"\n2. Correct format + wrong answer:")
    print(f"   Response: '{_response2}'")
    print(f"   Format score: {calculate_format_score(_response2)}")
    print(f"   Correctness: {calculate_correctness_score(_response2, _ground_truth)}")
    print(f"   Total reward: {_reward2:.2f}")

    # Test case 3: Wrong format, correct answer embedded
    _response3 = f"The answer is {_ground_truth}"
    _reward3 = calculate_reward(_response3, _ground_truth)
    print(f"\n3. Wrong format (no tags):")
    print(f"   Response: '{_response3}'")
    print(f"   Format score: {calculate_format_score(_response3)}")
    print(f"   Correctness: {calculate_correctness_score(_response3, _ground_truth)}")
    print(f"   Total reward: {_reward3:.2f}")

    # Test case 4: Partial format
    _response4 = f"<answer>{_ground_truth}"
    _reward4 = calculate_reward(_response4, _ground_truth)
    print(f"\n4. Partial format (missing close tag):")
    print(f"   Response: '{_response4}'")
    print(f"   Format score: {calculate_format_score(_response4)}")
    print(f"   Total reward: {_reward4:.2f}")

    return


@app.cell
def _(train_df):
    print("\n" + "-" * 60)
    print("YES/NO TASK REWARD TEST")
    print("-" * 60)

    # Get a yes/no task
    _yes_no_sample = train_df[train_df["task_type"] == "yes_no"].iloc[0]
    _ground_truth = _yes_no_sample["answer"]

    print(f"\nTask: {_yes_no_sample['prompt']}")
    print(f"Ground truth: {_ground_truth}")

    # Correct response
    _response_correct = f"<answer>{_ground_truth}</answer>"
    print(f"\nCorrect response: '{_response_correct}'")
    print(f"Reward: {calculate_reward(_response_correct, _ground_truth):.2f}")

    # Wrong response
    _wrong_answer = "no" if _ground_truth == "yes" else "yes"
    _response_wrong = f"<answer>{_wrong_answer}</answer>"
    print(f"\nWrong response: '{_response_wrong}'")
    print(f"Reward: {calculate_reward(_response_wrong, _ground_truth):.2f}")

    return


@app.cell
def _():
    print("\n" + "=" * 60)
    print("PHASE 2 SUMMARY")
    print("=" * 60)
    print("""
    ✓ Reward functions implemented:
      - extract_answer(response) → Parses <answer> tags
      - calculate_format_score(response) → 0.0 or 1.0
      - calculate_correctness_score(response, truth) → 0.0 or 1.0
      - calculate_reward(response, truth) → Weighted combination

    ✓ Reward weights: 30% format + 70% correctness
    ✓ Case-insensitive matching
    ✓ Tested with counting and yes/no tasks

    Ready for Phase 3: Baseline Evaluation
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
