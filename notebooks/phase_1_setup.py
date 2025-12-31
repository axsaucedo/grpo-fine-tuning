import marimo

__generated_with = "0.18.4"
app = marimo.App()

with app.setup:
    import pandas as pd
    from pathlib import Path
    import torch


@app.function
def get_device():
    """Get the best available device for PyTorch."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


@app.function
def load_tasks():
    """Load counting tasks and split into train/test sets."""
    data_path = Path(__file__).parent.parent / "data" / "counting_tasks.json"
    df = pd.read_json(data_path)

    # Split 80/20 train/test
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)

    return df, train_df, test_df


@app.function
def format_prompt(task_row, tokenizer=None):
    """Format a task row into a prompt string with format instructions.

    If tokenizer is provided, applies chat template. Otherwise returns raw prompt.
    """
    prompt = task_row["prompt"]

    # Add format instructions
    if task_row["task_type"] == "counting":
        format_instruction = "\n\nProvide your answer in the format: <answer>NUMBER</answer>"
    else:  # yes_no
        format_instruction = "\n\nProvide your answer in the format: <answer>yes or no</answer>"

    content = prompt + format_instruction

    # Apply chat template if tokenizer provided
    if tokenizer is not None:
        messages = [{"role": "user", "content": content}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    return content


@app.cell
def _():
    print("=" * 60)
    print("PHASE 1: SETUP & ENVIRONMENT")
    print("=" * 60)
    return


@app.cell
def _():
    device = get_device()
    print(f"\n✓ Device: {device}")
    return (device,)


@app.cell
def _():
    df_all, train_df, test_df = load_tasks()

    print(f"\n✓ Loaded {len(df_all)} total tasks")
    print(f"  - Training set: {len(train_df)} examples")
    print(f"  - Test set: {len(test_df)} examples")

    # Show task type distribution
    print(f"\nTask type distribution:")
    for task_type in df_all["task_type"].unique():
        count = len(df_all[df_all["task_type"] == task_type])
        print(f"  - {task_type}: {count} examples")

    return test_df, train_df


@app.cell
def _(train_df):
    print("\n" + "-" * 60)
    print("SAMPLE TASKS")
    print("-" * 60)

    # Show one counting example
    _counting_example = train_df[train_df["task_type"] == "counting"].iloc[0]
    print(f"\nCounting Task:")
    print(f"  Prompt: {_counting_example['prompt']}")
    print(f"  Answer: {_counting_example['answer']}")
    print(f"  Formatted prompt (raw):\n    {format_prompt(_counting_example)}")

    # Show one yes/no example
    _yes_no_example = train_df[train_df["task_type"] == "yes_no"].iloc[0]
    print(f"\nYes/No Task:")
    print(f"  Prompt: {_yes_no_example['prompt']}")
    print(f"  Answer: {_yes_no_example['answer']}")
    print(f"  Formatted prompt (raw):\n    {format_prompt(_yes_no_example)}")

    return


@app.cell
def _(device, test_df, train_df):
    print("\n" + "=" * 60)
    print("PHASE 1 SUMMARY")
    print("=" * 60)
    print(f"""
    ✓ Device configured: {device}
    ✓ Data loaded: {len(train_df)} train / {len(test_df)} test examples
    ✓ Task types: counting, yes_no
    ✓ Format instructions: Added to prompts

    Exported functions:
      - get_device() → Returns best available device
      - load_tasks() → Returns (all, train, test) DataFrames
      - format_prompt(row) → Formats task with instructions

    Ready for Phase 2: Reward Functions
    """)
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
