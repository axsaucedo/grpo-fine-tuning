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
    """Load tasks and split into train/test sets."""
    data_path = Path(__file__).parent.parent / "data" / "counting_tasks.json"
    df = pd.read_json(data_path)
    
    # Split 80/20 train/test
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    
    return df, train_df, test_df


@app.function
def format_prompt(task_row, tokenizer=None):
    """Format a task row into a prompt string with format instructions."""
    prompt = task_row["prompt"]
    
    # Simple format instruction for yes/no
    format_instruction = "\n\nAnswer with just: <answer>yes</answer> or <answer>no</answer>"
    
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
    return device,


@app.cell
def _():
    df_all, train_df, test_df = load_tasks()
    
    print(f"\n✓ Loaded {len(df_all)} total tasks")
    print(f"  - Training set: {len(train_df)} examples")
    print(f"  - Test set: {len(test_df)} examples")
    
    # Show answer distribution
    yes_count = len(df_all[df_all["answer"] == "yes"])
    no_count = len(df_all[df_all["answer"] == "no"])
    print(f"\nAnswer distribution: {yes_count} yes, {no_count} no")
    
    return df_all, train_df, test_df


@app.cell
def _(train_df):
    print("\n" + "-" * 60)
    print("SAMPLE TASKS")
    print("-" * 60)
    
    print("\nYes/No arithmetic questions:")
    for _i in range(min(4, len(train_df))):
        _ex = train_df.iloc[_i]
        print(f"  [{_i+1}] {_ex['prompt']} → {_ex['answer']}")
    
    print(f"\nFormatted prompt:")
    _ex = train_df.iloc[0]
    print(f"  {format_prompt(_ex)}")
    
    return


@app.cell
def _(device, train_df, test_df):
    print("\n" + "=" * 60)
    print("PHASE 1 SUMMARY")
    print("=" * 60)
    print(f"""
✓ Device configured: {device}
✓ Data loaded: {len(train_df)} train / {len(test_df)} test examples
✓ Task type: yes/no arithmetic questions

Exported functions:
  - get_device() → Returns best available device
  - load_tasks() → Returns (all, train, test) DataFrames
  - format_prompt(row, tokenizer) → Formats task with instructions

Ready for Phase 2: Reward Functions
""")
    return


if __name__ == "__main__":
    app.run()
