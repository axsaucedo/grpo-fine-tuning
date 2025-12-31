import marimo

__generated_with = "0.18.4"
app = marimo.App()

with app.setup:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from phase_1 import (
        load_reasoning_tasks,
        calculate_correctness_score,
    )


@app.function
def generate_response(prompt, model, tokenizer, device, max_length=150):
    """Generate response from model."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_length = inputs['input_ids'].shape[1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_length,
        num_beams=1,
        do_sample=False,
    )

    new_tokens = outputs[0][input_length:]
    extracted = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return extracted.strip()


@app.cell
def _():
    print("\n" + "="*60)
    print("PHASE 2: BASELINE EVALUATION")
    print("Untrained Model Performance")
    print("="*60)


@app.cell
def _():
    print("\nLoading test datasets...")
    df_all, df_syllogisms, df_prop_logic = load_reasoning_tasks()

    syll_split = int(len(df_syllogisms) * 0.8)
    prop_split = int(len(df_prop_logic) * 0.8)

    syll_test = df_syllogisms.iloc[syll_split:].reset_index(drop=True)
    prop_test = df_prop_logic.iloc[prop_split:].reset_index(drop=True)

    print(f"✓ Loaded {len(syll_test)} Syllogism test examples")
    print(f"✓ Loaded {len(prop_test)} Propositional Logic test examples")

    return syll_test, prop_test


@app.cell
def _():
    print("\n" + "-"*60)
    print("LOADING BASE MODEL")
    print("-"*60)

    model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    print(f"\nLoading model: {model_name}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        device_map="auto",
    )
    model.eval()

    print(f"✓ Model loaded successfully")
    print(f"  Model size: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    return model, tokenizer, device


@app.cell
def _(syll_test, model, tokenizer, device):
    print("\n" + "-"*60)
    print("SYLLOGISM TASK - BASELINE EVALUATION")
    print("-"*60)

    syll_responses = []
    syll_correct = 0

    print(f"\nEvaluating {len(syll_test)} syllogism examples...")

    for _idx, _row in syll_test.iterrows():
        _prompt = f"""Premise 1: {_row['premise1']}
Premise 2: {_row['premise2']}
Conclusion: {_row['conclusion']}

Is this conclusion valid? Answer yes or no.

Provide your answer in the following format:
<think>Your reasoning here</think>
<answer>yes or no</answer>"""
        _resp = generate_response(_prompt, model, tokenizer, device)
        syll_responses.append({
            "prompt": _prompt,
            "response": _resp,
            "ground_truth": _row["label"]
        })

        if calculate_correctness_score(_resp, _row["label"]) > 0.5:
            syll_correct += 1

    syll_accuracy = (syll_correct / len(syll_test)) * 100

    print(f"\nSyllogism Results:")
    print(f"  Accuracy: {syll_accuracy:.1f}% ({syll_correct}/{len(syll_test)})")

    return syll_responses, syll_accuracy, syll_correct


@app.cell
def _(prop_test, model, tokenizer, device):
    print("\n" + "-"*60)
    print("PROPOSITIONAL LOGIC TASK - BASELINE EVALUATION")
    print("-"*60)

    prop_responses = []
    prop_correct = 0

    print(f"\nEvaluating {len(prop_test)} propositional logic examples...")

    for _idx, _row in prop_test.iterrows():
        _prompt = f"""Setup: {_row['setup']}
Problem: {_row['problem']}

Answer true or false.

Provide your answer in the following format:
<think>Your reasoning here</think>
<answer>true or false</answer>"""
        _resp = generate_response(_prompt, model, tokenizer, device)
        prop_responses.append({
            "prompt": _prompt,
            "response": _resp,
            "ground_truth": _row["answer"]
        })

        if calculate_correctness_score(_resp, _row["answer"]) > 0.5:
            prop_correct += 1

    prop_accuracy = (prop_correct / len(prop_test)) * 100

    print(f"\nPropositional Logic Results:")
    print(f"  Accuracy: {prop_accuracy:.1f}% ({prop_correct}/{len(prop_test)})")

    return prop_responses, prop_accuracy, prop_correct


@app.cell
def _(syll_accuracy, prop_accuracy, syll_correct, syll_test, prop_correct, prop_test):
    print("\n" + "="*60)
    print("BASELINE EVALUATION SUMMARY")
    print("="*60)

    print(f"\nTask Difficulty Assessment:")
    print(f"  Syllogism:           {syll_accuracy:.1f}% accuracy")
    print(f"  Propositional Logic: {prop_accuracy:.1f}% accuracy")

    _avg = (syll_accuracy + prop_accuracy) / 2
    print(f"  Average Baseline:    {_avg:.1f}%")

    if syll_accuracy > prop_accuracy:
        print(f"\n  → Syllogism is {syll_accuracy - prop_accuracy:.1f}% easier")
    elif prop_accuracy > syll_accuracy:
        print(f"  → Propositional Logic is {prop_accuracy - syll_accuracy:.1f}% easier")

    print(f"\n✓ Baseline established - ready for SFT training")


@app.cell
def _(syll_responses):
    print("\n" + "="*60)
    print("SAMPLE RESPONSES - SYLLOGISM")
    print("="*60)

    _sample = syll_responses[0]
    print(f"\nPrompt: {_sample['prompt'][:80]}...")
    print(f"Ground Truth: {_sample['ground_truth']}")
    print(f"Response: {_sample['response'][:100]}...")


@app.cell
def _(prop_responses):
    print("\n" + "="*60)
    print("SAMPLE RESPONSES - PROPOSITIONAL LOGIC")
    print("="*60)

    _sample = prop_responses[0]
    print(f"\nPrompt: {_sample['prompt'][:80]}...")
    print(f"Ground Truth: {_sample['ground_truth']}")
    print(f"Response: {_sample['response'][:100]}...")


if __name__ == "__main__":
    app.run()
