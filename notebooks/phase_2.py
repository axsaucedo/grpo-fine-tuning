import marimo

__generated_with = "0.18.4"
app = marimo.App()

with app.setup:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import random
    from phase_1 import (
        load_reasoning_tasks,
        extract_answer,
        calculate_correctness_score,
    )


@app.function
def generate_response(prompt, model, tokenizer, device, max_length=150):
    """Generate response from model."""
    if model is None or tokenizer is None:
        # Mock response for demonstration
        answers = ["yes", "no", "true", "false"]
        think_text = "This is a reasoning step."
        answer = random.choice(answers)
        return f"<think>{think_text}</think>\n<answer>{answer}</answer>"

    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=max_length,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response[len(prompt):]
    except Exception as e:
        print(f"Generation error: {e}")
        return ""


@app.cell
def _():
    print("\n" + "="*60)
    print("PHASE 2: BASELINE EVALUATION")
    print("Untrained Model Performance")
    print("="*60)

    # Load datasets
    print("\nLoading test datasets...")
    df_all, df_syllogisms, df_prop_logic = load_reasoning_tasks()
    return df_prop_logic, df_syllogisms


@app.cell
def _(df_prop_logic, df_syllogisms):
    # 80/20 split
    _syll_split = int(len(df_syllogisms) * 0.8)
    _prop_split = int(len(df_prop_logic) * 0.8)

    _syll_test = df_syllogisms.iloc[_syll_split:].reset_index(drop=True)
    _prop_test = df_prop_logic.iloc[_prop_split:].reset_index(drop=True)

    print(f"✓ Loaded {len(_syll_test)} Syllogism test examples")
    print(f"✓ Loaded {len(_prop_test)} Propositional Logic test examples")

    # Load model
    print("\n" + "-"*60)
    print("LOADING BASE MODEL")
    print("-"*60)

    _model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    print(f"\nLoading model: {_model_name}")

    try:
        _device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Device: {_device}")

        _tokenizer = AutoTokenizer.from_pretrained(_model_name)
        _model = AutoModelForCausalLM.from_pretrained(
            _model_name,
            dtype=torch.float32,
            device_map="auto",
        )

        _model.eval()
        print(f"✓ Model loaded successfully")
        print(f"  Model size: {sum(p.numel() for p in _model.parameters()) / 1e6:.1f}M parameters")

    except Exception as e:
        print(f"⚠ Model loading failed: {e}")
        print("Using mock responses for demonstration...")
        _model = None
        _tokenizer = None

    # Evaluate syllogisms
    print("\n" + "-"*60)
    print("SYLLOGISM TASK - BASELINE EVALUATION")
    print("-"*60)

    _syll_responses = []
    _syll_correct = 0

    print(f"\nEvaluating {len(_syll_test)} syllogism examples...")

    for _idx, _syll_row in _syll_test.iterrows():
        _prompt = f"Premise 1: {_syll_row['premise1']}\nPremise 2: {_syll_row['premise2']}\nConclusion: {_syll_row['conclusion']}\nIs this conclusion valid? Answer yes or no."
        _syll_resp = generate_response(_prompt, _model, _tokenizer, _device)
        _syll_responses.append({
            "prompt": _prompt,
            "response": _syll_resp,
            "ground_truth": _syll_row["label"]
        })

        _syll_correctness = calculate_correctness_score(_syll_resp, _syll_row["label"])
        if _syll_correctness > 0.5:
            _syll_correct += 1

    _syll_accuracy = (_syll_correct / len(_syll_test)) * 100 if len(_syll_test) > 0 else 0

    print(f"\nSyllogism Results:")
    print(f"  Accuracy: {_syll_accuracy:.1f}% ({_syll_correct}/{len(_syll_test)})")

    # Evaluate propositional logic
    print("\n" + "-"*60)
    print("PROPOSITIONAL LOGIC TASK - BASELINE EVALUATION")
    print("-"*60)

    _prop_responses = []
    _prop_correct = 0

    print(f"\nEvaluating {len(_prop_test)} propositional logic examples...")

    for _idx, _prop_row in _prop_test.iterrows():
        _prompt = f"Setup: {_prop_row['setup']}\nProblem: {_prop_row['problem']}\nAnswer true or false."
        _prop_resp = generate_response(_prompt, _model, _tokenizer, _device)
        _prop_responses.append({
            "prompt": _prompt,
            "response": _prop_resp,
            "ground_truth": _prop_row["answer"]
        })

        _prop_correctness = calculate_correctness_score(_prop_resp, _prop_row["answer"])
        if _prop_correctness > 0.5:
            _prop_correct += 1

    _prop_accuracy = (_prop_correct / len(_prop_test)) * 100 if len(_prop_test) > 0 else 0

    print(f"\nPropositional Logic Results:")
    print(f"  Accuracy: {_prop_accuracy:.1f}% ({_prop_correct}/{len(_prop_test)})")

    # Summary
    print("\n" + "="*60)
    print("BASELINE EVALUATION SUMMARY")
    print("="*60)

    print(f"\nTask Difficulty Assessment:")
    print(f"  Syllogism (Easier):           {_syll_accuracy:.1f}% accuracy")
    print(f"  Propositional Logic (Harder): {_prop_accuracy:.1f}% accuracy")

    __avg_accuracy = (_syll_accuracy + _prop_accuracy) / 2
    print(f"\n  Average Baseline: {__avg_accuracy:.1f}%")

    if _syll_accuracy > _prop_accuracy:
        print(f"\n  → Syllogism is {_syll_accuracy - _prop_accuracy:.1f}% easier for untrained model")
    elif _prop_accuracy > _syll_accuracy:
        print(f"\n  → Propositional Logic is {_prop_accuracy - _syll_accuracy:.1f}% easier for untrained model")
    else:
        print(f"\n  → Both tasks have equal difficulty")

    print(f"\n✓ Baseline established - ready for SFT training")

    # Sample responses
    print("\n" + "="*60)
    print("SAMPLE RESPONSES - SYLLOGISM TASK")
    print("="*60)

    if len(_syll_responses) > 0:
        __syll_sample = _syll_responses[0]
        print(f"\nExample 1:")
        print(f"Prompt: {__syll_sample['prompt'][:80]}...")
        print(f"Ground Truth: {__syll_sample['ground_truth']}")
        print(f"Response: {__syll_sample['response'][:100]}...")

    print("\n" + "="*60)
    print("SAMPLE RESPONSES - PROPOSITIONAL LOGIC TASK")
    print("="*60)

    if len(_prop_responses) > 0:
        __prop_sample = _prop_responses[0]
        print(f"\nExample 1:")
        print(f"Prompt: {__prop_sample['prompt'][:80]}...")
        print(f"Ground Truth: {__prop_sample['ground_truth']}")
        print(f"Response: {__prop_sample['response'][:100]}...")
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
