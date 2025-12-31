import marimo

__generated_with = "0.18.4"
app = marimo.App()

with app.setup:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from phase_1_setup import load_tasks, format_prompt, get_device
    from phase_2_rewards import calculate_reward, calculate_correctness_score, extract_answer


@app.function
def load_model():
    """Load SmolLM2-135M-Instruct model and tokenizer."""
    model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    device = get_device()
    
    print(f"Loading model: {model_name}")
    print(f"Device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map="auto" if device != "cpu" else None,
    )
    
    if device == "cpu":
        model = model.to(device)
    
    model.eval()
    
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"✓ Model loaded: {param_count:.1f}M parameters")
    
    return model, tokenizer


@app.function
def generate_response(prompt, model, tokenizer, max_new_tokens=50):
    """Generate a single response from the model."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_length = inputs["input_ids"].shape[1]
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # Extract only the new tokens
    new_tokens = outputs[0][input_length:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return response.strip()


@app.function
def evaluate_model(model, tokenizer, test_df):
    """Evaluate model on test set and return metrics."""
    results = []
    correct = 0
    total_reward = 0.0
    
    for idx, row in test_df.iterrows():
        prompt = format_prompt(row, tokenizer)  # Use chat template
        response = generate_response(prompt, model, tokenizer)
        reward = calculate_reward(response, row["answer"])
        is_correct = calculate_correctness_score(response, row["answer"]) > 0.5
        
        results.append({
            "prompt": row["prompt"],
            "ground_truth": row["answer"],
            "response": response,
            "extracted": extract_answer(response),
            "reward": reward,
            "correct": is_correct,
        })
        
        if is_correct:
            correct += 1
        total_reward += reward
    
    accuracy = correct / len(test_df) * 100
    avg_reward = total_reward / len(test_df)
    
    return results, accuracy, avg_reward


@app.cell
def _():
    print("=" * 60)
    print("PHASE 3: BASELINE EVALUATION")
    print("=" * 60)
    return


@app.cell
def _():
    model, tokenizer = load_model()
    return model, tokenizer


@app.cell
def _():
    _df_all, _train_df, test_df = load_tasks()
    print(f"\n✓ Test set loaded: {len(test_df)} examples")
    return test_df,


@app.cell
def _(model, tokenizer, test_df):
    print("\n" + "-" * 60)
    print("RUNNING BASELINE EVALUATION")
    print("-" * 60)
    
    results, accuracy, avg_reward = evaluate_model(model, tokenizer, test_df)
    
    print(f"\n✓ Evaluation complete!")
    print(f"  Accuracy: {accuracy:.1f}%")
    print(f"  Average reward: {avg_reward:.3f}")
    
    return results, accuracy, avg_reward


@app.cell
def _(results):
    print("\n" + "-" * 60)
    print("SAMPLE RESULTS (first 5)")
    print("-" * 60)
    
    for i, r in enumerate(results[:5]):
        print(f"\n[{i+1}] {r['prompt'][:50]}...")
        print(f"    Ground truth: {r['ground_truth']}")
        print(f"    Response: {r['response'][:60]}...")
        print(f"    Extracted: '{r['extracted']}'")
        print(f"    Correct: {'✓' if r['correct'] else '✗'} | Reward: {r['reward']:.2f}")
    
    return


@app.cell
def _(results):
    print("\n" + "-" * 60)
    print("ERROR ANALYSIS")
    print("-" * 60)
    
    # Count format compliance
    _format_ok = sum(1 for r in results if "<answer>" in r["response"].lower())
    print(f"\nFormat compliance: {_format_ok}/{len(results)} ({_format_ok/len(results)*100:.0f}%)")
    
    # Count by task type (infer from prompt)
    _counting_results = [r for r in results if "Count" in r["prompt"]]
    _yesno_results = [r for r in results if "equal to" in r["prompt"]]
    
    if _counting_results:
        _counting_correct = sum(1 for r in _counting_results if r["correct"])
        print(f"Counting tasks: {_counting_correct}/{len(_counting_results)} correct")
    
    if _yesno_results:
        _yesno_correct = sum(1 for r in _yesno_results if r["correct"])
        print(f"Yes/No tasks: {_yesno_correct}/{len(_yesno_results)} correct")
    
    return


@app.cell
def _(accuracy, avg_reward):
    print("\n" + "=" * 60)
    print("PHASE 3 SUMMARY")
    print("=" * 60)
    print(f"""
✓ Model: SmolLM2-135M-Instruct
✓ Baseline accuracy: {accuracy:.1f}%
✓ Baseline avg reward: {avg_reward:.3f}

Exported functions:
  - load_model() → Returns (model, tokenizer)
  - generate_response(prompt, model, tokenizer) → Response string
  - evaluate_model(model, tokenizer, test_df) → (results, accuracy, avg_reward)

Ready for Phase 4: Response Generation
""")
    return


if __name__ == "__main__":
    app.run()
