import marimo

__generated_with = "0.18.4"
app = marimo.App()

with app.setup:
    import torch
    from phase_1_setup import load_tasks, format_prompt, get_device
    from phase_2_rewards import calculate_reward, extract_answer
    from phase_3_baseline import load_model, generate_response


@app.function
def generate_group(prompt, model, tokenizer, n_samples=4, temperature=0.8, max_new_tokens=50):
    """Generate n_samples responses for a single prompt using sampling."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_length = inputs["input_ids"].shape[1]
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            num_return_sequences=n_samples,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    responses = []
    for i in range(n_samples):
        new_tokens = outputs[i][input_length:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        responses.append(response.strip())
    
    return responses


@app.function
def collect_log_probs(prompt, response, model, tokenizer):
    """Compute log probabilities for a response given a prompt."""
    device = next(model.parameters()).device
    
    # Concatenate prompt and response
    full_text = prompt + response
    inputs = tokenizer(full_text, return_tensors="pt").to(device)
    
    # Get prompt length to mask loss
    prompt_inputs = tokenizer(prompt, return_tensors="pt")
    prompt_length = prompt_inputs["input_ids"].shape[1]
    
    # Forward pass
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
    
    # Compute log probs for response tokens only
    # Shift logits and labels for causal LM
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = inputs["input_ids"][:, 1:].contiguous()
    
    # Compute log softmax
    log_probs = torch.log_softmax(shift_logits, dim=-1)
    
    # Gather log probs for actual tokens
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
    
    # Mask out prompt tokens (we only want response log probs)
    # prompt_length - 1 because of the shift
    response_log_probs = token_log_probs[:, prompt_length-1:]
    
    return response_log_probs


@app.function
def batch_generate(task_rows, model, tokenizer, n_samples=4):
    """Generate multiple samples for each task in batch."""
    all_results = []
    
    for idx, row in task_rows.iterrows():
        prompt = format_prompt(row, tokenizer)
        responses = generate_group(prompt, model, tokenizer, n_samples=n_samples)
        rewards = [calculate_reward(r, row["answer"]) for r in responses]
        
        all_results.append({
            "task_idx": idx,
            "prompt": row["prompt"],
            "formatted_prompt": prompt,
            "ground_truth": row["answer"],
            "responses": responses,
            "rewards": rewards,
        })
    
    return all_results


@app.cell
def _():
    print("=" * 60)
    print("PHASE 4: RESPONSE GENERATION")
    print("=" * 60)
    return


@app.cell
def _():
    model, tokenizer = load_model()
    return model, tokenizer


@app.cell
def _():
    _df_all, train_df, _test_df = load_tasks()
    print(f"\n✓ Training set: {len(train_df)} examples")
    return train_df,


@app.cell
def _(model, tokenizer, train_df):
    print("\n" + "-" * 60)
    print("SINGLE PROMPT GROUP GENERATION")
    print("-" * 60)
    
    # Take one task
    _sample_task = train_df.iloc[0]
    _prompt = format_prompt(_sample_task, tokenizer)
    
    print(f"\nTask: {_sample_task['prompt']}")
    print(f"Ground truth: {_sample_task['answer']}")
    
    # Generate group of responses
    _responses = generate_group(_prompt, model, tokenizer, n_samples=4)
    _rewards = [calculate_reward(_r, _sample_task['answer']) for _r in _responses]
    
    print(f"\nGenerated {len(_responses)} responses:")
    for _i, (_r, _rw) in enumerate(zip(_responses, _rewards)):
        _extracted = extract_answer(_r)
        print(f"  [{_i+1}] '{_r[:50]}...' → extracted='{_extracted}' → reward={_rw:.2f}")
    
    return


@app.cell
def _(model, tokenizer, train_df):
    print("\n" + "-" * 60)
    print("LOG PROBABILITY EXTRACTION")
    print("-" * 60)
    
    _sample_task = train_df.iloc[0]
    _prompt = format_prompt(_sample_task, tokenizer)
    
    # Generate one response
    _response = generate_response(_prompt, model, tokenizer)
    
    # Get log probs
    _log_probs = collect_log_probs(_prompt, _response, model, tokenizer)
    
    print(f"\nPrompt length: {len(tokenizer.encode(_prompt))} tokens")
    print(f"Response: '{_response[:50]}...'")
    print(f"Response log probs shape: {_log_probs.shape}")
    print(f"Mean log prob: {_log_probs.mean().item():.4f}")
    print(f"Sum log prob: {_log_probs.sum().item():.4f}")
    
    return


@app.cell
def _(model, tokenizer, train_df):
    print("\n" + "-" * 60)
    print("BATCH GENERATION TEST")
    print("-" * 60)
    
    # Take first 3 tasks
    _batch = train_df.head(3)
    _results = batch_generate(_batch, model, tokenizer, n_samples=2)
    
    print(f"\nGenerated responses for {len(_results)} tasks:")
    for _r in _results:
        print(f"\n  Task: {_r['prompt'][:40]}...")
        print(f"  Ground truth: {_r['ground_truth']}")
        for _i, (_resp, _rew) in enumerate(zip(_r['responses'], _r['rewards'])):
            print(f"    Response {_i+1}: '{_resp[:30]}...' → reward={_rew:.2f}")
    
    return


@app.cell
def _():
    print("\n" + "=" * 60)
    print("PHASE 4 SUMMARY")
    print("=" * 60)
    print("""
✓ Group generation: generate_group(prompt, model, tokenizer, n_samples)
✓ Log probability extraction: collect_log_probs(prompt, response, model, tokenizer)
✓ Batch processing: batch_generate(task_rows, model, tokenizer, n_samples)

These functions enable GRPO training:
  - Generate multiple responses per prompt (the "G" in GRPO)
  - Extract log probabilities for policy gradient computation
  - Batch processing for efficiency

Ready for Phase 5: GRPO Concepts
""")
    return


if __name__ == "__main__":
    app.run()
