import marimo

__generated_with = "0.18.4"
app = marimo.App()

with app.setup:
    import torch
    from peft import LoraConfig, get_peft_model
    from phase_1_setup import load_tasks, format_prompt, get_device
    from phase_2_rewards import calculate_reward, extract_answer
    from phase_3_baseline import load_model, evaluate_model
    from phase_4_generation import generate_group, collect_log_probs
    from phase_5_grpo_concepts import calculate_advantages, compute_policy_loss


@app.function
def setup_lora_model(model):
    """Wrap model with LoRA adapters for efficient fine-tuning."""
    lora_config = LoraConfig(
        r=8,  # Low rank for speed
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    lora_model = get_peft_model(model, lora_config)
    
    # Count trainable params
    trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in lora_model.parameters())
    
    print(f"✓ LoRA applied: {trainable:,} trainable / {total:,} total ({100*trainable/total:.2f}%)")
    
    return lora_model


@app.function
def grpo_train_step(prompt, ground_truth, model, tokenizer, optimizer, n_samples=4):
    """Single GRPO training step - educational implementation.
    
    Returns: (mean_reward, loss_value, responses, rewards, advantages)
    """
    model.train()
    
    # 1. Generate group of responses
    responses = generate_group(prompt, model, tokenizer, n_samples=n_samples, temperature=0.8)
    
    # 2. Calculate rewards
    rewards = [calculate_reward(r, ground_truth) for r in responses]
    
    # 3. Compute group-relative advantages
    advantages = calculate_advantages(rewards)
    
    # 4. Collect log probabilities (with gradients this time)
    log_probs_list = []
    for response in responses:
        # Need to recompute with gradients enabled
        device = next(model.parameters()).device
        full_text = prompt + response
        inputs = tokenizer(full_text, return_tensors="pt").to(device)
        prompt_inputs = tokenizer(prompt, return_tensors="pt")
        prompt_length = prompt_inputs["input_ids"].shape[1]
        
        outputs = model(**inputs)
        logits = outputs.logits
        
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = inputs["input_ids"][:, 1:].contiguous()
        log_probs = torch.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
        response_log_probs = token_log_probs[:, prompt_length-1:]
        
        log_probs_list.append(response_log_probs)
    
    # 5. Compute policy loss
    loss = compute_policy_loss(log_probs_list, advantages)
    
    # 6. Backward pass
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    
    mean_reward = sum(rewards) / len(rewards)
    
    return mean_reward, loss.item(), responses, rewards, advantages.tolist()


@app.function
def run_toy_grpo(model, tokenizer, train_df, n_steps=10, n_samples=4, lr=5e-5):
    """Run a mini GRPO training loop for demonstration.
    
    Returns: training_history (list of dicts)
    """
    # Setup LoRA and optimizer
    lora_model = setup_lora_model(model)
    optimizer = torch.optim.AdamW(lora_model.parameters(), lr=lr)
    
    history = []
    
    print(f"\nStarting toy GRPO training: {n_steps} steps")
    print("-" * 50)
    
    for step in range(n_steps):
        # Sample a random task
        task_idx = step % len(train_df)
        task = train_df.iloc[task_idx]
        prompt = format_prompt(task, tokenizer)
        
        # Run training step
        mean_reward, loss, responses, rewards, advantages = grpo_train_step(
            prompt, task["answer"], lora_model, tokenizer, optimizer, n_samples=n_samples
        )
        
        history.append({
            "step": step + 1,
            "task": task["prompt"][:30],
            "mean_reward": mean_reward,
            "loss": loss,
            "rewards": rewards,
            "best_response": responses[rewards.index(max(rewards))][:50],
        })
        
        # Progress update
        if (step + 1) % 2 == 0 or step == 0:
            print(f"Step {step+1:2d} | Reward: {mean_reward:.3f} | Loss: {loss:+.4f}")
    
    print("-" * 50)
    print("Training complete!")
    
    return lora_model, history


@app.cell
def _():
    print("=" * 60)
    print("PHASE 6: TOY GRPO TRAINING")
    print("=" * 60)
    return


@app.cell
def _():
    model, tokenizer = load_model()
    return model, tokenizer


@app.cell
def _():
    _df_all, train_df, test_df = load_tasks()
    print(f"\n✓ Training set: {len(train_df)} examples")
    print(f"✓ Test set: {len(test_df)} examples")
    return train_df, test_df


@app.cell
def _(model, tokenizer, test_df):
    print("\n" + "-" * 60)
    print("BASELINE (Before Training)")
    print("-" * 60)
    
    baseline_results, baseline_acc, baseline_reward = evaluate_model(model, tokenizer, test_df)
    
    print(f"\nBaseline accuracy: {baseline_acc:.1f}%")
    print(f"Baseline avg reward: {baseline_reward:.3f}")
    
    return baseline_results, baseline_acc, baseline_reward


@app.cell
def _(model, tokenizer, train_df):
    print("\n" + "-" * 60)
    print("TOY GRPO TRAINING")
    print("-" * 60)
    
    # Run toy training - 10 steps should take ~1-2 minutes
    trained_model, training_history = run_toy_grpo(
        model, tokenizer, train_df, 
        n_steps=10, 
        n_samples=4, 
        lr=1e-4
    )
    
    return trained_model, training_history


@app.cell
def _(training_history):
    print("\n" + "-" * 60)
    print("TRAINING HISTORY")
    print("-" * 60)
    
    _rewards = [h["mean_reward"] for h in training_history]
    _losses = [h["loss"] for h in training_history]
    
    print(f"\nReward progression:")
    print(f"  First step:  {_rewards[0]:.3f}")
    print(f"  Last step:   {_rewards[-1]:.3f}")
    print(f"  Mean:        {sum(_rewards)/len(_rewards):.3f}")
    print(f"  Max:         {max(_rewards):.3f}")
    
    print(f"\nLoss progression:")
    print(f"  First step:  {_losses[0]:+.4f}")
    print(f"  Last step:   {_losses[-1]:+.4f}")
    
    return


@app.cell
def _(trained_model, tokenizer, test_df, baseline_acc, baseline_reward):
    print("\n" + "-" * 60)
    print("EVALUATION (After Training)")
    print("-" * 60)
    
    trained_model.eval()
    trained_results, trained_acc, trained_reward = evaluate_model(trained_model, tokenizer, test_df)
    
    print(f"\nAfter training accuracy: {trained_acc:.1f}%")
    print(f"After training avg reward: {trained_reward:.3f}")
    
    print(f"\n--- Comparison ---")
    print(f"Accuracy: {baseline_acc:.1f}% → {trained_acc:.1f}% ({trained_acc - baseline_acc:+.1f}%)")
    print(f"Reward:   {baseline_reward:.3f} → {trained_reward:.3f} ({trained_reward - baseline_reward:+.3f})")
    
    return trained_results, trained_acc, trained_reward


@app.cell
def _(trained_results):
    print("\n" + "-" * 60)
    print("SAMPLE TRAINED RESPONSES")
    print("-" * 60)
    
    for _i, _r in enumerate(trained_results[:5]):
        print(f"\n[{_i+1}] {_r['prompt'][:40]}...")
        print(f"    Ground truth: {_r['ground_truth']}")
        print(f"    Response: {_r['response'][:50]}...")
        print(f"    Extracted: '{_r['extracted']}' | Correct: {'✓' if _r['correct'] else '✗'}")
    
    return


@app.cell
def _(baseline_acc, trained_acc, baseline_reward, trained_reward):
    print("\n" + "=" * 60)
    print("PHASE 6 SUMMARY")
    print("=" * 60)
    print(f"""
✓ Implemented toy GRPO training loop
✓ LoRA fine-tuning for efficiency (only ~0.5% params trainable)
✓ 10 training steps completed

Results:
  Baseline: {baseline_acc:.1f}% accuracy, {baseline_reward:.3f} reward
  Trained:  {trained_acc:.1f}% accuracy, {trained_reward:.3f} reward

Exported functions:
  - setup_lora_model(model) → LoRA-wrapped model
  - grpo_train_step(prompt, truth, model, tokenizer, opt) → Single step
  - run_toy_grpo(model, tokenizer, train_df, n_steps) → Training loop

Ready for Phase 7: TRL Integration
""")
    return


if __name__ == "__main__":
    app.run()
