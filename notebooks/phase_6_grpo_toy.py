import marimo

__generated_with = "0.18.4"
app = marimo.App()

with app.setup:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from phase_1_setup import load_tasks, format_prompt, get_device
    from phase_2_rewards import calculate_reward, extract_answer
    from phase_3_baseline import load_model, evaluate_model
    from phase_4_generation import generate_group
    from phase_5_grpo_concepts import calculate_advantages


@app.function
def setup_lora_model(model):
    """Wrap model with LoRA adapters for efficient fine-tuning."""
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    lora_model = get_peft_model(model, lora_config)
    
    trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in lora_model.parameters())
    print(f"✓ LoRA: {trainable:,} trainable / {total:,} total ({100*trainable/total:.2f}%)")
    
    return lora_model


@app.function
def run_toy_grpo(model, tokenizer, train_df, n_epochs=3, batch_size=4, n_samples=4, lr=1e-4):
    """Run improved GRPO training with batch-level advantage normalization.
    
    Key improvements over naive implementation:
    1. Batch-level advantage normalization (not per-task)
    2. Entropy bonus for exploration
    3. Higher temperature for exploration
    """
    import random
    
    device = next(model.parameters()).device
    
    # Setup LoRA
    lora_model = setup_lora_model(model)
    optimizer = torch.optim.AdamW(lora_model.parameters(), lr=lr)
    
    history = []
    print(f"\nTraining: {n_epochs} epochs, batch_size={batch_size}, n_samples={n_samples}")
    print("-" * 50)
    
    for epoch in range(n_epochs):
        indices = list(range(len(train_df)))
        random.shuffle(indices)
        
        epoch_rewards = []
        
        # Process in batches
        for batch_start in range(0, len(indices), batch_size):
            batch_indices = indices[batch_start:batch_start + batch_size]
            
            lora_model.train()
            
            # Collect all responses and rewards for the batch
            batch_data = []
            all_rewards = []
            
            for idx in batch_indices:
                task = train_df.iloc[idx]
                prompt = format_prompt(task, tokenizer)
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                input_len = inputs["input_ids"].shape[1]
                
                with torch.no_grad():
                    outputs = lora_model.generate(
                        **inputs, max_new_tokens=20, do_sample=True, 
                        temperature=0.8,  # Higher for exploration
                        num_return_sequences=n_samples, 
                        pad_token_id=tokenizer.eos_token_id
                    )
                
                for i in range(n_samples):
                    resp = tokenizer.decode(outputs[i][input_len:], skip_special_tokens=True).strip()
                    reward = calculate_reward(resp, task['answer'])
                    
                    batch_data.append({
                        "prompt": prompt,
                        "response": resp,
                        "input_len": input_len,
                        "reward": reward
                    })
                    all_rewards.append(reward)
            
            epoch_rewards.extend(all_rewards)
            
            # BATCH-LEVEL advantage normalization
            rewards_t = torch.tensor(all_rewards, dtype=torch.float32)
            mean_r = rewards_t.mean()
            std_r = rewards_t.std()
            
            if std_r > 1e-8:
                advantages = (rewards_t - mean_r) / (std_r + 1e-8)
            else:
                advantages = torch.zeros_like(rewards_t)
            
            # Compute loss
            total_loss = torch.tensor(0.0, device=device, requires_grad=True)
            valid = 0
            
            for i, data in enumerate(batch_data):
                if len(data["response"]) == 0:
                    continue
                valid += 1
                
                full_text = data["prompt"] + data["response"]
                full_inputs = tokenizer(full_text, return_tensors="pt").to(device)
                input_len = data["input_len"]
                
                out = lora_model(**full_inputs)
                logits = out.logits[:, input_len-1:-1, :]
                
                target_ids = full_inputs["input_ids"][:, input_len:]
                log_probs = F.log_softmax(logits, dim=-1)
                token_lp = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
                
                # Policy gradient loss
                adv = advantages[i].item()
                pg_loss = -adv * token_lp.mean()
                
                # Entropy bonus for exploration
                probs = F.softmax(logits, dim=-1)
                entropy = -(probs * log_probs).sum(dim=-1).mean()
                entropy_bonus = -0.01 * entropy
                
                total_loss = total_loss + pg_loss + entropy_bonus
            
            if valid > 0:
                total_loss = total_loss / valid
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_model.parameters(), max_norm=1.0)
                optimizer.step()
        
        avg_reward = sum(epoch_rewards) / len(epoch_rewards) if epoch_rewards else 0
        print(f"Epoch {epoch+1}/{n_epochs} | Avg Reward: {avg_reward:.3f}")
        history.append({"epoch": epoch+1, "avg_reward": avg_reward})
    
    print("-" * 50)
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
    print(f"\n✓ Train: {len(train_df)}, Test: {len(test_df)}")
    return train_df, test_df


@app.cell
def _(model, tokenizer, test_df):
    print("\n" + "-" * 60)
    print("BASELINE")
    print("-" * 60)
    
    baseline_results, baseline_acc, baseline_reward = evaluate_model(model, tokenizer, test_df)
    print(f"Accuracy: {baseline_acc:.1f}% | Reward: {baseline_reward:.3f}")
    
    return baseline_results, baseline_acc, baseline_reward


@app.cell
def _(model, tokenizer, train_df):
    print("\n" + "-" * 60)
    print("TOY GRPO TRAINING")
    print("-" * 60)
    
    trained_model, history = run_toy_grpo(
        model, tokenizer, train_df, 
        n_epochs=3, batch_size=4, n_samples=4, lr=1e-4
    )
    
    return trained_model, history


@app.cell
def _(history):
    print("\n" + "-" * 60)
    print("TRAINING PROGRESS")
    print("-" * 60)
    
    _rewards = [h["avg_reward"] for h in history]
    for _i, _r in enumerate(_rewards):
        print(f"  Epoch {_i+1}: {_r:.3f}")
    print(f"  Improvement: {_rewards[-1] - _rewards[0]:+.3f}")
    
    return


@app.cell
def _(trained_model, tokenizer, test_df, baseline_acc, baseline_reward):
    print("\n" + "-" * 60)
    print("AFTER TRAINING")
    print("-" * 60)
    
    trained_model.eval()
    final_results, final_acc, final_reward = evaluate_model(trained_model, tokenizer, test_df)
    
    print(f"\nAccuracy: {baseline_acc:.1f}% → {final_acc:.1f}% ({final_acc - baseline_acc:+.1f}%)")
    print(f"Reward:   {baseline_reward:.3f} → {final_reward:.3f} ({final_reward - baseline_reward:+.3f})")
    
    return final_results, final_acc, final_reward


@app.cell
def _(final_results):
    print("\n" + "-" * 60)
    print("SAMPLE RESPONSES")
    print("-" * 60)
    
    for _i, _r in enumerate(final_results[:6]):
        _mark = '✓' if _r['correct'] else '✗'
        print(f"  {_r['prompt'][:30]}... → '{_r['extracted']}' (truth: {_r['ground_truth']}) {_mark}")
    
    return


@app.cell
def _(baseline_acc, final_acc, baseline_reward, final_reward):
    print("\n" + "=" * 60)
    print("PHASE 6 SUMMARY")
    print("=" * 60)
    print(f"""
✓ Improved toy GRPO with:
  - Batch-level advantage normalization
  - Entropy bonus for exploration
  - Higher temperature for exploration

Results:
  Baseline: {baseline_acc:.1f}% accuracy, {baseline_reward:.3f} reward
  Trained:  {final_acc:.1f}% accuracy, {final_reward:.3f} reward

Key insights:
  - Per-task advantage normalization fails (zero signal)
  - Batch-level normalization provides learning signal
  - Entropy bonus prevents mode collapse

Ready for Phase 7: TRL Integration
""")
    return


if __name__ == "__main__":
    app.run()
