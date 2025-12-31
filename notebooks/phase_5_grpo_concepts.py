import marimo

__generated_with = "0.18.4"
app = marimo.App()

with app.setup:
    import torch
    from phase_1_setup import load_tasks, format_prompt, get_device
    from phase_2_rewards import calculate_reward, extract_answer
    from phase_3_baseline import load_model
    from phase_4_generation import generate_group, collect_log_probs


@app.function
def calculate_advantages(rewards):
    """Calculate group-relative advantages (z-score normalization).

    This is the key insight of GRPO:
    - Rewards are normalized within each group
    - No need for a separate critic/value network
    - Positive advantage = better than group average
    - Negative advantage = worse than group average
    """
    rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
    mean = rewards_tensor.mean()
    std = rewards_tensor.std()

    # Avoid division by zero
    if std < 1e-8:
        return torch.zeros_like(rewards_tensor)

    advantages = (rewards_tensor - mean) / (std + 1e-8)
    return advantages


@app.function
def compute_policy_loss(log_probs_list, advantages):
    """Compute GRPO policy gradient loss.

    Loss = -sum(advantage * mean_log_prob)

    - Positive advantage + high log prob → negative loss (good, maximize)
    - Negative advantage + high log prob → positive loss (bad, minimize)
    """
    total_loss = torch.tensor(0.0)

    for log_probs, advantage in zip(log_probs_list, advantages):
        # Mean log prob over response tokens
        mean_log_prob = log_probs.mean()
        # Policy gradient: maximize log prob of high-advantage responses
        total_loss = total_loss - advantage * mean_log_prob

    return total_loss / len(advantages)


@app.cell
def _():
    print("=" * 60)
    print("PHASE 5: GRPO CONCEPTS")
    print("=" * 60)
    return


@app.cell
def _():
    print("\n" + "-" * 60)
    print("WHAT IS GRPO?")
    print("-" * 60)
    print("""
    GRPO = Group Relative Policy Optimization

    Key idea from DeepSeekMath (2024):
    1. Generate G responses for each prompt
    2. Score each response with a reward function
    3. Normalize rewards within each group (z-score)
    4. Update policy using normalized advantages

    Why this works:
    - No need for a separate critic/value network
    - Group normalization provides the baseline
    - Simpler than PPO, similar effectiveness
    """)
    return


@app.cell
def _():
    print("\n" + "-" * 60)
    print("ADVANTAGE CALCULATION DEMO")
    print("-" * 60)

    # Example: 4 responses with different rewards
    _example_rewards = [1.0, 0.3, 0.3, 0.0]
    _advantages = calculate_advantages(_example_rewards)

    print(f"\nExample rewards: {_example_rewards}")
    print(f"Mean: {sum(_example_rewards)/len(_example_rewards):.2f}")
    print(f"Advantages: {[f'{a:.2f}' for a in _advantages.tolist()]}")

    print("\nInterpretation:")
    for _i, (_r, _a) in enumerate(zip(_example_rewards, _advantages)):
        if _a > 0:
            print(f"  Response {_i+1}: reward={_r:.1f} → advantage={_a:+.2f} (REINFORCE)")
        else:
            print(f"  Response {_i+1}: reward={_r:.1f} → advantage={_a:+.2f} (DISCOURAGE)")

    return


@app.cell
def _():
    print("\n" + "-" * 60)
    print("ALL SAME REWARDS → ZERO ADVANTAGES")
    print("-" * 60)

    _same_rewards = [0.5, 0.5, 0.5, 0.5]
    _same_advantages = calculate_advantages(_same_rewards)

    print(f"\nAll same rewards: {_same_rewards}")
    print(f"Advantages: {[f'{a:.2f}' for a in _same_advantages.tolist()]}")
    print("\n→ When all responses are equally good, no learning signal!")
    print("→ This is why variance in responses matters for GRPO")

    return


@app.cell
def _():
    model, tokenizer = load_model()
    return model, tokenizer


@app.cell
def _():
    _df_all, train_df, _test_df = load_tasks()
    return (train_df,)


@app.cell
def _(model, tokenizer, train_df):
    print("\n" + "-" * 60)
    print("LIVE GRPO CALCULATION")
    print("-" * 60)

    # Pick a task
    _task = train_df.iloc[5]  # Use a different task
    _prompt = format_prompt(_task, tokenizer)

    print(f"\nTask: {_task['prompt']}")
    print(f"Ground truth: {_task['answer']}")

    # Generate group of responses
    _responses = generate_group(_prompt, model, tokenizer, n_samples=4)
    _rewards = [calculate_reward(_r, _task['answer']) for _r in _responses]
    _advantages = calculate_advantages(_rewards)

    # Collect log probs for each response
    _log_probs_list = []
    for _r in _responses:
        _lp = collect_log_probs(_prompt, _r, model, tokenizer)
        _log_probs_list.append(_lp)

    print(f"\nResponses and rewards:")
    for _i, (_r, _rw, _adv, _lp) in enumerate(zip(_responses, _rewards, _advantages, _log_probs_list)):
        _extracted = extract_answer(_r)
        print(f"\n  [{_i+1}] Response: '{_r[:40]}...'")
        print(f"      Extracted: '{_extracted}' | Reward: {_rw:.2f} | Advantage: {_adv:+.2f}")
        print(f"      Mean log prob: {_lp.mean().item():.4f}")

    # Compute policy loss
    _loss = compute_policy_loss(_log_probs_list, _advantages)
    print(f"\n  Policy Loss: {_loss.item():.4f}")
    print(f"  (This loss would be used to update the model)")

    return


@app.cell
def _():
    print("\n" + "-" * 60)
    print("GRPO vs PPO")
    print("-" * 60)
    print("""
                    PPO                         GRPO
    ─────────────────────────────────────────────────────
    Baseline        Learned value network       Group mean reward
    Critic          Required (expensive)        Not needed
    Training        On-policy (slow)            Can be batched
    Complexity      High                        Lower
    Memory          2 networks                  1 network

    GRPO Key Insight:
    "The group provides its own baseline - no critic needed!"
    """)
    return


@app.cell
def _():
    print("\n" + "=" * 60)
    print("PHASE 5 SUMMARY")
    print("=" * 60)
    print("""
    ✓ calculate_advantages(rewards) → Group-relative z-score normalization
    ✓ compute_policy_loss(log_probs, advantages) → GRPO loss function

    Key concepts:
    1. Generate G responses per prompt
    2. Score with reward function
    3. Normalize advantages within group
    4. Update policy: reinforce high-advantage, discourage low-advantage

    Ready for Phase 6: Toy GRPO Training Loop
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
