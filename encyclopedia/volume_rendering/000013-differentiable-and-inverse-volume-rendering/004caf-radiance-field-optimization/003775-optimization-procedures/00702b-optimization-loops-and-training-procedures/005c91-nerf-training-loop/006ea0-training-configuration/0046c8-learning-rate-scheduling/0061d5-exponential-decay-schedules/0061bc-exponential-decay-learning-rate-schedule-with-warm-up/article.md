# Exponential Decay Learning Rate Schedule with Warm-up

Also called: Adam Optimization with Exponential LR Decay and Warm-up, Exponential Decay with Warm-up, Exponential LR Decay with Warm-up, Exposure Optimization, Warm-up and Exponential Decay LR Schedule

## Overview
This schedule applies a constant scaled learning rate for an initial delay period, followed by exponential decay to a target final rate, primarily to stabilize per-camera exposure optimization in sparse-view radiance field training [S1, S2]. It differs from standard exponential decay by explicitly decoupling the initial training phase from the decay phase using a fixed multiplier [G].

## How it works
**Inputs and Outputs:**
- $lr_{initial}$: Starting learning rate ($1 \times 10^{-3}$ [S1] or $2 \times 10^{-3}$ [S2]).
- $lr_{final}$: Target final learning rate ($1 \times 10^{-4}$ [S1] or $2 \times 10^{-5}$ [S2]).
- $T_{warmup}$: Number of warm-up/delay steps (512 steps [S2] or 5000 delay steps [S1]).
- $T_{total}$: Total number of training steps (Not given in the sources).
- $t$: Current training step ($0 \le t < T_{total}$).
- Output: $lr_t$, the learning rate for step $t$.

**Data Structures:**
No persistent data structures are required; the schedule is stateless with respect to the optimizer's internal state (e.g., Adam's momentum buffers), relying only on the global step counter $t$ [G].

**Parameters and Typical Values:**
- $lr_{initial}$: $1 \times 10^{-3}$ [S1] or $2 \times 10^{-3}$ [S2].
- $lr_{final}$: $1 \times 10^{-4}$ [S1] or $2 \times 10^{-5}$ [S2].
- $T_{warmup}$: 512 steps [S2] or 5000 delay steps [S1].
- $T_{total}$: Not given in the sources.
- Gradient Clipping: Values clipped at 0.1 and normalized to 0.1 [S2].

**Formulas:**
1. **Warm-up Phase** ($t < T_{warmup}$):
   $$ lr_t = lr_{initial} \times \alpha_{warmup} $$
   Where $\alpha_{warmup}$ is a small multiplier ($0.01$ [S2] or $10^{-3}$ [S1]).
2. **Decay Phase** ($t \ge T_{warmup}$):
   The decay factor $\gamma$ is derived from the initial and final rates over the decay interval:
   $$ \gamma = \left( \frac{lr_{final}}{lr_{initial}} \right)^{\frac{1}{T_{decay}}} $$
   Where $T_{decay} = T_{total} - T_{warmup}$.
   The learning rate is then:
   $$ lr_t = lr_{initial} \times \gamma^{(t - T_{warmup})} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_exponential_decay_lr_with_warmup(lr_initial: float, lr_final: float, T_warmup: int, T_total: int, t: int, warmup_multiplier: float = 0.01) -> float:
    """Compute the learning rate at step t using warm-up followed by exponential decay."""
    if t < T_warmup:
        return lr_initial * warmup_multiplier
    T_decay = T_total - T_warmup
    if T_decay <= 0:
        return lr_final
    if lr_initial == 0:
        return 0.0
    gamma = (lr_final / lr_initial) ** (1.0 / T_decay)
    steps_in_decay = t - T_warmup
    return lr_initial * (gamma ** steps_in_decay)
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** If $lr_{initial}$ is 0, the schedule returns 0 to prevent NaN propagation [G].
- **Degenerate Intervals:** If $T_{decay} \le 0$, the decay phase is skipped and the final rate is returned [G].
- **Precision:** For large $T_{decay}$, $\gamma$ approaches 1.0; standard floating-point arithmetic handles this without underflow [G].

## Subtopics

### [Training Loop with Adaptive Regularization & LR Decay](2408-training-loop-with-adaptive-regularization-lr-decay.md)
Combines LR scheduling with adaptive regularization terms. It sets apart by dynamically adjusting regularization strength alongside the LR. Choose it when scene geometry requires joint optimization with exposure parameters.

### [Exponential Decay Learning Rate Schedule](9145-exponential-decay-learning-rate-schedule.md)
Standard exponential decay without warm-up. It sets apart by applying decay immediately from step 0. Choose it when early training stability is not a concern.

### [Linear Learning Rate Schedule](11850-linear-learning-rate-schedule.md)
Linear interpolation between initial and final rates. It sets apart by providing a constant rate of change rather than exponential falloff. Choose it for fine-tuning phases requiring steady convergence.

### [Cosine Decay Learning Rate Schedule](14118-cosine-decay-learning-rate-schedule.md)
Cosine annealing schedule. It sets apart by providing a smooth, symmetric decay curve. Choose it when training requires gradual cooling to avoid local minima.

## Operating characteristics
- **Time Complexity:** $O(1)$ per step for computing the learning rate [G].
- **Memory Complexity:** $O(1)$, requiring only the step counter and scalar parameters [G].
- **Measured Performance:** Stabilizes convergence in sparse-view vehicular captures and DTU dataset training (44k iterations, batch size 4096) [S1, S2].
- **Scaling:** Performance degrades if $T_{warmup}$ is too short for the dataset complexity, causing early exposure optimization to destabilize the model [S1].
- **Strengths:** Prevents early training instability; allows fine-tuning of the decay curve via $lr_{final}$ [S1, S2].
- **Limitations:** Requires explicit tuning of $T_{warmup}$ and $T_{total}$; less smooth than cosine decay [G].
- **When to Use:** Sparse-view radiance field training where per-camera exposure optimization is performed [S1, S2].
- **When Not to Use:** Not given in the sources.

## Background
This schedule was applied to optimize per-camera exposures in hierarchical 3D Gaussian representations for large-scale vehicular captures [S1]. It is also used in sparse geometric consistency guidance frameworks following FreeNeRF training settings [S2].

## Sources
[S1] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://www.youtube.com/watch?v=p-mb2TzVJZk, fetched 2026-10-31
[S2] SGCNeRF: Few-Shot Neural Rendering via Sparse Geometric Consistency Guidance, https://doi.org/10.1109/tcsvt.2025.3610950, fetched 2026-10-30
