# Exponential Decay Learning Rate Schedule with Warm-up

Also called: Adam Optimization with Exponential LR Decay and Warm-up, Exponential Decay with Warm-up, Exponential LR Decay with Warm-up, Exposure Optimization, Warm-up and Exponential Decay LR Schedule

## Overview
This method schedules the learning rate for optimizing radiance field parameters, such as per-camera exposures or network weights, by combining an initial warm-up phase with subsequent exponential decay [S1, S2]. It addresses the instability of starting optimization with high learning rates and the need for fine-grained convergence in later stages [G]. It differs from standard exponential decay by explicitly preventing early divergence through a scaled warm-up period, and from step decay by providing a smooth, continuous reduction in learning rate without discrete jumps [G].

## How it works
The method computes the learning rate $lr_t$ at training step $t$ using a piecewise function that transitions from a warm-up phase to an exponential decay phase [G].

**Inputs and Outputs:**
- $t$: Current training step (integer, $t \ge 0$).
- $lr_{init}$: Initial learning rate (float).
- $lr_{final}$: Target final learning rate (float).
- $T_{warmup}$: Number of warm-up steps (integer).
- $T_{total}$: Total number of training steps (integer).
- $\alpha$: Warm-up multiplier (float, $0 < \alpha < 1$).
- $lr_t$: Computed learning rate at step $t$ (float).

**Data Structures:**
The schedule requires only scalar parameters [G].

**Parameters and Typical Values:**
- $lr_{init}$: $1 \times 10^{-3}$ [S1] or $2 \times 10^{-3}$ [S2].
- $lr_{final}$: $1 \times 10^{-4}$ [S1] or $2 \times 10^{-5}$ [S2].
- $T_{warmup}$: 512 steps [S2] or 5000 steps [S1] (referred to as delay steps).
- $\alpha$: $0.01$ [S2] or $1 \times 10^{-3}$ [S1] (referred to as delay multiplier).
- $T_{total}$: Determined by the dataset size and epoch count (e.g., 44,000 iterations on DTU [S2]).

**Formulas:**
The learning rate schedule is defined as:

$$
lr_t = \begin{cases} 
\alpha \cdot lr_{init} & \text{if } t < T_{warmup} \\
lr_{init} \cdot \left( \frac{lr_{final}}{lr_{init}} \right)^{\frac{t - T_{warmup}}{T_{total} - T_{warmup}}} & \text{if } t \ge T_{warmup}
\end{cases}
$$

Where:
- $\frac{lr_{final}}{lr_{init}}$ is the total decay factor over the decay phase [G].
- The exponent $\frac{t - T_{warmup}}{T_{total} - T_{warmup}}$ normalizes the progress through the decay phase to $[0, 1]$ [G].

**Numbered Steps:**
1. Initialize the optimizer (e.g., Adam) with base learning rate $lr_{init}$ [G].
2. Determine $T_{warmup}$, $T_{total}$, $\alpha$, $lr_{init}$, and $lr_{final}$ based on the specific implementation variant [S1, S2].
3. For each training step $t$:
   a. If $t < T_{warmup}$, set $lr_t = \alpha \cdot lr_{init}$ [S1, S2].
   b. If $t \ge T_{warmup}$, calculate the decay factor $D = \frac{lr_{final}}{lr_{init}}$ [G].
   c. Calculate the normalized progress $p = \frac{t - T_{warmup}}{T_{total} - T_{warmup}}$ [G].
   d. Set $lr_t = lr_{init} \cdot D^p$ [G].
4. Apply gradient clipping (value clip at 0.1 and normalization to 0.1) to ensure stability [S2].
5. Update model parameters using the optimizer with $lr_t$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_learning_rate(t, lr_init, lr_final, t_warmup, t_total, alpha):
    if t < t_warmup:
        return alpha * lr_init
    else:
        decay_factor = lr_final / lr_init
        if t_total == t_warmup:
            progress = 1.0
        else:
            progress = (t - t_warmup) / (t_total - t_warmup)
        progress = max(0.0, min(1.0, progress))
        return lr_init * (decay_factor ** progress)

def apply_gradient_clipping(grad, clip_value=0.1):
    clipped = [max(-clip_value, min(clip_value, g)) for g in grad]
    norm = math.sqrt(sum(g * g for g in clipped))
    if norm > 0:
        clipped = [g * (clip_value / norm) for g in clipped]
    return clipped
```

**Edge Cases and Pitfalls:**
- If $T_{total} = T_{warmup}$, the decay phase is skipped; the schedule remains at $\alpha \cdot lr_{init}$ for all $t \ge T_{warmup}$ [G].
- Precision issues may arise if $lr_{final}$ is extremely small relative to $lr_{init}$, causing underflow in the base of the exponent [G].
- The "delay multiplier" $\alpha$ in [S1] is applied to the initial LR during the warm-up, whereas [S2] uses a fixed multiplier of 0.01; implementers must verify which variant is intended [S1, S2].

## Subtopics

### [Training Loop with Adaptive Regularization & LR Decay](2408-training-loop-with-adaptive-regularization-lr-decay.md)
Combines LR scheduling with adaptive regularization terms. Choose when geometric consistency constraints are critical.

### [Exponential Decay Learning Rate Schedule](9145-exponential-decay-learning-rate-schedule.md)
Standard exponential decay without warm-up. Choose when early training stability is less of a concern.

### [Linear Learning Rate Schedule](11850-linear-learning-rate-schedule.md)
Linearly decreases LR. Choose for simpler, more predictable decay profiles.

### [Cosine Decay Learning Rate Schedule](14118-cosine-decay-learning-rate-schedule.md)
Uses a cosine curve for decay. Choose for smoother transitions in later stages.

## Operating characteristics
- **Time Complexity:** $O(1)$ per step for computing the learning rate [G].
- **Memory Complexity:** $O(1)$ for storing schedule parameters [G].
- **Measured Performance:** Used in FreeNeRF [S2] and hierarchical 3D Gaussian representations [S1]. In [S2], it was applied over 44,000 iterations on the DTU dataset with a batch size of 4096.
- **Strengths:** Prevents early divergence via warm-up; smooth convergence via exponential decay; simple to implement [G].
- **Limitations:** Requires careful tuning of $T_{warmup}$ and $\alpha$; exponential decay may converge too slowly for some tasks compared to cosine decay [G].
- **When to Use:** When optimizing sensitive parameters like per-camera exposures or in sparse-view scenarios where early instability is a risk [S1, S2].
- **When Not to Use:** When a more aggressive decay is needed, or when the warm-up phase is not beneficial for the specific dataset [G].

## Background
This method is derived from optimization practices in neural radiance field (NeRF) training, particularly for handling sparse consumer-level captures and per-camera exposure optimization [S1, S2]. The approach builds on the general principle of exponential decay schedules [Exponential Decay Schedules](18486-exponential-decay-schedules.md) by adding a warm-up phase to mitigate early training instability [G].

## Sources
[S1] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://www.youtube.com/watch?v=p-mb2TzVJZk, fetched 2026-10-31
[S2] SGCNeRF: Few-Shot Neural Rendering via Sparse Geometric Consistency Guidance, https://doi.org/10.1109/tcsvt.2025.3610950, fetched 2026-10-30
