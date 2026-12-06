# Exponential Decay Schedules

Also called: Geometric LR decay, Multiplicative LR decay

## Overview
Exponential Decay Schedules reduce the learning rate continuously over training steps using a multiplicative geometric progression [G]. This family solves the problem of stabilizing convergence in radiance-field optimization by gradually reducing step sizes as the model approaches a local minimum, preventing oscillation in high-frequency details [G]. It differs from [Linear Learning Rate Schedule](11850-linear-learning-rate-schedule.md) by using a geometric rather than arithmetic progression, and from [Cosine Decay Learning Rate Schedule](14118-cosine-decay-learning-rate-schedule.md) by avoiding a sinusoidal transition shape [G].

## Shared principles
All schedules in this family compute the learning rate $lr_t$ at step $t$ based on an initial value $lr_{initial}$ and a decay factor $\gamma$ ($0 < \gamma < 1$) [G]. The core mechanism is the application of a power law to the step index, normalized by a total step count or interval $T$ [G].

The fundamental update rule is:
$$ lr_t = lr_{initial} \times \gamma^{\frac{t}{T}} $$

Where:
- $lr_t$: The learning rate at step $t$ [G].
- $lr_{initial}$: The starting learning rate for the parameter group [G].
- $\gamma$: The decay factor per normalized step [G].
- $T$: The normalization constant, representing the total number of steps or the interval over which the decay occurs [G].
- $t$: The current global training step index [G].

The schedule is stateless with respect to the optimizer's internal state (e.g., Adam's momentum buffers), relying only on the global step counter $t$ [G]. In practice, this formula is applied to specific parameter groups within a NeRF model, such as positions, features, and MLP weights, which may have different initial learning rates [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_exponential_decay_lr(lr_initial: float, gamma: float, T: float, t: int) -> float:
    """Compute the learning rate at step t using exponential decay."""
    if T <= 0:
        return lr_initial
    return lr_initial * (gamma ** (t / T))
```

## Subtopics

### [Training Loop with Adaptive Regularization & LR Decay](2408-training-loop-with-adaptive-regularization-lr-decay.md)
Defines a complete training protocol for NeRFs combining Adam, exponential LR decay, and adaptive regularization (orthogonality, L1 density, Total Variation) [2408-training-loop-with-adaptive-regularization-lr-decay.md]. It differs from other schedules by integrating structured loss weighting and decay for regularization terms, not just the learning rate [2408-training-loop-with-adaptive-regularization-lr-decay.md]. Choose this for sparse-input NeRFs to prevent overfitting to noise and floaters [2408-training-loop-with-adaptive-regularization-lr-decay.md].

### [Exponential Decay Learning Rate Schedule](9145-exponential-decay-learning-rate-schedule.md)
The base implementation reducing LR via $lr_{initial} \times \gamma^{t/T}$ [9145-exponential-decay-learning-rate-schedule.md]. It differs from linear schedules by geometric progression and from cosine schedules by avoiding sinusoidal transitions [9145-exponential-decay-learning-rate-schedule.md]. Choose this for standard NeRF training where a smooth, monotonic decrease is desired [9145-exponential-decay-learning-rate-schedule.md].

### [Linear Learning Rate Schedule](11850-linear-learning-rate-schedule.md)
Transitions LR linearly from an initial to a final value [11850-linear-learning-rate-schedule.md]. It differs from exponential decay by using linear interpolation rather than exponential decay [11850-linear-learning-rate-schedule.md]. Choose this when a constant rate of change is preferred over multiplicative decay [11850-linear-learning-rate-schedule.md].

### [Cosine Decay Learning Rate Schedule](14118-cosine-decay-learning-rate-schedule.md)
Reduces LR following a cosine curve from a peak to a minimum [14118-cosine-decay-learning-rate-schedule.md]. It differs from exponential decay by using a trigonometric profile [14118-cosine-decay-learning-rate-schedule.md]. Choose this for stabilizing convergence with a gradual "cool-down" phase [14118-cosine-decay-learning-rate-schedule.md].

### [Exponential Decay Learning Rate Schedule with Warm-up](14980-exponential-decay-learning-rate-schedule-with-warm-up.md)
Applies a constant scaled LR for an initial delay, then exponential decay [14980-exponential-decay-learning-rate-schedule-with-warm-up.md]. It differs from standard exponential decay by decoupling the initial phase using a fixed multiplier [14980-exponential-decay-learning-rate-schedule-with-warm-up.md]. Choose this for sparse-view radiance field training to stabilize per-camera exposure optimization [14980-exponential-decay-learning-rate-schedule-with-warm-up.md].

## Background
The use of exponential decay for learning rate scheduling in neural network optimization is a well-established technique in deep learning, originally proposed for general gradient descent methods [G]. In the context of Neural Radiance Fields (NeRF), this approach was adopted to handle the complex, multi-scale nature of radiance field optimization, where high-frequency details require smaller step sizes in later training stages [G]. Specific implementations in NeRF literature often pair this schedule with Adam optimizers and distinct parameter groups for geometry and appearance [G].

## Sources
[S1]
[S2]
[S3]
[S4]
