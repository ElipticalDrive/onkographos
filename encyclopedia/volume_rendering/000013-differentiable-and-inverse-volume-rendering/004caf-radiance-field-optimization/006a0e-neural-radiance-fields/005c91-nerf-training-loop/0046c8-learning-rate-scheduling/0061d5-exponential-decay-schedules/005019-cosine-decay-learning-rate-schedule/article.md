# Cosine Decay Learning Rate Schedule

Also called: Cosine Annealing, Cosine Decay, Eikonal loss weighting, Training schedule and loss weighting

## Overview
The Cosine Decay Learning Rate Schedule reduces the learning rate over training steps following a cosine curve from a peak value to a minimum value [S1, S2]. It stabilizes convergence in radiance-field optimization by gradually reducing step sizes as training progresses [G]. It differs from the [Exponential Decay Learning Rate Schedule](9145-exponential-decay-schedules.md) by using a trigonometric decay profile instead of a geometric progression [G].

## How it works
The method computes the learning rate $lr_t$ at training step $t$. It typically involves a warm-up phase followed by the cosine decay phase.

**Inputs:**
- $lr_{start}$: The initial learning rate at step 0.
- $lr_{max}$: The peak learning rate reached after warm-up.
- $lr_{min}$: The minimum learning rate at the end of training.
- $warm\_up\_steps$: The number of steps for the linear warm-up phase.
- $max\_decay\_steps$: The total number of steps for the entire schedule (warm-up + decay).
- $t$: The current training step (integer $\ge 0$).

**Outputs:**
- $lr_t$: The computed learning rate for step $t$.

**Data Structures:**
No complex data structures are required; the schedule is stateless with respect to the optimizer's internal state (e.g., Adam's momentum buffers), relying only on the global step counter $t$ [G].

**Steps:**
1. If $t < warm\_up\_steps$, compute the linear warm-up learning rate.
2. If $t \ge warm\_up\_steps$, compute the cosine decay learning rate.

**Formulas:**
For the warm-up phase ($t < warm\_up\_steps$) [S3, unofficial]:
$$ lr_t = \frac{lr_{max} - lr_{start}}{warm\_up\_steps} \cdot t + lr_{start} $$

For the cosine decay phase ($t \ge warm\_up\_steps$) [S3, unofficial]:
Let $t_{decay}$ be the normalized progress through the decay phase:
$$ t_{decay} = \min\left(\frac{t - warm\_up\_steps}{max\_decay\_steps - warm\_up\_steps}, 1.0\right) $$
Then:
$$ lr_t = lr_{min} + 0.5 \cdot (lr_{max} - lr_{min}) \cdot (1 + \cos(t_{decay} \cdot \pi)) $$

**Parameters and Typical Values:**
- In [S2] (ShadowNeuS), the learning rate is warmed up linearly from 0 to $10^{-3}$ over the first 5,000 iterations, then cosine decayed to a minimum of $5 \times 10^{-5}$ [S2]. The optimizer used is Adam [S2].
- In [S1] (DepthSplat), a cosine learning rate schedule is used with AdamW [S1]. The non-backbone layers use a learning rate of $2 \times 10^{-4}$, while the pre-trained Depth Anything V2 backbone uses $2 \times 10^{-6}$ [S1].
- In [S3, unofficial], the scheduler requires a `base_lr` of 1.0 [S3, unofficial].

**Edge Cases and Pitfalls:**
- If $max\_decay\_steps \le warm\_up\_steps$, the denominator in the decay phase calculation becomes zero or negative [G]. The implementation should clamp $t_{decay}$ to 1.0 or handle this as an error condition [G].
- Precision issues may arise if $t$ is very large and floating-point precision limits the accuracy of the cosine argument [G].
- The schedule assumes $t$ starts at 0. If training resumes from a checkpoint, $t$ must be reset or adjusted to reflect the global step count correctly [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_cosine_decay_lr(lr_start, lr_max, lr_min, warm_up_steps, max_decay_steps, t):
    if t < warm_up_steps:
        if warm_up_steps == 0:
            return lr_max
        return lr_start + (lr_max - lr_start) * (t / warm_up_steps)
    else:
        if max_decay_steps <= warm_up_steps:
            return lr_min
        decay_progress = (t - warm_up_steps) / (max_decay_steps - warm_up_steps)
        decay_progress = min(decay_progress, 1.0)
        lr_t = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(decay_progress * math.pi))
        return lr_t
```

## Subtopics

### LambdaWarmUpCosineScheduler
A learning rate scheduler that linearly warms up from `lr_start` to `lr_max` over `warm_up_steps`, then decays using a cosine schedule from `lr_max` to `lr_min` over `max_decay_steps` [S3, unofficial]. It requires a `base_lr` of 1.0 [S3, unofficial].

### LambdaWarmUpCosineScheduler2
A learning rate scheduler that supports repeated iterations/cycles of warm-up and cosine decay, configurable via lists of parameters [G]. It extends the base schedule by allowing multiple cycles with distinct start, max, min, and warm-up step configurations [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per step, as it involves basic arithmetic and a cosine function evaluation [G].
- **Memory Complexity:** $O(1)$, as it is stateless with respect to the optimizer's internal state [G].
- **Performance:** In [S2], this schedule was used to optimize an 8-layer geometry MLP and a 4-layer material MLP, achieving stable convergence for neural SDF reconstruction [S2]. In [S1], it was used with a ViT backbone, contributing to training times of 1 day for small models and 2 days for large models over 150K iterations on 4× GH200 GPUs at 256×256 resolution [S1].
- **Strengths:** Provides a smooth transition from exploration (high LR) to exploitation (low LR), which is beneficial for refining fine details in radiance fields [G].
- **Limitations:** Requires careful tuning of warm-up and decay steps. May not be optimal for all architectures or datasets [G].
- **When to use:** When training neural radiance fields or similar implicit representations where stable convergence is critical [G].
- **When not to use:** When rapid convergence is prioritized over final quality, or when the training duration is very short [G].

## Background
The Cosine Decay Learning Rate Schedule is widely used in deep learning, including in the context of neural rendering [G]. It was employed in ShadowNeuS [S2] for optimizing neural SDFs with shadow ray supervision [S2]. It was also used in DepthSplat [S1] for depth regression and view synthesis with a ViT backbone [S1]. The specific implementation with warm-up is documented in the Stable Dreamfusion repository [S3, unofficial].

## Sources
[S1] DepthSplat: Connecting Gaussian Splatting and Depth, https://doi.org/10.1109/cvpr52734.2025.01534, fetched 2026-10-26
[S2] ShadowNeuS: Neural SDF Reconstruction by Shadow Ray Supervision, https://doi.org/10.1109/cvpr52729.2023.00025, fetched 2026-10-26
[S3] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
