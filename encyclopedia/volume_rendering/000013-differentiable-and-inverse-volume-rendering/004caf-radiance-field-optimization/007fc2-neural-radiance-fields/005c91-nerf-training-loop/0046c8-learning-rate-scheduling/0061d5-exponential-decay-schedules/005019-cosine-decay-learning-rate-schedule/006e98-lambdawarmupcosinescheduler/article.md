# LambdaWarmUpCosineScheduler

Also called: LambdaWarmUpCosine

## Overview
LambdaWarmUpCosineScheduler is a learning rate schedule that linearly warms up from `lr_start` to `lr_max` over `warm_up_steps`, then decays via a cosine curve from `lr_max` to `lr_min` over `max_decay_steps` [S1, unofficial]. It extends the Cosine Decay Learning Rate Schedule by adding a linear warm-up phase [G].

## How it works
**Inputs and Outputs**
- Input: Current training step $n$ (integer, $\ge 0$) [G].
- Parameters: `lr_start` (float), `lr_max` (float), `lr_min` (float), `warm_up_steps` (int), `max_decay_steps` (int), `base_lr` (float) [S1, unofficial].
- Output: Learning rate $lr$ (float) [G].

**Data Structures**
The schedule is stateless and computes the learning rate directly from the step index and parameters [G].

**Steps**
1. If $n < \text{warm\_up\_steps}$, compute the linear warm-up phase [S1, unofficial].
2. If $n \ge \text{warm\_up\_steps}$, compute the cosine decay phase [S1, unofficial].

**Formulas**
- Warm-up phase ($n < \text{warm\_up\_steps}$):
  $$lr = \frac{lr_{max} - lr_{start}}{\text{warm\_up\_steps}} \cdot n + lr_{start} \quad [S1, \text{unofficial}, unofficial]$$
- Cosine decay phase ($n \ge \text{warm\_up\_steps}$):
  Let $t = \min\left(\frac{n - \text{warm\_up\_steps}}{\text{max\_decay\_steps} - \text{warm\_up\_steps}}, 1.0\right)$ [S1, unofficial].
  Then:
  $$lr = lr_{min} + 0.5 \cdot (lr_{max} - lr_{min}) \cdot (1 + \cos(t \cdot \pi)) \quad [S1, \text{unofficial}, unofficial]$$

**Parameters**
- `lr_start`: Starting learning rate at step 0. Typical value: Not given in the sources. [S1, unofficial]
- `lr_max`: Maximum learning rate reached after warm-up. Typical value: Not given in the sources. [S1, unofficial]
- `lr_min`: Minimum learning rate reached at the end of the cosine decay. Typical value: Not given in the sources. [S1, unofficial]
- `warm_up_steps`: Number of steps for the linear warm-up phase. Typical value: Not given in the sources. [S1, unofficial]
- `max_decay_steps`: Total number of steps for the entire schedule (warm-up + decay). Typical value: Not given in the sources. [S1, unofficial]
- `base_lr`: Must be used with a base_lr of 1.0 [S1, unofficial].

**Edge Cases and Pitfalls**
- If $n \ge \text{max\_decay\_steps}$, $t$ is clamped to 1.0, resulting in $lr = lr_{min}$ [S1, unofficial].
- If $\text{max\_decay\_steps} \le \text{warm\_up\_steps}$, the denominator in the cosine phase calculation becomes zero or negative [S1, unofficial]. Implementers should ensure $\text{max\_decay\_steps} > \text{warm\_up\_steps}$ [G].
- Precision issues may arise if $lr_{max} \approx lr_{min}$, resulting in a flat cosine curve [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def lambda_warm_up_cosine_scheduler(n, lr_start, lr_max, lr_min, warm_up_steps, max_decay_steps):
    """
    Compute the learning rate for step n using LambdaWarmUpCosineScheduler.
    
    Args:
        n (int): Current training step.
        lr_start (float): Starting learning rate.
        lr_max (float): Maximum learning rate (peak after warmup).
        lr_min (float): Minimum learning rate (end of decay).
        warm_up_steps (int): Number of steps for linear warm-up.
        max_decay_steps (int): Total steps for the entire schedule.
        
    Returns:
        float: The computed learning rate.
    """
    if max_decay_steps <= warm_up_steps:
        return lr_min  # Guard against division by zero [G]
        
    if n < warm_up_steps:
        # Linear warm-up phase
        lr = (lr_max - lr_start) / warm_up_steps * n + lr_start
    else:
        # Cosine decay phase
        t = min((n - warm_up_steps) / (max_decay_steps - warm_up_steps), 1.0)
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(t * math.pi))
        
    return lr
```

## Subtopics

### [Adam with Warmup and Cosine Decay](25703-adam-with-warmup-and-cosine-decay.md)
This method configures the Adam optimizer for NeRF training by wrapping it with a learning rate schedule that linearly warms up from an initial rate to a maximum rate, then decays via a cosine curve to a final rate. It distinguishes itself from standard Adam by explicitly managing the transition from exploration (warmup) to convergence (cosine decay), addressing the instability of large initial learning rates in high-dimensional radiance field optimization.

## Operating characteristics
- Time complexity: $O(1)$ per step, as it involves basic arithmetic and a cosine evaluation [G].
- Memory complexity: $O(1)$, as no state is stored between steps [G].
- Strengths: Not given in the sources.
- Limitations: Not given in the sources.
- When to use: Not given in the sources.
- When not to use: Not given in the sources.

## Background
- Origin: Not given in the sources.
- History: Not given in the sources.
- Usage: Not given in the sources.

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
