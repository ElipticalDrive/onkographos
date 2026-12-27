# Linear Learning Rate Schedule

Also called: Linear Interpolation Schedule, LinearSchedule

## Overview
A learning rate schedule that transitions linearly from an initial value to a final value over a specified number of steps [S1, unofficial].

## How it works
**Inputs and outputs:**
- `initial_value` (or `lr_init`): The starting learning rate [S1, unofficial][S2, unofficial].
- `final_value` (or `lr_final`): The target learning rate at completion [S1, unofficial][S2, unofficial].
- `num_steps` (or `max_steps`): The total number of steps for the transition [S1, unofficial][S2, unofficial].
- `step`: The current optimization step index [S1, unofficial][S2, unofficial].
- Output: The computed learning rate $lr_t$ for step $t$ [S1, unofficial].

**Data structures:**
No specific data structures are required; the schedule is stateless with respect to the optimizer's internal state, relying only on the global step counter $t$ [G].

**Steps:**
1. Compute the interpolation coefficient $\alpha$ by dividing the current step by the total steps, clamped to $1.0$ [S1, unofficial].
2. Compute the learning rate by linearly interpolating between the initial and final values using $\alpha$ [S1, unofficial].

**Formulas:**
$$ \alpha = \min\left(\frac{step}{num\_steps}, 1.0\right) $$
$$ lr_t = (1.0 - \alpha) \times initial\_value + \alpha \times final\_value $$
Where:
- $\alpha$: Interpolation coefficient in $[0, 1]$ [S1, unofficial].
- $step$: Current optimization step index [S1, unofficial].
- $num\_steps$: Total number of steps for the transition [S1, unofficial].
- $initial\_value$: Starting learning rate [S1, unofficial].
- $final\_value$: Target learning rate at completion [S1, unofficial].
- $lr_t$: Learning rate at step $t$ [S1, unofficial].

**Parameters:**
Typical values: Not given in the sources [G].

**Edge cases and pitfalls:**
- If `num_steps` is 0, the schedule is undefined; typically, `num_steps` should be positive [G].
- At `step=0`, the learning rate equals `initial_value` [S2, unofficial].
- At `step=num_steps`, the learning rate equals `final_value` [S2, unofficial].
- Precision issues may arise if `num_steps` is very large and `step` is small, causing $\alpha$ to be very close to 0; standard floating-point arithmetic is used [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_linear_lr_schedule(initial_value, final_value, num_steps, step):
    # Clamp interpolation coefficient to [0, 1]
    alpha = min(step / num_steps, 1.0)
    # Linear interpolation between initial and final values
    return (1.0 - alpha) * initial_value + alpha * final_value
```

## Subtopics

### [Cosine Learning Rate Schedule](11851-cosine-learning-rate-schedule.md)
A learning rate schedule that eases slowly using a cosine function to transition between initial and final values. It is chosen when a smoother, non-linear decay is preferred over linear interpolation.

### Linear Stage Transition
A linear interpolation method to avoid abrupt transitions between training stages by blending the previous coarser representation with the current less-merged one [S3]. The transition coefficient $\lambda \in [0, 1]$ interpolates the decoded quantity $z$:
$$ z^{(s)} = (1-\lambda) z^{(s-1)} + \lambda \bar{z}^{(s)} $$
where $z^{(s-1)}$ is the previous stage's representation and $\bar{z}^{(s)}$ is the current stage's representation [S3]. Transitions are smoothed over a fixed number of iterations (e.g., 2k iterations) [S3].

## Operating characteristics
Not given in the sources [G].

## Background
Not given in the sources [G].

## Sources
[S1] google/nerfies, https://github.com/google/nerfies, fetched 2026-10-26 (unofficial)
[S2] AlexSheldrick/density_bounded_ray_weights, https://github.com/AlexSheldrick/density_bounded_ray_weights, fetched 2026-10-27 (unofficial)
[S3] GlobalSplat: Efficient Feed-Forward 3D Gaussian Splatting via Global Scene Tokens, https://doi.org/10.1007/978-3-032-37595-7_10, fetched 2026-10-29
