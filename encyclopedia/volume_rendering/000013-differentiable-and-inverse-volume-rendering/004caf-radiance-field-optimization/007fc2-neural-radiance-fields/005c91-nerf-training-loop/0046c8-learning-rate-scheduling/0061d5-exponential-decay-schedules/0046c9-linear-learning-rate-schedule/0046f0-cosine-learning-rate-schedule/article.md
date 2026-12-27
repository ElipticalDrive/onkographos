# Cosine Learning Rate Schedule
Also called: CosineEasingSchedule
## Overview
A learning rate schedule that eases slowly using a cosine function to transition between initial and final values [S1, unofficial].
## How it works
**Inputs and Outputs:**
- `step`: Current training step (integer) [S1, unofficial].
- `num_steps`: Total number of training steps (integer) [S1, unofficial].
- `initial_value`: Starting value (float) [S1, unofficial].
- `final_value`: Target value at `num_steps` (float) [S1, unofficial].
- Output: Computed value for the current step (float) [S1, unofficial].

**Data Structures:**
The computation is stateless and requires no persistent data structures beyond the input parameters [G].

**Steps:**
1. Compute the normalized progress `alpha` as the ratio of the current step to the total steps, clamped to a maximum of 1.0:
   $$ \alpha = \min\left(\frac{\text{step}}{\text{num\_steps}}, 1.0\right) $$
2. Calculate the total scale of the transition:
   $$ \text{scale} = \text{final\_value} - \text{initial\_value} $$
3. Clamp `alpha` to the range $[0.0, 1.0]$ to handle out-of-bounds steps:
   $$ x = \min(\max(\alpha, 0.0), 1.0) $$
4. Compute the cosine factor. The term $\cos(\pi x + \pi)$ ensures that at $x=0$, the factor is $-1$ (yielding `initial_value`), and at $x=1$, the factor is $1$ (yielding `final_value`):
   $$ \text{factor} = 0.5 \cdot (1 + \cos(\pi x + \pi)) $$
5. Return the interpolated value:
   $$ \text{lr} = \text{initial\_value} + \text{scale} \cdot \text{factor} $$
All steps follow the implementation in the source code [S1, unofficial].

**Formula:**
$$ v = v_{init} + (v_{final} - v_{init}) \cdot 0.5 \cdot (1 + \cos(\pi x + \pi)) $$
where $x = \min(\max(\text{step}/\text{num\_steps}, 0), 1)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cosine_learning_rate(step, num_steps, initial_value, final_value):
    alpha = min(step / num_steps, 1.0)
    scale = final_value - initial_value
    x = min(max(alpha, 0.0), 1.0)
    return initial_value + scale * 0.5 * (1 + math.cos(math.pi * x + math.pi))
```

**Parameters:**
Typical values for `initial_value`, `final_value`, and `num_steps` are not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- If `num_steps` is 0, division by zero occurs; implementations should guard against it [G].
- The clamping in step 3 handles negative or excessively large `step` values by bounding `x` to $[0.0, 1.0]$ [S1, unofficial].
- Standard IEEE 754 floating-point arithmetic is sufficient for the trigonometric evaluation [G].

## Subtopics

### [Delayed Cosine Schedule](11854-delayed-cosine-schedule.md)
A schedule wrapper that delays the start of a base learning rate schedule using a sinusoidal rate multiplier. It multiplies the output of a base schedule by a delay rate that transitions from a minimum value to 1.0 over a specified number of steps.

## Operating characteristics
Not given in the sources [S1, unofficial].

## Background
The schedule is implemented in the Nerfies project, a research codebase for neural radiance fields [S1, unofficial]. It resides in the `schedules` module of the repository [S1, unofficial].

## Sources
[S1] google/nerfies, https://github.com/google/nerfies, fetched 2026-10-26 (unofficial)
