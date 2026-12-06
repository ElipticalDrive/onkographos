# LambdaWarmUpCosineScheduler2


## Overview
A learning rate scheduler that supports repeated iterations/cycles of warm-up and cosine decay, configurable via lists of parameters [S1, unofficial]. It extends the Cosine Decay Learning Rate Schedule by allowing multiple cycles with distinct start, max, min, and warm-up step configurations [S1, unofficial].

## How it works
**Inputs and outputs:**
- Input: Current global step index $n$ (integer, 0-indexed).
- Input: Lists of cycle parameters: `warm_up_steps`, `f_min`, `f_max`, `f_start`, `cycle_lengths`. All lists must have the same length $C$ (number of cycles) [S1, unofficial].
- Output: Learning rate multiplier $f$ (float).

**Data structures:**
- `cum_cycles`: A list of cumulative cycle lengths. `cum_cycles[i] = sum(cycle_lengths[0]...cycle_lengths[i])`. Length $C$ [S1, unofficial].

**Steps:**
1. Determine the current cycle index `cycle` by finding the smallest index `cl` in `cum_cycles` such that $n \le \text{cum\_cycles}[\text{cl}]$ [S1, unofficial].
2. Normalize step $n$ within the current cycle: $n_{\text{in\_cycle}} = n - \text{cum\_cycles}[\text{cycle}-1]$ if $\text{cycle} > 0$ else $n$ [S1, unofficial].
3. Retrieve parameters for the current cycle: $w = \text{warm\_up\_steps}[\text{cycle}]$, $f_{\min} = \text{f\_min}[\text{cycle}]$, $f_{\max} = \text{f\_max}[\text{cycle}]$, $f_{\text{start}} = \text{f\_start}[\text{cycle}]$, $L = \text{cycle\_lengths}[\text{cycle}]$ [S1, unofficial].
4. Calculate $f$ based on whether $n_{\text{in\_cycle}}$ is within the warm-up phase or the decay phase:
   - If $n_{\text{in\_cycle}} \le w$:
     $$f = \frac{f_{\max} - f_{\text{start}}}{w} \cdot n_{\text{in\_cycle}} + f_{\text{start}}$$ [S1, unofficial].
   - Else:
     Let $t = \min\left(\frac{n_{\text{in\_cycle}} - w}{L - w}, 1.0\right)$ [S1, unofficial].
     $$f = f_{\min} + 0.5 \cdot (f_{\max} - f_{\min}) \cdot (1 + \cos(t \cdot \pi))$$ [S1, unofficial].

**Parameters:**
- `warm_up_steps`: List of warm-up steps for each cycle [S1, unofficial].
- `f_min`: List of minimum values for each cycle [S1, unofficial].
- `f_max`: List of maximum values for each cycle [S1, unofficial].
- `f_start`: List of starting values for each cycle [S1, unofficial].
- `cycle_lengths`: List of total lengths for each cycle [S1, unofficial].

**Edge cases and pitfalls:**
- If $n$ exceeds the total length of all cycles, the behavior is undefined in the sources [S1, unofficial].
- Division by zero occurs if $w=0$ in the warm-up formula or if $L=w$ in the cosine decay formula; the sources do not specify handling for these cases [G].
- Assume $w > 0$ for the warm-up phase to be active [G].
- Assume $L > w$ for the cosine decay phase to be active [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def lambda_warm_up_cosine_scheduler_2(n, cum_cycles, warm_up_steps, f_min, f_max, f_start, cycle_lengths):
    # 1. Determine current cycle
    cycle = 0
    for i, cum_len in enumerate(cum_cycles):
        if n <= cum_len:
            cycle = i
            break
    else:
        # n exceeds all cycles, use last cycle parameters
        cycle = len(cum_cycles) - 1
    
    # 2. Normalize n within current cycle
    prev_cum = cum_cycles[cycle - 1] if cycle > 0 else 0
    n_in_cycle = n - prev_cum
    
    # 3. Get parameters for current cycle
    w = warm_up_steps[cycle]
    f_min_val = f_min[cycle]
    f_max_val = f_max[cycle]
    f_start_val = f_start[cycle]
    cl = cycle_lengths[cycle]
    
    # 4. Calculate f
    if n_in_cycle <= w:
        # Warm-up phase
        if w == 0:
            f = f_start_val
        else:
            f = (f_max_val - f_start_val) / w * n_in_cycle + f_start_val
    else:
        # Cosine decay phase
        if cl == w:
            f = f_min_val
        else:
            t = min((n_in_cycle - w) / (cl - w), 1.0)
            f = f_min_val + 0.5 * (f_max_val - f_min_val) * (1 + math.cos(t * math.pi))
            
    return f
```

## Subtopics

### LambdaLinearScheduler
A scheduler extending LambdaWarmUpCosineScheduler2, using linear decay instead of cosine decay after the warm-up phase [S1, unofficial].
**Formula:**
Linear decay phase within cycle: $f = f_{\min} + (f_{\max} - f_{\min}) \cdot \frac{L - n_{\text{in\_cycle}}}{L}$ [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
