# Log-Sine Decay Learning Rate Schedule with Warm-up

Also called: Learning Rate Schedule with Warmup and Decay, Log-Sine Schedule, Sine-Log Decay with Warmup

## Overview
This schedule stabilizes the optimization of neural microfacet fields by combining a warmup phase with a log-sine decay curve [S1]. It differs from standard exponential decay by using a sine-based transition during warmup and an exponential-logarithmic decay profile [S1].

## How it works
**Inputs and Outputs:**
- Input: Current iteration index $i$, total iterations $N_T$, warmup steps $N_w$, decay multiplier $m_w$, total decay factor $d_w$ [S1].
- Output: Learning rate multiplier $LR(i)$ [S1].

**Data Structures:**
No specific data structures are required for the schedule itself; it is a stateless function of the iteration count. However, the implementation context requires tracking the current iteration $i$ within the training loop [G].

**Parameters:**
- $N_w = 100$: Number of warmup steps [S1].
- $N_T = 3 \cdot 10^4$: Total number of training iterations [S1].
- $m_w = 0.1$: Decay multiplier [S1].
- $d_w = 10^{-3}$: Total decay factor [S1].
- Base learning rates: $0.02$ for rank 1 and 2 tensor components, $10^{-3}$ for all other parameters [S1].
- Optimizer: Adam with $\beta_1 = 0.9$, $\beta_2 = 0.99$, $\varepsilon = 10^{-15}$ [S1].

**Formula:**
The learning rate multiplier for iteration $i$ is calculated as [S1]:

$$LR(i) = \left[ m_w + (1 - m_w) \sin \left( \frac{\pi}{2} \text{clip} \left( \frac{i}{N_w}, 0, 1 \right) \right) \right] e^{\frac{i}{N_T} \log(d_w)}$$

Where:
- $i$: Current iteration index [S1].
- $\text{clip}(x, 0, 1)$: Clamps $x$ to the range $[0, 1]$ [G].
- $\sin$: Sine function operating in radians [G].
- $e$: Base of the natural logarithm [G].

**Steps:**
1. Calculate the warmup progress ratio: $r_w = \frac{i}{N_w}$ [S1].
2. Clamp the warmup progress: $r_{w, \text{clip}} = \max(0, \min(1, r_w))$ [S1].
3. Compute the warmup factor: $F_w = m_w + (1 - m_w) \sin \left( \frac{\pi}{2} r_{w, \text{clip}} \right)$ [S1].
4. Compute the decay factor: $F_d = e^{\frac{i}{N_T} \log(d_w)}$ [S1].
5. Compute the final multiplier: $LR(i) = F_w \cdot F_d$ [S1].
6. Multiply the base learning rate for the specific parameter group by $LR(i)$ to obtain the effective learning rate [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def log_sine_decay_schedule(i, N_w=100, N_T=30000, m_w=0.1, d_w=1e-3):
    """
    Calculate the learning rate multiplier for the Log-Sine Decay schedule.
    
    Args:
        i (int): Current iteration index.
        N_w (int): Number of warmup steps.
        N_T (int): Total number of iterations.
        m_w (float): Decay multiplier.
        d_w (float): Total decay factor.
        
    Returns:
        float: Learning rate multiplier.
    """
    # Step 1 & 2: Warmup progress and clipping
    warmup_ratio = i / N_w
    clipped_ratio = max(0.0, min(1.0, warmup_ratio))
    
    # Step 3: Warmup factor
    warmup_factor = m_w + (1.0 - m_w) * math.sin(math.pi / 2.0 * clipped_ratio)
    
    # Step 4: Decay factor
    decay_factor = math.exp((i / N_T) * math.log(d_w))
    
    # Step 5: Final multiplier
    multiplier = warmup_factor * decay_factor
    
    return multiplier
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** If $N_w = 0$, division by zero occurs. The sources specify $N_w = 100$, so this is not an issue in the defined context [S1].
- **Iteration Bounds:** The schedule is applied for iterations $0 \le i < N_T$ [S1].

## Subtopics

### Exponential Decay Learning Rate Schedule
The parent method, which uses a simpler exponential decay without the warmup sine component [S1]. Choose this when warmup is not needed or a simpler schedule is preferred [G]. [9145-exponential-decay-learning-rate-schedule.md]

### Step Decay Learning Rate Schedule
A sibling method that reduces the learning rate by a fixed factor at specific intervals [G]. Choose this for discrete, coarse-grained learning rate adjustments [G]. [11852-step-decay-learning-rate-schedule.md]

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(1)$ per iteration, involving basic arithmetic and trigonometric operations [G].
- Memory: $O(1)$, no additional storage required [G].

**Measured Performance:**
- Used in the optimization of neural microfacet fields for inverse rendering [S1].
- Achieved high PSNR scores on various objects (e.g., 35.83 on teapot, 24.49 on hotdog) when combined with Adam optimizer and specific sampling strategies [S1].

**Scaling:**
- The schedule scales with the total number of iterations $N_T$ and warmup steps $N_w$ [S1]. Adjusting these parameters linearly affects the duration of the warmup and decay phases [G].

**Strengths and Limitations:**
- **Strengths:** The warmup phase stabilizes early training, while the log-sine decay provides a smooth transition to lower learning rates, reducing variance in the estimated rendering equation [S1].
- **Limitations:** The schedule is specific to the defined parameters ($N_w, N_T, m_w, d_w$) [S1]. Deviating from these may require re-tuning. The sources do not provide a general analysis of sensitivity to these parameters [S1].

**When to Use:**
- Use this schedule when training neural microfacet fields with Adam optimizer, especially when warmup is beneficial for stability [S1].

**When Not to Use:**
- Avoid if the training does not require warmup or if a simpler decay schedule is sufficient [G].

## Background
**Origin:**
- Introduced in "Neural Microfacet Fields for Inverse Rendering" (ICCV 2023) [S1].
- The method builds on TensoRF and Ref-NeRF, adapting their learning rate strategies for microfacet field optimization [S1].

**History and Development:**
- The schedule combines elements from Ref-NeRF's log-linear decay and a sine-based warmup, tailored for the specific challenges of inverse rendering with neural microfacet fields [S1].
- It is used in conjunction with quasi-random sampling sequences (Sobolev sequence with Owens scrambling) to reduce variance in the rendering equation estimation [S1].

**Usage:**
- Applied in inverse rendering tasks, specifically for supervising neural microfacet fields using photometric and orientation losses [S1].
- Used with upsampling of TensoRF resolution from $32^3$ to $300^3$ at specific steps (500, 1000, 2000, 3000, 4000, 5500, 7000) [S1].

## Sources
[S1] Neural Microfacet Fields for Inverse Rendering, https://doi.org/10.1109/iccv51070.2023.00044, fetched 2026-10-26
