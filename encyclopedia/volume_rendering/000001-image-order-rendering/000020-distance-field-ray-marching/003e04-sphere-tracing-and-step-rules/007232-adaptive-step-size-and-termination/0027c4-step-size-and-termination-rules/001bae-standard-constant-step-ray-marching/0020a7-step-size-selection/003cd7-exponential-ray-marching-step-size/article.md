# Exponential Ray Marching Step Size
Also called: distance-proportional stepping, non-linear stepping

## Overview
Exponential ray marching is a step size selection strategy where the step size $\tau$ grows linearly with the distance $t$ along the ray, resulting in an exponential accumulation of distance [S1, unofficial]. This method allows the total computation cost to grow logarithmically with the scene diameter while maintaining visual fidelity [S1, unofficial]. It distinguishes itself from uniform disparity sampling by avoiding the loss of fidelity associated with constant step sizes in depth space, at the cost of a variable number of steps [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**:
  - $t$: Current distance along the ray from the camera origin [S1, unofficial].
  - $\text{size}$: Length of the largest axis of the scene's bounding box [S1, unofficial].
- **Output**:
  - $\tau$: The computed step size for the current ray march [S1, unofficial].

**Data Structures**
No complex data structures are required. The method relies on scalar arithmetic [G].

**Numbered Steps**
1. Calculate the unclamped step size proportional to the current distance:
   $$ \tau_{\text{raw}} = \frac{t}{256} $$
2. Define the lower bound $\tau_{\min}$:
   $$ \tau_{\min} = \frac{\sqrt{3}}{1024} $$
3. Define the upper bound $\tau_{\max}$:
   $$ \tau_{\max} = \text{size} \times \frac{\sqrt{3}}{1024} $$
4. Clamp $\tau_{\text{raw}}$ to the interval $[\tau_{\min}, \tau_{\max}]$:
   $$ \tau = \max(\tau_{\min}, \min(\tau_{\text{raw}}, \tau_{\max})) $$
[S1, unofficial]

**Parameters**
- Base divisor: $256$ [S1, unofficial].
- Minimum step size constant: $\frac{\sqrt{3}}{1024}$ [S1, unofficial].
- Maximum step size multiplier: $\text{size} \times \frac{\sqrt{3}}{1024}$ [S1, unofficial].

**Edge Cases and Pitfalls**
- **Zero Distance**: If $t=0$, $\tau_{\text{raw}}=0$. The clamping ensures $\tau$ defaults to $\tau_{\min}$, preventing zero-length steps [G].
- **Scene Size Dependency**: The upper bound scales with $\text{size}$. If $\text{size}$ is not accurately defined, the step size may become excessively large, causing missed geometry or aliasing [G].
- **Precision**: For very large scenes, $t$ can become large, potentially leading to floating-point precision issues if not handled with appropriate data types [G]. However, the logarithmic growth mitigates the total number of steps [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_exponential_step_size(t, size):
    """
    Computes the step size for exponential ray marching.
    
    Args:
        t (float): Current distance along the ray from the camera origin.
        size (float): Length of the largest axis of the scene's bounding box.
        
    Returns:
        float: The clamped step size tau.
    """
    # Constants from the source
    sqrt_3 = math.sqrt(3)
    min_tau = sqrt_3 / 1024.0
    max_tau = size * (sqrt_3 / 1024.0)
    
    # Linear proportionality to distance
    tau_raw = t / 256.0
    
    # Clamp to bounds
    tau = max(min_tau, min(tau_raw, max_tau))
    
    return tau
```

## Subtopics

### [Clamped Exponential Stepping](24969-clamped-exponential-stepping.md)
A variant that explicitly enforces hard bounds on the step size to prevent instability or excessive steps in unbounded scenes. It combines linear stepping at close range with exponential stepping at distance.

## Operating characteristics
- **Time Complexity**: The number of steps grows logarithmically with the scene diameter [S1, unofficial].
- **Memory Complexity**: $O(1)$ auxiliary memory [G].
- **Performance**: It avoids the fidelity loss of disparity sampling (which uses constant steps) while being faster than uniform spatial sampling for distant objects [S1, unofficial].
- **Limitations**: Not given in the sources [G].
- **When to Use**: Suitable for large, unbounded scenes where computational efficiency is critical and the scene geometry is relatively smooth or low-frequency at a distance [G].
- **When Not to Use**: Not given in the sources [G].

## Background
The method was introduced by Thomas Müller et al. in the context of Instant Neural Graphics Primitives (Instant-NGP) [S1, unofficial]. It builds on the observation that non-linear step sizes can improve rendering efficiency, following earlier recommendations by Mildenhall et al. [2019] for sampling uniformly in disparity space [S1, unofficial]. The specific formulation, using a divisor of $256$ and clamping based on the scene's bounding box diagonal, was designed to balance the trade-off between rendering speed and visual quality in real-time neural rendering applications [S1, unofficial]. It contrasts with disparity sampling, which requires a constant number of steps but can lead to fidelity loss [S1, unofficial].

## Sources
[S1] Nvidia – learning representations of positions in a 3D scene [pdf], https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf, fetched 2026-10-26 (unofficial)
