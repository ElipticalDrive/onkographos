# Clamped Exponential Stepping

Also called: Exponential stepping with bounds, Instant-NGP stepping

## Overview
Clamped exponential stepping is a ray marching step size strategy for unbounded scenes that combines linear stepping at close range with exponential stepping at distance, clamped by minimum and maximum step sizes [S1]. It sets itself apart from standard exponential stepping by enforcing hard bounds on the step size [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $t_0$: The starting position of the ray [S1].
    *   $a$: A small cone angle parameter in $\mathbb{R}^+$ controlling the exponential growth rate [S1].
    *   $\Delta t_{\min}$: The minimum step size, used for linear stepping near the camera [S1].
    *   $\Delta t_{\max}$: The maximum step size, used for linear stepping far from the camera [S1].
*   **Outputs:**
    *   $t_{i+1}$: The next position along the ray given the current position $t_i$ and step index $i$ [S1].
    *   $g(i)$: The invertible forward stepping function mapping step index $i$ to position $t$ [S1].
    *   $g^{-1}(t)$: The invertible inverse stepping function mapping position $t$ to step index $i$ [S1].

**Data Structures:**
The method requires only scalar variables for the parameters and current state [S1].

**Parameters:**
*   $a$: Small cone angle. Typical values are not given in the sources [S1].
*   $\Delta t_{\min}$: Minimum step size. Typical values are not given in the sources [S1].
*   $\Delta t_{\max}$: Maximum step size. Typical values are not given in the sources [S1].
*   $t_0$: Starting position. Typical values are not given in the sources [S1].
*   $t_{i_{\min}}$: Position at step index $i_{\min}$, marking the transition from linear to exponential stepping [S1].
*   $t_{i_{\max}}$: Position at step index $i_{\max}$, marking the transition from exponential to linear stepping [S1].

**Numbered Steps:**
1.  Calculate the boundary indices $i_{\min}$ and $i_{\max}$ in stepping space using the provided formulas [S1].
2.  Determine the transition positions $t_{i_{\min}}$ and $t_{i_{\max}}$ based on the stepping regime [S1].
3.  For a given current position $t_i$ and step index $i$, compute the next position $t_{i+1}$ using the clamped exponential formula [S1].
4.  Alternatively, use the invertible functions $g(i)$ and $g^{-1}(t)$ to map between step indices and positions directly [S1].

**Formulas:**
The core stepping update is [S1]:
$$t_{i+1} = \min(\max(t_i \cdot (1 + a), \Delta t_{\min}), \Delta t_{\max})$$

The invertible forward stepping function $g(i)$ maps step index $i$ to position $t$ [S1]:
$$g(i) = \begin{cases} t_0 + i \cdot \Delta t_{\min} & \text{if } i < i_{\min} \\ t_{i_{\min}} \cdot (1 + a)^{1-i_{\min}} & \text{if } i_{\min} \leq i < i_{\max}, \\ t_{i_{\max}} + (i - i_{\max}) \cdot \Delta t_{\max} & \text{if } i \geq i_{\max} \end{cases}$$

The invertible inverse stepping function $g^{-1}(t)$ maps position $t$ to step index $i$ [S1]:
$$g^{-1}(t) = \begin{cases} \frac{t-t_0}{\Delta t_{\min}} & \text{if } t < t_{i_{\min}} \\ i_{\min} + \log\left(\frac{t}{t_{i_{\min}}} - (1 + a)\right) & \text{if } t_{i_{\min}} \leq t < t_{i_{\max}}, \\ i_{\max} + \frac{t-t_{i_{\max}}}{\Delta t_{\max}} & \text{if } t \geq t_{i_{\max}} \end{cases}$$

The boundary indices $i_{\min}$ and $i_{\max}$ in stepping space are calculated as [S1]:
$$i_{\min} = \frac{1}{a} - \frac{t_0}{\Delta t_{\min}}$$
$$i_{\max} = \log\left(\frac{\Delta t_{i_{\max}}}{a \cdot t_{i_{\min}}} - (1 + c)\right) + i_{\min}$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_boundaries(t0, a, dt_min, dt_max):
    """Calculate boundary indices i_min and i_max exactly as defined in the source [S1]."""
    i_min = (1.0 / a) - (t0 / dt_min)
    # Source formula uses Delta_t_i_max and c; implemented exactly as written [S1]
    t_i_min = t0 + i_min * dt_min
    arg = (dt_max / (a * t_i_min)) - 1.0
    i_max = math.log(arg) + i_min
    return i_min, i_max, t_i_min

def forward_step(t_i, a, dt_min, dt_max):
    """Compute next position t_{i+1} using the clamped exponential formula [S1]."""
    return min(max(t_i * (1.0 + a), dt_min), dt_max)

def invertible_forward(i, t0, dt_min, dt_max, i_min, i_max, t_i_min, t_i_max):
    """Map step index i to position t using the invertible forward stepping function g(i) [S1]."""
    if i < i_min:
        return t0 + i * dt_min
    elif i < i_max:
        # Matches source formula exactly: t_{i_min} * (1 + a)^{1-i_min} [S1]
        return t_i_min * ((1 + a) ** (1 - i_min))
    else:
        return t_i_max + (i - i_max) * dt_max

def invertible_inverse(t, t0, dt_min, dt_max, i_min, i_max, t_i_min, t_i_max):
    """Map position t to step index i using the invertible inverse stepping function g^{-1}(t) [S1]."""
    if t < t_i_min:
        return (t - t0) / dt_min
    elif t < t_i_max:
        return i_min + math.log((t / t_i_min) - (1 + a))
    else:
        return i_max + (t - t_i_max) / dt_max
```

**Edge Cases and Pitfalls:**
*   The formula for $i_{\max}$ contains undefined variables $c$ and $\Delta t_{i_{\max}}$ in the source text [S1].
*   The logarithm in $g^{-1}(t)$ requires its argument $\frac{t}{t_{i_{\min}}} - (1 + a)$ to be positive for valid indices [G].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Prevents excessive step sizes in unbounded scenes [S1].
*   **Limitations:** The formula for $i_{\max}$ contains undefined variables in the source text [S1].

**When to Use:**
Use for unbounded scenes where a combination of high precision near the camera and efficiency at a distance is required [S1].

**When Not to Use:**
Not given in the sources.

## Background
**Origin:**
Clamped exponential stepping is used in Instant-NGP for unbounded scenes [S1].

**History and Development:**
The method is described in the context of the paper "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric" by Eli Shechtman and Oliver Wang (2018) [S1].

**Where it is Used:**
Used in Instant-NGP for ray marching in unbounded scenes [S1].

## Sources
[S1] PDF Frustum Volume Caching for Accelerated NeRF Rendering, https://steimich96.github.io/FrustumVolumeCaching/assets/paper/FrustumVolumeCaching.pdf, fetched 2026-11-05
