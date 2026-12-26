# Adaptive Time Step for Spring Model Integration

Also called: Adaptive Time Step for Spring Model, Spring Model Adaptive Step

## Overview
An algorithm to determine the time step $T$ for integrating the position adjustment of points in a spring model, ensuring stability and preventing destruction of the connection structure during deformation [S1]. It computes the step size from the ratio of displacement to force magnitude, scaled by a user parameter [S1].

## How it works
**Inputs:**
- Force field $F(x)$ for each point $x$ [S1].
- Original positions $x_0$ for each point [S1].
- Current positions $x$ for each point [S1].
- User parameter $\gamma$ (gamma) [S1].

**Outputs:**
- Time step $T$ [S1].

**Data Structures:**
- Points are indexed by $x$ [S1].
- Positions $x$ and $x_0$ are vectors in $\mathbb{R}^3$ [G].
- Forces $F(x)$ are vectors in $\mathbb{R}^3$ [G].

**Steps:**
1. Calculate the force $F(x)$ for each point $x$ [S1].
2. For each point $x$, calculate the maximum distance from its original position $x_0$ to its current position $x$, which corresponds to the displacement magnitude $\|x - x_0\|$ [S1].
3. Divide this distance by the force magnitude $\|F(x)\|$ [S1].
4. Find the minimum of these ratios across all points $x$ [S1].
5. Multiply the result by the user parameter $\gamma$ (0.1) to get the time step $T$ [S1].

**Formula:**
$$T = \gamma \cdot \min_x \left( \frac{\max_{x_0} \|x - x_0\|}{\|F(x)\|} \right)$$

Where:
- $\gamma$ is the user-specified parameter [S1].
- $\min_x$ is the minimum over all points $x$ [S1].
- $\max_{x_0} \|x - x_0\|$ denotes the maximum distance from the original position $x_0$ to the current position $x$, interpreted as the displacement magnitude $\|x - x_0\|$ [S1].
- $\|F(x)\|$ is the magnitude of the force at $x$ [S1].

**Parameters:**
- $\gamma$: A user-specified parameter controlling the time step magnitude. Typical value: 0.1 [S1].

**Pitfalls:**
- If $T$ is too small, integration takes too many iterations, making the program slow [S1].
- If $T$ is too big, the solution may never stabilize [S1].
- The adaptive step prevents destroying the connection structure by constraining the maximum amount of deformation per iteration [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_adaptive_time_step(points_original, points_current, forces, gamma=0.1):
    """
    Calculate the adaptive time step for spring model integration.
    
    Args:
        points_original: List of original positions x_0.
        points_current: List of current positions x.
        forces: List of force vectors F(x) corresponding to each point.
        gamma: User-specified parameter (default 0.1).
        
    Returns:
        T: The calculated time step.
    """
    min_ratio = float('inf')
    
    for x_0, x, F in zip(points_original, points_current, forces):
        # Calculate displacement magnitude ||x - x_0||
        dx = x[0] - x_0[0]
        dy = x[1] - x_0[1]
        dz = x[2] - x_0[2]
        displacement_mag = math.sqrt(dx*dx + dy*dy + dz*dz)
        
        # Calculate force magnitude ||F(x)||
        fx, fy, fz = F[0], F[1], F[2]
        force_mag = math.sqrt(fx*fx + fy*fy + fz*fz)
        
        # Avoid division by zero; skip points with zero force [G]
        if force_mag == 0:
            continue
            
        ratio = displacement_mag / force_mag
        if ratio < min_ratio:
            min_ratio = ratio
            
    # If all forces are zero, min_ratio remains inf; return zero step [G]
    if min_ratio == float('inf'):
        return 0.0
        
    T = gamma * min_ratio
    return T
```

## Operating characteristics
Not given in the sources.

## Background
Developed for volume deformation in tensor visualization [S1]. The method was employed to ensure a reasonable time step for each round of integration in spring models, addressing the trade-off between integration speed and solution stability [S1]. Tested on data sets including single point load, delta wing, and cylinder with hemispherical cap [S1].

## Sources
[S1] Volume Deformation For Tensor Visualization, https://avis.soe.ucsc.edu/images.tensordef/vis02.tensordef.pdf, fetched 2026-10-28
