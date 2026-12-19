# RMSE Loss for Constant Model

Also called: RMSE for Constant Model

## Overview
[G] Computes the Root Mean Squared Error between observed intensities and a predicted intensity derived from a constant-volume model, serving as a photometric regularization loss in radiance-field optimization. It differs from standard MSE by explicitly modeling the attenuation of a constant source intensity through a medium defined by density ($\sigma$) and step size ($ds$), rather than comparing raw pixel values directly.

## How it works
**Inputs:**
- `intensity`: Array of observed intensity values $I_k$, size $N$.
- `sigma`: Volume density parameter $\sigma$.
- `q`: Emission coefficient (source strength).
- `ds`: Step size $\Delta s$ along the ray.

**Outputs:**
- `rmse`: Root Mean Squared Error.

**Data Structures:**
- `intensity`: Array of floats, size $N$.
- `squared`: Accumulator for squared errors, initialized to 0.

**Steps:**
1. Validate inputs: if `intensity` is empty or `ds` $\le 0$, return $\infty$ [G].
2. Initialize `squared` = 0.
3. Loop $k$ from 0 to $N-1$:
   a. Calculate predicted intensity $P_k$ using the constant model: $P_k = q \cdot \frac{1 - e^{-\sigma \cdot (k \cdot ds)}}{\sigma}$ [G]. If $\sigma \to 0$, $P_k = q \cdot (k \cdot ds)$ [G].
   b. Calculate error: $e_k = P_k - I_k$.
   c. Update `squared` += $e_k^2$.
4. Return $\sqrt{\text{squared} / N}$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rmse_constant_model(intensity: list[float], sigma: float, q: float, ds: float) -> float:
    if not intensity or ds <= 0:
        return float('inf')
    
    squared = 0.0
    n = len(intensity)
    
    for k in range(n):
        s = k * ds
        
        if sigma == 0:
            predicted = q * s
        else:
            predicted = q * (1.0 - math.exp(-sigma * s)) / sigma
            
        error = predicted - intensity[k]
        squared += error * error
        
    return math.sqrt(squared / n)
```

**Parameters:**
- `sigma`: Volume density. Typical values depend on scene scale.
- `q`: Emission coefficient.
- `ds`: Step size. Must be $> 0$.

**Edge Cases:**
- Empty input or non-positive step size returns $\infty$ [G].
- Zero density requires the limit case $q \cdot s$ for numerical stability [G].

## Subtopics

### [Depth RMSE and L1 Calculation](17549-depth-rmse-and-l1-calculation.md)
[G] Computes quantitative reconstruction errors between predicted and ground truth depth maps, serving as a validation metric for differentiable volume rendering and neural radiance field optimization. Unlike standard photometric losses, it explicitly evaluates geometric consistency by rendering ground truth and reconstructed meshes from randomly sampled camera views that avoid seeing unseen ground truth points. It sets itself apart from simple pixel-wise comparisons by incorporating validity masks to exclude invalid depth values and by supporting multiple error formulations including absolute, relative, and log-squared differences.

## Operating characteristics
- **Time Complexity**: $O(N)$, where $N$ is the number of intensity samples [G].
- **Memory Complexity**: $O(1)$ auxiliary space [G].
- **Strengths**: Simple to implement; provides a direct geometric/photometric consistency check for constant media.
- **Limitations**: Assumes a constant density and emission model, which is a strong simplification for complex scenes. Sensitive to the choice of $ds$ and $\sigma$ [G].

## Background
[G] Originates from basic volume rendering principles where a constant source is attenuated by a medium. The specific implementation details are not provided in the sources.

## Sources
[S1] wyh1309/hpc_foundational_demos, https://github.com/wyh1309/hpc_foundational_demos, fetched 2026-10-26 (unofficial)
