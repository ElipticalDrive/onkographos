# Logistic Density Mapping

Also called: Bell-shaped opacity

## Overview
Logistic Density Mapping converts TSDF or SDF voxel values into volumetric opacity, creating a thin "opacity shell" concentrated near the surface ($F=0$) [S1, unofficial]. It solves the problem of defining surface thickness in differentiable volume rendering by providing a bell-shaped opacity function that is more tightly concentrated around the surface than sigmoid-based mappings [S1, unofficial]. This results in fewer above-threshold voxels and a sparser octree structure at the same pruning threshold [S1, unofficial].

## How it works
**Inputs:**
- $F$: The TSDF value for a voxel (distance to surface, normalized) [S1, unofficial].
- $a$: A small positive offset defining the "inside" thickness boundary (e.g., $a = 0.1$ in normalized TSDF units) [S1, unofficial].
- $b$: The target opacity value at $F = -a$ (inside the surface) (e.g., $b = 0.5$) [S1, unofficial].
- $\alpha_{min}, \alpha_{max}$: The desired range for the final stored opacity values [S1, unofficial].
- $\alpha_{thresh}$: The pruning threshold for voxels [S1, unofficial].

**Outputs:**
- A sparse voxel grid where each active voxel stores an opacity value $\alpha \in [\alpha_{min}, \alpha_{max}]$ [S1, unofficial].

**Data Structures:**
- A sparse octree or hash map storing voxel positions and their computed opacity values [G]. Voxels with opacity below $\alpha_{thresh}$ are not stored [S1, unofficial].

**Steps:**
1. **Calculate the sharpness parameter $s$:** The parameter $s$ controls the sharpness of the bell curve [S1, unofficial]. It is derived by enforcing that the opacity at the inner boundary $F = -a$ equals $b$ [S1, unofficial].
   a. Solve for $u$ in the equation $\frac{4u}{(1+u)^2} = b$, where $u = e^{sa}$ [S1, unofficial].
   b. The quadratic solution for $u$ is:
      $$ u = \frac{2 - b \pm 2\sqrt{1-b}}{b} $$
   c. Select the root $u > 1$ to ensure $s > 0$ [S1, unofficial].
   d. Calculate $s$:
      $$ s = \frac{\ln u}{a} $$
2. **Compute raw opacity:** For each voxel with TSDF value $F$, compute the raw opacity $\alpha_{raw}$ using the logistic PDF normalized to peak at 1:
   $$ \alpha_{raw} = \phi_{bell}(F; s) = \frac{4 e^{-sF}}{(1 + e^{-sF})^2} $$
   This function is symmetric around $F=0$ and peaks at 1 when $F=0$ [S1, unofficial].
3. **Rescale opacity:** Map $\alpha_{raw}$ to the target range $[\alpha_{min}, \alpha_{max}]$ [S1, unofficial]. Since $\phi_{bell} \in [0, 1]$, a linear rescaling is applied:
   $$ \alpha = \alpha_{min} + \alpha_{raw} \times (\alpha_{max} - \alpha_{min}) $$
4. **Prune:** Voxels with opacity below $\alpha_{thresh}$ are discarded, while others are stored with their rescaled opacity $\alpha$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def logistic_density_mapping(F, a, b, alpha_min, alpha_max, alpha_thresh):
    # Step 1: Calculate sharpness s
    # Solve 4u / (1 + u)^2 = b for u > 1
    u = (2 - b + 2 * math.sqrt(1 - b)) / b
    s = math.log(u) / a

    # Step 2: Compute raw opacity
    exp_val = math.exp(-s * F)
    alpha_raw = (4 * exp_val) / ((1 + exp_val) ** 2)

    # Step 3: Rescale to [alpha_min, alpha_max]
    alpha = alpha_min + alpha_raw * (alpha_max - alpha_min)

    # Step 4: Prune
    if alpha < alpha_thresh:
        return None
    return alpha
```

**Edge Cases and Pitfalls:**
- $b$ must be strictly less than 1 to avoid division by zero in the $u$ calculation [S1, unofficial].
- $b$ should typically be in $(0, 1)$ to yield a meaningful $u > 1$ and $s > 0$ [S1, unofficial].
- The function assumes normalized TSDF units for $F$ and $a$ [S1, unofficial].

## Subtopics

### [Surface-Concentrated Opacity](23229-surface-concentrated-opacity.md)
Surface-Concentrated Opacity is an opacity formulation that encourages transparent free space and early termination at compact surfaces, combined with a scale-invariant density parameterization. It sets itself apart from alternatives like softplus activation by canceling the dependency on segment length in the gradient, ensuring that cells of equal opacity receive identically scaled gradients regardless of their size. This prevents the systematic bias against finely tiled surface detail and reduces floaters and persistent haze in large empty cells.

## Operating characteristics
- **Sparsity:** Compared to sigmoid mapping, logistic density mapping concentrates opacity more tightly around the surface, typically producing fewer above-threshold voxels (a thinner band) and a sparser octree at the same pruning threshold [S1, unofficial].
- **Performance:** The sparser structure can lead to faster rendering due to fewer voxels to evaluate and prune [S1, unofficial].

## Background
Logistic Density Mapping is motivated by the NeuS method [S1, unofficial]. The method provides an alternative to sigmoid-like mappings by enforcing a specific thickness at the inner boundary ($F=-a$) to create a consistent "opacity shell" [S1, unofficial].

## Sources
[S1] Advancing Structured Priors for Sparse-Voxel Surface Reconstruction, https://doi.org/10.48550/arxiv.2601.17720, fetched 2026-10-26 (unofficial)
