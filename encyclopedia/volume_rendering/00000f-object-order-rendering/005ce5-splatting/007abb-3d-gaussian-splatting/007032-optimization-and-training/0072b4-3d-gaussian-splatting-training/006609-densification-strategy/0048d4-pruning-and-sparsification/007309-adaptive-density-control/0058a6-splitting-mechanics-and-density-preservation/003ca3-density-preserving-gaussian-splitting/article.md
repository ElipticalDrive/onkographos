# Density-preserving Gaussian splitting


## Overview
Density-preserving Gaussian splitting is a densification strategy for 3D Gaussian Splatting that replaces a parent Gaussian with two children while maintaining the local density profile of the original shape [S1]. It solves the problem of loss function perturbations and Gaussian clustering caused by naive splitting operations [S1]. Unlike standard 3DGS which relies on cloning and opacity resets, this method discards cloning entirely and uses an offline-learned adaptation function to adjust child scale and opacity, ensuring the sum of the children's densities closely matches the parent's density [S1].

## How it works
**Inputs:**
*   Parent Gaussian parameters: mean $\mu_p$, scale $\sigma_p$ (vector), opacity $o_p$, rotation $R_p$, spherical harmonic coefficients $C_p$ [S1].
*   Splitting constant $\alpha$ (typically 0.3) [S1].

**Outputs:**
*   Two child Gaussians with parameters $(\mu_{c1}, \sigma_{c1}, o_{c1}, R_{c1}, C_{c1})$ and $(\mu_{c2}, \sigma_{c2}, o_{c2}, R_{c2}, C_{c2})$ [S1].

**Data Structures:**
*   Gaussian parameters are stored as standard 3DGS fields: 3D mean, 3D scale (log-space or linear), 4D quaternion (rotation), opacity scalar, and SH coefficients [G].

**Steps:**
1.  **Axis Selection:** Identify the principal axis corresponding to the largest scale value $\sigma_{max}$ of the parent Gaussian [S1].
2.  **Mean Shift:** Calculate the shift distance $\Delta = \alpha \cdot \sigma_{max}$ [S1]. Create two new means in the parent's local coordinate system:
    $$ \mu_{local, c1} = \mu_p + \Delta \cdot v_{axis} $$
    $$ \mu_{local, c2} = \mu_p - \Delta \cdot v_{axis} $$
    Transform these local means to world coordinates using the parent's rotation [S1].
3.  **Parameter Adaptation:** Compute the child scale $\sigma_c$ and opacity $o_c$ using the offline-learned function:
    $$ (\sigma_{c}, o_{c}) = \text{SplitAdaptation}(\sigma_{p}, o_{p}) $$
    This function ensures the resulting density of the sum of the two children is close to the density of the mother Gaussian [S1]. The adaptation accounts for opacity variations, unlike some prior methods [S1].
4.  **Inheritance:** Copy the parent's rotation $R_p$ and spherical harmonic coefficients $C_p$ to both children [S1].
    $$ R_{c1} = R_{c2} = R_p $$
    $$ C_{c1} = C_{c2} = C_p $$
5.  **Cloning Discard:** Do not perform cloning operations; rely exclusively on splitting for densification [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import List, Tuple

# Standard 3DGS Gaussian container [G]
class Gaussian:
    mean: List[float]
    scale: List[float]
    opacity: float
    rotation: List[float] # Quaternion [w, x, y, z]
    sh_coeffs: List[float]

def rotate_point(q: List[float], p: List[float]) -> List[float]:
    """Rotate point p by quaternion q [G]."""
    w, x, y, z = q
    px, py, pz = p
    # Standard quaternion rotation: v' = q * v * q_conj
    ix = w*px + y*pz - z*py
    iy = w*py + z*px - x*pz
    iz = w*pz + x*py - y*px
    iw = -x*px - y*py - z*pz
    return [
        ix*w + iw*-x + iy*-z - iz*-y,
        iy*w + iw*-y + iz*-x - ix*-z,
        iz*w + iw*-z + ix*-y - iy*-x
    ]

def SplitAdaptation(sigma_p: List[float], o_p: float) -> Tuple[List[float], float]:
    """Offline-learned function to adapt child scale and opacity [S1].
    Sources do not provide the exact mathematical form; it is an offline-learned mapping [S1]."""
    # In practice, this is a neural network or lookup table trained during the offline phase.
    # Returns (sigma_c, o_c)
    return sigma_p, o_p # Dummy return; actual implementation uses learned weights [S1]

def density_preserving_split(parent_gaussian: Gaussian, alpha: float = 0.3) -> Tuple[Gaussian, Gaussian]:
    # 1. Axis Selection
    max_scale_idx = parent_gaussian.scale.index(max(parent_gaussian.scale))
    sigma_max = parent_gaussian.scale[max_scale_idx]
    v_axis_local = [0.0, 0.0, 0.0]
    v_axis_local[max_scale_idx] = 1.0

    # 2. Mean Shift
    delta = alpha * sigma_max
    mu_local_c1 = [parent_gaussian.mean[i] + delta * v_axis_local[i] for i in range(3)]
    mu_local_c2 = [parent_gaussian.mean[i] - delta * v_axis_local[i] for i in range(3)]

    # Transform to world space
    mu_world_c1 = rotate_point(parent_gaussian.rotation, mu_local_c1)
    mu_world_c2 = rotate_point(parent_gaussian.rotation, mu_local_c2)

    # 3. Parameter Adaptation
    sigma_c, o_c = SplitAdaptation(parent_gaussian.scale, parent_gaussian.opacity)

    # 4. Inheritance
    rotation_c = parent_gaussian.rotation
    sh_coeffs_c = parent_gaussian.sh_coeffs

    # 5. Construct Children
    child1 = Gaussian(
        mean=mu_world_c1,
        scale=sigma_c,
        opacity=o_c,
        rotation=rotation_c,
        sh_coeffs=sh_coeffs_c
    )
    child2 = Gaussian(
        mean=mu_world_c2,
        scale=sigma_c,
        opacity=o_c,
        rotation=rotation_c,
        sh_coeffs=sh_coeffs_c
    )
    return child1, child2
```

**Edge Cases and Pitfalls:**
*   **Precision:** The constant $\alpha$ controls the mean shift magnitude; a typical value is 0.3 [S1].
*   **Degenerate Input:** If the parent Gaussian has equal scales along all axes, any axis can be chosen, but consistency is required [G].
*   **Perturbations:** Naive splitting causes loss perturbations; this method mitigates this by adapting opacity and size [S1].

## Subtopics

### Split Scaling Factor
A variant focusing on the scaling factor $k$ applied to the size of split Gaussians [S2, unofficial]. Theoretical analysis suggests $k = \sqrt[3]{0.5} \approx 0.79$, but empirical results show $k = 0.5$ produces superior results [S2, unofficial]. If $k$ is too large (e.g., 1.0), split Gaussians are oversized, causing spikes on intricate bending deformations [S2, unofficial]. If $k$ is too small (e.g., 0.1), split Gaussians are too small, causing fragmented surfaces [S2, unofficial].

### Optimal Split Radius Calculation
A geometric approach to determining the child Gaussian radius $R_s$ to minimize the absolute difference between overlapping and non-overlapping areas between the child and parent shapes [S3]. The formula is $R_s = R_0 \cdot \sqrt{1 - \frac{d^2}{L_0^2}}$, where $R_0$ is the parent radius, $d$ is the distance between child and parent centers, and $L_0$ is the length of the parent's longest axis [S3]. Increasing $R_s$ beyond this value creates additional non-overlapping area (geometric error), while decreasing it causes a loss of overlap relative to non-overlap [S3]. While geometrically optimal, practical optimality also depends on color, opacity, and occlusion, making this solution very close to, but not absolutely, the global optimum [S3].

## Operating characteristics
*   **Time Complexity:** The splitting operation itself is $O(1)$ per split, involving vector arithmetic and a lookup or evaluation of the offline-learned `SplitAdaptation` function [G].
*   **Memory Complexity:** Replaces one Gaussian with two, increasing the total Gaussian count. The offline-learned function requires no additional runtime memory beyond its parameters [G].
*   **Strengths:** Prevents Gaussian clustering and loss perturbations associated with naive splitting [S1]. Eliminates the need for opacity reset mechanisms used in original 3DGS [S1].
*   **Limitations:** Requires an offline training phase to learn the `SplitAdaptation` function [S1]. Discards cloning, which may limit densification speed in some scenarios compared to methods using both cloning and splitting [S1].
*   **When to use:** When high-fidelity rendering is required without the artifacts of naive splitting, and when an offline adaptation phase is feasible. Particularly useful for scenes with complex deformations where clustering is a risk [S1].

## Background
The method was introduced in BOGausS (Better Optimized Gaussian Splatting) [S1]. It addresses issues identified in earlier 3D Gaussian Splatting implementations where splitting operations caused perturbations in the loss function [S1]. The approach is inspired by prior work on correction mechanisms for opacity and size parameters [S1]. It distinguishes itself from other methods by discarding cloning operations entirely and relying solely on splitting for densification [S1].

## Sources
[S1] BOGausS: Better Optimized Gaussian Splatting, https://doi.org/10.23919/eusipco63237.2025.11226626, fetched 2026-10-26
[S2] GSDeformer: Direct Cage-based Deformation for 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2405.15491, fetched 2026-10-30 (unofficial)
[S3] Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering, https://doi.org/10.48550/arxiv.2508.12313, fetched 2026-10-26
