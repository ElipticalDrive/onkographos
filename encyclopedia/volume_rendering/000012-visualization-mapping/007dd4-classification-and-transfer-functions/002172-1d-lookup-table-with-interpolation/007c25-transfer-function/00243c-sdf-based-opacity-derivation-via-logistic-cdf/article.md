# SDF-based Opacity Derivation via Logistic CDF

Also called: Alpha compositing via logistic CDF, Discrete opacity computation from SDF, Eqn. 13, NeuS Opacity Derivation, NeuS Opacity Formula, Visibility Computation

## Overview
This method computes the discrete opacity $\alpha_i$ for a ray segment $[t_i, t_{i+1}]$ in volume rendering by converting a Signed Distance Function (SDF) $f$ into a density field using the Cumulative Distribution Function (CDF) of the logistic distribution [S1, unofficial]. It solves the problem of correctly modeling surface opacity by ensuring the weight function peaks at the surface intersection (zero level set), thereby avoiding the bias inherent in naive SDF-to-density mappings that do not account for the geometric significance of the zero-crossing [S1, unofficial]. Unlike [Opacity Correction for Slice Count Invariance](1277-opacity-correction-for-slice-count-invariance.md) which adjusts for sampling density, or [Alpha-to-Weight Computation (Forward)](2373-alpha-to-weight-computation-forward.md) which maps pre-defined alpha to weight, this method derives opacity directly from the geometric gradient of the implicit surface [G].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{v}$ (unit vector) [G].
- SDF network $f: \mathbb{R}^3 \rightarrow \mathbb{R}$, where $f(\mathbf{x}) > 0$ outside the surface and $f(\mathbf{x}) < 0$ inside [S1, unofficial].
- Steepness parameter $s$ for the logistic distribution [S1, unofficial].
- Sample points along the ray: $\mathbf{p}(t_i) = \mathbf{o} + t_i \mathbf{v}$ for $i = 0, \dots, N$ [G].

**Outputs:**
- Discrete opacity values $\alpha_i \in [0, 1]$ for each segment $[t_i, t_{i+1}]$ [S1, unofficial].

**Data Structures:**
- Array of sample distances $t \in \mathbb{R}^{N+1}$, storing $t_0, \dots, t_N$ [G].
- Array of SDF values $F \in \mathbb{R}^{N+1}$, where $F_i = f(\mathbf{p}(t_i))$ [G].
- Array of CDF values $\Phi \in \mathbb{R}^{N+1}$, where $\Phi_i = \Phi_s(F_i)$ [G].

**Numbered Steps:**
1. **Evaluate SDF:** Compute the signed distance $F_i = f(\mathbf{p}(t_i))$ for all sample points $i=0 \dots N$ [G].
2. **Compute Logistic CDF:** For each $i$, compute the logistic CDF value $\Phi_s(F_i)$ using the closed-form expression [S1, unofficial]:
   $$ \Phi_s(x) = \frac{1}{1 + e^{-sx}} $$
3. **Compute Segment Opacity:** For each segment $i$ from $0$ to $N-1$, calculate the opacity $\alpha_i$ using the derived formula [S1, unofficial]:
   $$ \alpha_i = \max \left( \frac{\Phi_s(F_i) - \Phi_s(F_{i+1})}{\Phi_s(F_i)}, 0 \right) $$
   This formula handles both entering and exiting the surface [S1, unofficial]. If the ray is exiting the surface (SDF increasing), the numerator becomes negative or zero, and the $\max(\cdot, 0)$ clamps the opacity to 0 [S1, unofficial].

**Parameters:**
- $s$ (steepness): Controls the sharpness of the transition. Not given in the sources. [S1, unofficial]
- $N$ (number of samples): Typically 128 in implementations like PIR [S2].

**Edge Cases and Pitfalls:**
- **Division by Zero:** If $\Phi_s(F_i) = 0$, the denominator is zero. This occurs if $F_i \rightarrow -\infty$ (deep inside the surface). In practice, clamp $F_i$ or add a small epsilon to the denominator [G].
- **Numerical Stability:** For large positive $F_i$ (far outside), $\Phi_s(F_i) \approx 1$. For large negative $F_i$, $\Phi_s(F_i) \approx 0$. Ensure floating-point precision is sufficient to distinguish small differences in $\Phi_s$ near the surface [G].
- **Gradient Ambiguity:** The $\max(\cdot, 0)$ handles cases where numerical noise causes the SDF to increase slightly while entering the surface, or decreases while exiting [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_sdf_opacity(sdf_func, ray_o, ray_v, t_samples, s=10.0):
    """
    Compute discrete opacity for ray segments using SDF-based logistic CDF.
    
    Args:
        sdf_func: Function f(x) returning signed distance.
        ray_o: Ray origin (3,) array.
        ray_v: Ray direction (3,) array, assumed unit length.
        t_samples: Array of distances t_i (N+1,).
        s: Steepness parameter for logistic CDF.
        
    Returns:
        alphas: Array of opacities alpha_i (N,).
    """
    N = len(t_samples) - 1
    alphas = np.zeros(N)
    
    # 1. Evaluate SDF at all sample points: p(t) = o + t * v
    points = ray_o[np.newaxis, :] + t_samples[:, np.newaxis] * ray_v[np.newaxis, :]
    sdf_values = np.array([sdf_func(p) for p in points])
    
    # 2. Compute Logistic CDF: Phi_s(x) = 1 / (1 + exp(-s*x))
    phi_values = 1.0 / (1.0 + np.exp(-s * sdf_values))
    
    # 3. Compute opacity for each segment
    for i in range(N):
        phi_curr = phi_values[i]
        phi_next = phi_values[i+1]
        
        # Guard against division by zero when deep inside the surface [G]
        if phi_curr < 1e-8:
            alphas[i] = 0.0
            continue
            
        # Formula: max((Phi(t_i) - Phi(t_{i+1})) / Phi(t_i), 0)
        alpha = (phi_curr - phi_next) / phi_curr
        alphas[i] = max(alpha, 0.0)
        
    return alphas
```

## Subtopics

### [Coverage-based Opacity Mapping](4519-coverage-based-opacity-mapping.md)
Coverage-based Opacity Mapping is a method to convert accumulated unnormalized Gaussian weight $W_k$ into per-layer coverage opacity $\alpha_k$, replacing threshold-based clamping with a smooth, monotonically increasing mapping based on the partition-of-unity assumption. It solves the problem of jagged, aliased edges and incorrect blending in surface splatting by treating each layer as a partially covering opaque surface, allowing residual transmittance to reveal deeper layers. Unlike the single-layer ternary depth test which produces hard transitions, this method yields smooth opacity falloff against the background and gradual transitions in overlap regions. It operates after [SDF-based Opacity Derivation via Logistic CDF](3233-sdf-based-opacity-derivation-via-logistic-cdf.md) by handling the final compositing of surface layers rather than deriving initial opacity from signed distances [G].

### [SDF-based Volume Rendering](9964-sdf-based-volume-rendering.md)
SDF-based volume rendering is a technique that converts a Signed Distance Field (SDF) into volumetric opacity or density to enable differentiable volume rendering of surfaces [G]. It solves the problem of modeling surface opacity by ensuring the weight function peaks at the surface intersection (zero level set), avoiding the bias of naive SDF-to-density mappings that do not account for the geometric significance of the zero-crossing.

### NeUDF Discretization (Alpha Compositing)
NeUDF Discretization is a variant that discretizes the continuous weight function for volume rendering by dividing the sample ray into bins and computing opacity ($\alpha_i$) for each bin based on the Unsigned Distance Field (UDF) values at the bin boundaries [S3]. It uses a modified alpha calculation: $\alpha_i = \frac{\varsigma_i^{\max} - \varsigma_i^{\min}}{\varsigma_i^{\max}}$, where $\varsigma_i^{\max}$ and $\varsigma_i^{\min}$ are the maximum and minimum of the set $\{\varsigma_r \circ \Psi \circ p(t_i), \varsigma_r \circ \Psi \circ p(t_{i+1})\}$ [S3]. This differs from the standard SDF logistic CDF method by using absolute differences and max/min operations on the transformed UDF values, accommodating unsigned distance fields [S3].

## Operating characteristics
- **Time Complexity:** $O(N)$ per ray, where $N$ is the number of samples. The dominant cost is the SDF evaluation and the logistic CDF computation [G].
- **Memory Complexity:** $O(N)$ to store SDF and CDF values for the ray [G].
- **Measured Performance:** In PIR, $N=128$ samples are used per ray segment [S2]. Performance scales linearly with $N$ [G].
- **Strengths:** Unbiased surface representation; differentiable; handles surface entry/exit correctly without ad-hoc thresholds [S1, unofficial].
- **Limitations:** Requires an SDF (or UDF) network; sensitive to the steepness parameter $s$; numerical stability issues near deep interior/exterior regions if not handled [G].
- **When to use:** When rendering implicit surfaces with volume rendering techniques, especially in neural rendering frameworks like NeuS [S1, unofficial].
- **When not to use:** When only voxel grids are available without an implicit surface representation, or when performance constraints prohibit per-sample SDF evaluations [G].

## Background
First described in the NeuS paper (2021) [S1, unofficial], this method computes discrete opacity for volume rendering [S1, unofficial]. It addresses the bias in previous SDF-to-density conversions by leveraging the properties of the logistic distribution's CDF [S1, unofficial]. It has been adopted in subsequent works such as PIR (2025) [S2] and NeUDF (2023) [S3].

## Sources
[S1] NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction, https://doi.org/10.48550/arxiv.2106.10689, fetched 2026-10-26 (unofficial)
[S2] PIR: Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization, https://doi.org/10.1109/3dv66043.2025.00055, fetched 2026-10-26
[S3] NeUDF: Leaning Neural Unsigned Distance Fields with Volume Rendering, https://doi.org/10.1109/cvpr52729.2023.00031, fetched 2026-10-26
