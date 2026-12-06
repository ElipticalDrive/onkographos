# Adaptive SH Regularization

Also called: Directional support-aware SH regularization

## Overview
Adaptive SH Regularization suppresses non-DC (higher-order, $l > 0$) SH components for vertices with insufficient directional support, while preserving the DC ($l = 0$) component, to prevent overfitting under sparse or uneven observations [S1, unofficial]. Unlike baselines that incorporate additional views through iterative optimization without adapting SH complexity, this method explicitly adapts SH complexity to available directional support, yielding more stable fidelity gains and improved conditioning of the linear system [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Per-vertex SH coefficients $\mathbf{c}_i$, the set of observed viewing directions $\{\omega_k\}$ for vertex $i$, and a support threshold parameter [S1, unofficial].
*   **Output:** Regularized SH coefficients $\mathbf{c}_i'$ suitable for rendering and further optimization [S1, unofficial].

**Data Structures**
The method operates on the standard SH coefficient vector for each Gaussian [G]. For degree $L$, the vector has size $(L+1)^2$ [G]. The coefficients are typically stored in a flat array or tensor, indexed by band $l$ and order $m$ [G].

**Steps**
1.  **Evaluate Directional Support:** For each vertex $i$, determine the set of viewing directions $\{\omega_k\}$ from which it is observed in the training data [S1, unofficial].
2.  **Check Support Criterion:** For each SH band $l$ (where $l=0$ is DC, $l>0$ are higher-order), evaluate whether the available viewing directions provide sufficient constraints [S1, unofficial]. The criterion is defined by equation (25) in [S1, unofficial]. The exact mathematical form of (25) is not provided in the sources, but it implicitly determines if the band is "well-supported" or "weakly supported" based on the geometry of the viewing cone [S1, unofficial].
3.  **Compute Regularization Weights:** Assign a regularization weight $\lambda_{i,l}$ to each band $l$ of vertex $i$ [S1, unofficial]:
    *   If band $l$ satisfies the support criterion (well-supported), apply weak regularization (small $\lambda_{i,l}$) [S1, unofficial].
    *   If band $l$ does not satisfy the criterion (weakly supported), apply strong suppression (large $\lambda_{i,l}$) [S1, unofficial].
    *   The DC component ($l=0$) is always preserved (weak regularization) regardless of support, as it represents average color [S1, unofficial].
4.  **Apply Regularization in LLS:** When solving the Least Squares System (LLS) for SH coefficients (as in [CF-Splat](12021-cf-splat-closed-form-triangle-splatting-with-mesh-priors.md)), incorporate these weights into the diagonal of the regularization matrix [S1, unofficial]. This modifies the normal equations to penalize large coefficients in weakly supported bands more heavily [S1, unofficial].

**Formulas**
The regularization term added to the loss or LLS system for vertex $i$ is:
$$ \mathcal{L}_{reg} = \sum_{l=0}^{L} \lambda_{i,l} \sum_{m=-l}^{l} |c_{i,l,m}|^2 $$
Where:
*   $c_{i,l,m}$ is the SH coefficient for vertex $i$, band $l$, order $m$ [G].
*   $\lambda_{i,l}$ is the adaptive weight for band $l$ [S1, unofficial].
*   The support criterion (Eq. 25) determines $\lambda_{i,l}$ [S1, unofficial]. Specifically, as more views are added, more bands satisfy the criterion, leading to weaker regularization for those bands (Eq. 26) [S1, unofficial].

**Parameters**
*   **Support Threshold:** Implicitly defined in equation (25) [S1, unofficial]. It controls the transition between weak and strong regularization [S1, unofficial]. Not given in the sources as a specific numerical value, but described as determining whether an SH band receives weak or strong regularization based on available viewing directions [S1, unofficial].
*   **Regularization Strength Ratio:** The ratio between strong and weak $\lambda$ [G]. Not given in the sources.

**Edge Cases and Pitfalls**
*   **Overfitting:** Without regularization, unconstrained SH coefficients lacking sufficient directional constraints overfit input views and generalize poorly to unseen viewpoints, producing noisy colors [S1, unofficial].
*   **Convergence:** Unregularized systems may fail to converge within a reasonable iteration count (e.g., $T_{max}=300$) due to poor conditioning [S1, unofficial].
*   **Degenerate Input:** If a vertex is observed from only one direction, all non-DC bands are weakly supported and will be strongly suppressed, leaving only the DC color [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_adaptive_weights(sh_coeffs, viewing_directions, support_threshold):
    """
    sh_coeffs: List of lists, shape (N, (L+1)^2), N vertices, SH coefficients flattened.
    viewing_directions: List of lists, viewing_directions[i] contains directions for vertex i.
    support_threshold: Scalar threshold for the support criterion (Eq. 25 in [S1, unofficial]).
    
    Returns:
    reg_weights: List of lists, shape (N, (L+1)^2), diagonal regularization weights for LLS.
    """
    N = len(sh_coeffs)
    num_coeffs = len(sh_coeffs[0])
    L = int((num_coeffs)**0.5) - 1
    reg_weights = [[0.0] * num_coeffs for _ in range(N)]
    
    for i in range(N):
        directions = viewing_directions[i]
        idx = 0
        for l in range(L + 1):
            # Assign the same weight to all m in band l
            weight = 0.0
            if l == 0:
                # DC component always preserved with weak regularization [G]
                weight = 1e-6
            else:
                # Eq. 25 determines support; exact formula not in sources [S1, unofficial]
                # Standard implementation checks if view count or angular spread meets threshold [G]
                is_supported = len(directions) >= support_threshold
                weight = 1e-6 if is_supported else 1.0
                
            # Fill weights for all m in this band
            for m in range(-l, l + 1):
                reg_weights[i][idx] = weight
                idx += 1
                
    return reg_weights
```

## Subtopics

### First-order Spherical Harmonics Distillation
Distills SH coefficients into a simpler representation. Choose when computational efficiency is prioritized over high-fidelity view-dependent effects. [First-order Spherical Harmonics Distillation](9467-first-order-spherical-harmonics-distillation.md)

### Explicit Camera Jacobian Derivation
Provides analytical gradients for camera parameters. Choose when optimizing camera poses alongside geometry. [Explicit Camera Jacobian Derivation](10077-explicit-camera-jacobian-derivation.md)

### Efficient Multi-View Training for 3D Gaussian Splatting
Optimizes training speed for large datasets. Choose when training time is a bottleneck. [Efficient Multi-View Training for 3D Gaussian Splatting](13982-efficient-multi-view-training-for-3d-gaussian-splatting.md)

### Spherical Harmonics Vector Quantization
Reduces memory usage by quantizing SH coefficients. Choose when memory is constrained. [Spherical Harmonics Vector Quantization](14181-spherical-harmonics-vector-quantization.md)

### Closed-Form Scene Appearance Estimation
Solves for appearance in closed form. Choose when iterative optimization is too slow or unstable. [Closed-Form Scene Appearance Estimation](16750-closed-form-scene-appearance-estimation.md)

### Geometry-Guided Appearance Modeling
Uses geometry to inform appearance. Choose when geometry and appearance are coupled. [Geometry-Guided Appearance Modeling](20876-geometry-guided-appearance-modeling.md)

## Operating characteristics
*   **Time Complexity:** The regularization step adds minimal overhead to the LLS solving process [S1, unofficial]. The global LLS solution remains efficient, with solving time growing with the number of observations, consistent with the complexity of the LLS solver [S1, unofficial].
*   **Memory Complexity:** No additional memory is required beyond the SH coefficients and viewing direction metadata [G].
*   **Measured Performance:** On the C3VD scene with $K=7$ views and $L=3$, adaptive regularization improves test-view PSNR from 33.66 to 34.69 compared to baselines [S1, unofficial].
*   **Convergence:** With regularization, the PCG residual decreases rapidly [S1, unofficial]. Without it, the system fails to converge within $T_{max}=300$ iterations, demonstrating improved conditioning [S1, unofficial].
*   **Strengths:** Improves generalization to unseen viewpoints, stabilizes optimization under sparse views, and reduces noisy colors [S1, unofficial].
*   **Limitations:** Requires knowledge of viewing directions for each vertex [S1, unofficial]. Performance may vary with the choice of support threshold [G].
*   **When to Use:** Use when training data is sparse or unevenly distributed, and when standard SH optimization leads to overfitting or convergence issues [S1, unofficial].
*   **When Not to Use:** Use with caution when views are dense and uniformly distributed, as the regularization may unnecessarily suppress valid high-frequency details [G].

## Background
Adaptive SH Regularization was introduced in the context of CF-Splat (Closed-Form Triangle Splatting with Mesh Priors) to address the challenges of appearance estimation under sparse and uneven observations [S1, unofficial]. It builds on the standard 3D Gaussian Splatting representation but modifies the SH optimization process to be aware of directional support [G]. The method is part of a broader effort to improve the robustness and fidelity of differentiable rendering methods in challenging acquisition scenarios [G].

## Sources
[S1] CF-Splat: Closed-Form Triangle Splatting with Mesh Priors, https://arxiv.org/abs/2610.22108, fetched 2026-10-29 (unofficial)
