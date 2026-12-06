# Attribute-Conditioned SH Enhancement

Also called: Gaussian-aware SH offset prediction, Geometry-Conditioned Residual Module, SH Enhancement module, Static SH offset baking

## Overview
The Attribute-Conditioned SH Enhancement module recovers high-frequency visual details lost when compressing radiance into low-order Spherical Harmonics (SH), specifically first-order SH [S1][S2, unofficial]. Unlike neural view-dependent enhancement strategies that incur runtime overhead by conditioning on the viewing direction, this method predicts view-independent offsets based on intrinsic Gaussian attributes and statically bakes them into the Gaussian parameters prior to inference [S1]. This approach enables enhanced view-dependent modeling with zero additional computational cost during rendering [S1][S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of 3D Gaussians, each defined by position $\mu$, scale $s$, rotation $r$, opacity $\alpha$, and base SH coefficients $c'$ (typically first-order) [S2, unofficial]. A lightweight Multi-Layer Perceptron (MLP) $\Phi$ trained to predict residuals [S1][S2, unofficial].
*   **Output:** Updated Gaussians with baked SH coefficients $c^{out}$ that include the predicted offset $\Delta c$ [S2, unofficial].

**Data Structures**
The input to the MLP $\Phi$ is a concatenated vector of normalized intrinsic attributes for each Gaussian $i$:
1.  Normalized first-order SH coefficients $\tilde{c}'_i$ [S2, unofficial].
2.  Opacity $\alpha_i$ [S2, unofficial].
3.  Normalized scales $\hat{s}_i$ [S2, unofficial].
4.  Spatial position $\mu_i$ [S2, unofficial].
5.  Rotation quaternion $r_i$ [S2, unofficial].

**Numbered Steps**
1.  **Normalization:** Normalize the input attributes (position, scale, SH coefficients) to a standard range based on training data statistics [G]. The sources specify that normalized first-order SH $\tilde{c}'$, normalized scales $\hat{s}$, position $\mu$, opacity $\alpha$, and rotation $r$ are concatenated [S2, unofficial].
2.  **Offset Prediction:** Pass the concatenated attribute vector through the MLP $\Phi$ to predict the residual offset $\Delta c$ [S1][S2, unofficial].
3.  **Baking:** Add the predicted offset $\Delta c$ to the base SH coefficients $c'$ to obtain the enhanced coefficients $c^{out}$ [S2, unofficial].
4.  **Static Update:** Replace the Gaussian's SH coefficients with $c^{out}$ before inference [S1][S2, unofficial].

**Formulas**
For each Gaussian $i$, the residual offset $\Delta c_i$ is predicted as:
$$ \Delta c_i = \Phi([\mu_i, \hat{s}_i, r_i, \alpha_i, \tilde{c}'_i]) $$
The enhanced SH coefficients are computed by adding the offset to the base coefficients:
$$ c^{out}_i = c'_i + \Delta c_i $$
where $[\cdot]$ denotes concatenation [S2, unofficial].

**Parameters**
*   **MLP Layers:** 4 layers [S1].
*   **Hidden Units:** 128, 64, 32, 12 [S1].
*   **Activation:** ReLU [S1].
*   **Initialization:** The final linear layer of $\Phi$ is zero-initialized [S2, unofficial].

**Edge Cases and Pitfalls**
*   **Optimization Stability:** The final linear layer of $\Phi$ must be zero-initialized to ensure the model falls back to standard 3DGS at the beginning of training, allowing it to smoothly learn residuals without destabilizing the optimization [S2, unofficial].
*   **Inference Overhead:** Because $\Phi$ relies strictly on intrinsic attributes independent of the camera view, the residual $\Delta c$ is pre-computed and statically baked, avoiding the computational overhead associated with dynamic view-dependent neural networks during rendering [S1][S2, unofficial].
*   **Training Curriculum:** In implementations like Mobile-4DGS, the module is applied after an initial phase where Gaussians are optimized with full third-order SH, followed by aggregation to first-order SH via a Monte Carlo Specular Energy Aggregator [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def concatenate(*vectors):
    """Concatenate 1D arrays/lists along the last axis."""
    result = []
    for v in vectors:
        result.extend(v if isinstance(v, list) else list(v))
    return result

def add(a, b):
    """Element-wise addition of two arrays."""
    return [x + y for x, y in zip(a, b)]

def attribute_conditioned_sh_enhancement(gaussians, mlp_phi, norm_stats):
    """
    Predicts and bakes SH offsets for a set of Gaussians.
    Args:
        gaussians: List of Gaussian objects with attributes .mu, .s, .r, .alpha, .c_prime.
        mlp_phi: Trained MLP with layers [128, 64, 32, 12] and ReLU.
        norm_stats: Dictionary containing mean and std for normalization.
    Returns:
        Updated Gaussians with baked SH coefficients.
    """
    for g in gaussians:
        # [G] Normalize attributes using training-time statistics to a standard range.
        norm_scale = [(s - norm_stats['s_mean']) / norm_stats['s_std'] for s in g.s]
        norm_sh = [(c - norm_stats['sh_mean']) / norm_stats['sh_std'] for c in g.c_prime]
        
        # Concatenate normalized attributes in the order specified by the source: [mu, s_hat, r, alpha, c_hat_prime]
        input_vector = concatenate(g.mu, norm_scale, g.r, g.alpha, norm_sh)
        
        # Predict residual offset
        delta_c = mlp_phi.forward(input_vector)
        
        # Bake offset into SH coefficients
        c_out = add(g.c_prime, delta_c)
        g.c_prime = c_out
    return gaussians
```

## Subtopics

### Textured-GS
Evaluates SH basis functions against the normalized surface intersection vector rather than the global viewing vector to enable spatial variation. Choose when surface geometry drives appearance variations. Link: [Textured-GS](9436-textured-gs.md).

### Mobile-GS
Uses a neural view-dependent enhancement strategy (MLP) conditioning on viewing direction, which hinders efficiency compared to the static baking approach [S1]. Choose when dynamic view-dependent effects are prioritized over rendering speed [S1].

## Operating characteristics
*   **Time Complexity:** Zero additional computational overhead during inference, as the offset is computed once during training or initialization [S1][S2, unofficial].
*   **Memory Complexity:** Adds the parameters of the lightweight MLP $\Phi$ to the model size, which is negligible compared to the SH coefficients [S1].
*   **Performance:** On the Mip-NeRF 360 dataset, removing the SH offset ($\Delta c$) degrades PSNR from 27.02 to 26.71 while maintaining similar efficiency metrics (FPS, storage) [S1]. The method achieves competitive fidelity with lower storage costs and faster FPS on mobile hardware compared to baselines using third-order SH or neural view-dependent enhancement [S1].
*   **Strengths:** Recovers high-frequency details lost in SH compression without runtime cost and complements other compression techniques like MC-SEA [S1].
*   **Limitations:** Only captures view-independent variations and cannot model complex view-dependent effects that vary dynamically with camera position in real-time [S1].

## Background
The Attribute-Conditioned SH Enhancement module was introduced in **Flux-GS** (Du et al., 2024) as part of a method for mobile 3D Gaussian Splatting [S1]. It was later adopted in **Mobile-4DGS** (2026) for unified static-dynamic real-time mobile Gaussian Splatting [S2, unofficial]. The method addresses the trade-off between rendering efficiency and visual fidelity by replacing expensive high-order SH or dynamic neural networks with a static, attribute-conditioned residual [S1][S2, unofficial].

## Sources
[S1] Monte Carlo Energy Aggregation for Mobile 3D Gaussian Splatting, https://doi.org/10.1007/978-3-032-37167-6_17, fetched 2026-10-29
[S2] Mobile-4DGS: Unified Static-Dynamic Real-time Mobile Gaussian Splatting, https://arxiv.org/abs/2610.05289, fetched 2026-10-29 (unofficial)
