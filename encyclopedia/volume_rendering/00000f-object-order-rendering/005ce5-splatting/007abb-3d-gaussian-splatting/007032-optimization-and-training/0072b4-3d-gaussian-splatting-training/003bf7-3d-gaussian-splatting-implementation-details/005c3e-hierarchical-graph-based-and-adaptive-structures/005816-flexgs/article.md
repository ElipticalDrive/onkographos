# FlexGS

Also called: Flexible 3D Gaussian Splatting, Elastic Inference for 3DGS

## Overview
FlexGS is an elastic inference method for 3D Gaussian Splatting (3DGS) that allows a single trained model to adapt to varying computational constraints at inference time by selecting and transforming a subset of Gaussians based on a desired model size ratio, without requiring additional fine-tuning [S1]. It solves the problem that standard 3DGS models are too memory-intensive for devices with restricted resources (e.g., smartphones, VR headsets) and that previous compression methods required costly retraining or separate model generation for each target hardware configuration [S1]. Unlike post-hoc compression methods that use fixed heuristics to retain Top-K Gaussians and require separate runs for each ratio, FlexGS jointly trains a learnable module to adaptively select points based on attributes and the desired ratio during training [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A pre-trained 3DGS model consisting of $N$ Gaussians, each characterized by position $X \in \mathbb{R}^3$, scaling vector $s \in \mathbb{R}^3$, rotation quaternion $q \in \mathbb{R}^3$, opacity $\alpha \in \mathbb{R}$, and color $c$ defined by spherical harmonics coefficients $SH \in \mathbb{R}^{(d+1)}$ where $d$ is the SH degree [S1]. A target ratio $e \in (0, 1]$ representing the desired percentage of remaining Gaussians [S1].
*   **Output:** A rendered image using a subset of the original Gaussians, where selected Gaussians are transformed to compensate for missing details [S1].

**Data Structures**
The method operates on the standard 3DGS Gaussian list [S1]. For each Gaussian $i \in \{1, \dots, N\}$:
*   $X_i$: Mean position (3 floats).
*   $s_i$: Scaling vector (3 floats).
*   $q_i$: Rotation quaternion (4 floats).
*   $\alpha_i$: Opacity (1 float).
*   $SH_i$: Spherical harmonics coefficients (variable size based on degree $d$).
*   $\lambda_i$: Binary selector variable (1 bit/integer), where $\lambda_i = 1$ if selected, $0$ otherwise [S1].

**Core Formulas**
Each Gaussian is defined by mean $X$ and covariance $\Sigma$:
$$ G(X) = e^{-\frac{1}{2} X \Sigma^{-1} X}, \quad \Sigma = R S S^\top R^\top $$
where $S$ is the scaling matrix derived from $s$ and $R$ is the rotation matrix derived from $q$ [S1].

Rendering blends $N$ ordered points overlapping a pixel using color $c_i$ and opacity $\alpha_i$:
$$ C = \sum_{i \in N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where the sum is over Gaussians sorted by depth [S1].

**Algorithm Steps**
The framework consists of two modules trained jointly: a learnable Gaussian selector and a ratio-dependent Gaussian transformation field [S1].

1.  **Initialization:** Start with a fully trained 3DGS model with $N$ Gaussians [S1].
2.  **Selector Input:** For a given target ratio $e$, the selector module takes the attributes of all $N$ Gaussians and the scalar $e$ as input [S1].
3.  **Binary Selection:** The selector predicts a binary scaler $\lambda_i$ for each Gaussian $i$ [S1]. The selection must satisfy the constraint:
    $$ \sum_{i=1}^{N} \lambda_i = eN $$
    This ensures exactly $eN$ Gaussians are selected [S1]. The sources mention that due to the discrete nature of $\lambda_i$, traditional gradient descent is ineffective [S1].
4.  **Transformation:** For each selected Gaussian ($\lambda_i = 1$), the transformation field computes a displacement or adjustment to its parameters (position, scale, etc.) to compensate for the missing details caused by the reduction in Gaussian count [S1].
5.  **Rendering:** Render the scene using the transformed parameters of the selected Gaussians using the standard 3DGS splatting equation [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def flexgs_render(gaussians, target_ratio_e):
    """
    Render a scene using FlexGS elastic inference.
    
    Args:
        gaussians: List of N Gaussian objects, each with attributes 
                   X, s, q, alpha, SH.
        target_ratio_e: Float in (0, 1], the desired fraction of Gaussians to keep.
        
    Returns:
        Rendered image.
    """
    N = len(gaussians)
    target_count = int(round(target_ratio_e * N))
    
    # 1. Select Gaussians
    # The selector module predicts binary scalers lambda_i.
    # Constraint: sum(lambda_i) == target_count
    # The paper uses a learnable module with Gumbel-Softmax for differentiable selection,
    # but the exact architecture and relaxation temperature are not specified in the excerpt [S1].
    # Implementation would compute selection probabilities and apply hard rounding to satisfy the constraint.
    selected_mask = [False] * N
    # [S1] Exact selection algorithm not provided. Assume top-K or learned mask satisfying sum == target_count.
    
    # 2. Transform Selected Gaussians
    # The transformation field adjusts selected Gaussians to compensate for missing details.
    # [S1] The specific mathematical formulation of the "ratio-dependent Gaussian transformation field" is not provided in the excerpt.
    transformed_gaussians = []
    for i, g in enumerate(gaussians):
        if selected_mask[i]:
            # Apply transformation based on ratio and attributes
            # [S1] Transformation formula not provided.
            g_transformed = g  # Identity fallback for pseudocode completeness
            transformed_gaussians.append(g_transformed)
        # Gaussians not selected are discarded
        
    # 3. Render
    # Standard 3DGS rendering on the transformed subset
    # [S1] Standard 3DGS splatting pipeline is assumed.
    image = standard_3dgs_splat(transformed_gaussians)
    return image

def standard_3dgs_splat(gaussians):
    """Standard 3DGS differentiable splatting rendering pipeline."""
    # [S1] Standard 3DGS rendering assumed.
    pass
```

**Parameters**
*   $e$: Target ratio of Gaussians to retain. Typical values depend on hardware constraints, ranging from 1.0 (full quality) down to 0.01 (1% retention) [S1].
*   $N$: Total number of Gaussians in the original model [S1].

**Edge Cases and Pitfalls**
*   **Extreme Compression:** Fixed heuristic selection rules may fail to generalize in extreme cases, such as when selecting only 1% of Gaussians, because importance scores must be frequently re-computed as Gaussian attributes evolve during training [S1]. FlexGS addresses this by learning the selection dynamically during training rather than using static heuristics [S1].
*   **Discrete Optimization:** The binary nature of selection makes gradient-based optimization difficult [S1]. The method relies on Gumbel-Softmax relaxation, which can introduce approximation errors if not tuned correctly [S1].

## Operating characteristics
*   **Time Complexity:** Inference time is proportional to the number of selected Gaussians, $eN$ [S1].
*   **Memory Complexity:** Memory usage is proportional to $eN$ Gaussians, allowing deployment on devices with limited GPU memory [S1].
*   **Performance:** Experiments on ZipNeRF, MipNeRF, and Tanks&Temples scenes demonstrate that FlexGS achieves substantial rendering performance without additional fine-tuning [S1].
*   **Strengths:** Single model supports arbitrary ratios; no retraining required for different hardware; adaptive selection based on learned importance rather than fixed heuristics [S1].
*   **Limitations:** Requires joint training of selector and transformation modules; specific implementation details of these modules are not fully detailed in the source excerpt [S1].

## Background
FlexGS was introduced by Hengyu Liu, Yuehao Wang, Chenxin Li, et al. from The Chinese University of Hong Kong, University of Texas at Austin, and Nvidia [S1]. The paper "FlexGS: Train Once, Deploy Everywhere with Many-in-One Flexible 3D Gaussian Splatting" was published in CVPR 2025 (arXiv:2506.04174v1, June 4, 2025) [S1]. It addresses the limitation of standard 3DGS, which demands significant GPU memory, limiting its use on devices with restricted computational resources [S1]. Previous approaches focused on pruning less important Gaussians but often required a fine-tuning stage and lacked adaptability for specific memory needs of different devices [S1].

## Sources
[S1] FlexGS: Train Once, Deploy Everywhere with Many-in-One Flexible 3D Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.01523, fetched 2026-10-29
