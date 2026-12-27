# Normal Loss Gradient Computation
Also called: Gradient Backpropagation for Normal Loss, Normal Loss Gradient

## Overview
This method computes the gradients of the Normal Supervision Loss with respect to the underlying 3D scene parameters (specifically 3D point positions and depth values) to enable geometric consistency during radiance-field optimization [S1, unofficial]. It solves the problem of propagating error signals from a target normal map back through a differentiable normal estimation pipeline [S1, unofficial]. It is distinguished from sibling methods like [Normal and Depth Consistency Loss](23224-normal-and-depth-consistency-loss.md) by its explicit handling of normal fusion, orientation flipping, and finite-difference-based Jacobian propagation through 3D point neighborhoods [S1, unofficial].

## How it works
The backward pass initiates from the gradient of the loss with respect to the predicted normal and propagates through normalization, orientation correction, normal fusion, finite-difference cross products, and finally to 3D point coordinates [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   $\tilde{\mathbf{N}}(u, v)$: The predicted, normalized normal vector at pixel $(u, v)$ [S1, unofficial].
    *   $\tilde{\mathbf{N}}_{\text{target}}(u, v)$: The target normal vector at pixel $(u, v)$ [S1, unofficial].
    *   $\mathbf{n}_{\text{fused}}$: The unnormalized fused normal vector [S1, unofficial].
    *   $\mathbf{n}_1, \mathbf{n}_2$: The constituent normal vectors used in fusion [S1, unofficial].
    *   $\lambda$: The fusion weight for $\mathbf{n}_1$ [S1, unofficial].
    *   $\mathbf{P}_{\text{world}}^{\text{nx}}$: The set of 3D world coordinates for the neighborhood points used to compute normals [S1, unofficial].
    *   $\text{STEP}_X$: The spatial step size (in pixels) for the finite difference window [S1, unofficial].
    *   $\mathbf{R}_{\text{cam}}^{\text{world}}$: The rotation matrix from camera to world coordinates [S1, unofficial].
    *   $c_x, c_y, f_x, f_y$: Camera intrinsic parameters (principal point and focal lengths) [S1, unofficial].
    *   $\tilde{\mathbf{D}}(u, v)$: The predicted depth value at pixel $(u, v)$ [S1, unofficial].
    *   `is_flipped`: A boolean indicating if the normal was flipped in the forward pass to face the viewer [S1, unofficial].
*   **Outputs:**
    *   $\frac{\partial \mathcal{L}_{\text{normal}}}{\partial \mathbf{P}_{\text{world}}}$: The accumulated gradients with respect to the 3D world points [S1, unofficial].
    *   $\frac{\partial \mathcal{L}_{\text{normal}}}{\partial \tilde{\mathbf{D}}(u, v)}$: The gradient with respect to the depth value (derived from point gradients) [S1, unofficial].

### Data Structures
*   **Gradients:** Accumulated in a structure matching the layout of $\mathbf{P}_{\text{world}}$ (e.g., a tensor of shape $[N, 3]$ for $N$ points, or a sparse structure if points are sparse) [G]. Each entry stores a 3D vector gradient [G].
*   **Normals:** 3D vectors ($\mathbb{R}^3$) [S1, unofficial].
*   **Matrices:** $3 \times 3$ Identity matrix $\mathbf{I}$, $3 \times 3$ Jacobian matrices for normalization [S1, unofficial].

### Numbered Steps

1.  **Compute Loss Gradient Seed:**
    Calculate the gradient of the loss with respect to the predicted normalized normal $\tilde{\mathbf{N}}(u, v)$ [S1, unofficial].
    $$
    \frac{\partial \mathcal{L}_{\text{normal}}}{\partial \tilde{\mathbf{N}}(u, v)} = -\frac{1}{|\Omega|} \tilde{\mathbf{N}}_{\text{target}}(u, v) \quad (31)
    $$
    where $|\Omega|$ is the total number of valid pixels in the batch or image [S1, unofficial].

2.  **Handle View-facing Orientation Flip:**
    If the normal was flipped in the forward pass to ensure it faces the viewer, flip the sign of the incoming gradient [S1, unofficial].
    $$
    \frac{\partial \mathcal{L}_{\text{normal}}}{\partial \mathbf{n}_{\text{fused}}^{(\text{orient})}} = \begin{cases} -\frac{\partial \mathcal{L}_{\text{normal}}}{\partial \tilde{\mathbf{N}}(u, v)}, & \text{if flipped} \\ \frac{\partial \mathcal{L}_{\text{normal}}}{\partial \tilde{\mathbf{N}}(u, v)}, & \text{otherwise} \end{cases} \quad (32)
    $$
    Let $\mathbf{g}_{\text{orient}}$ denote this result [S1, unofficial].

3.  **Backpropagate through Normalization:**
    Compute the gradient with respect to the unnormalized fused normal $\mathbf{n}_{\text{fused}}$ from $\mathbf{n}_{\text{fused}}^{(\text{orient})}$ [S1, unofficial]. The relationship is $\tilde{\mathbf{N}} = \mathbf{n}_{\text{fused}} / \|\mathbf{n}_{\text{fused}}\|$ [S1, unofficial].
    $$
    \frac{\partial \mathbf{n}_{\text{fused}}^{(\text{orient})}}{\partial \mathbf{n}_{\text{fused}}} = \frac{\left( \mathbf{I} - \tilde{\mathbf{N}}(u, v) \tilde{\mathbf{N}}(u, v)^{\top} \right)}{\|\mathbf{n}_{\text{fused}}\|} \quad (33)
    $$
    The gradient w.r.t $\mathbf{n}_{\text{fused}}$ is computed by matrix-vector multiplication: $\mathbf{g}_{\text{fused}} = \frac{\partial \mathbf{n}_{\text{fused}}^{(\text{orient})}}{\partial \mathbf{n}_{\text{fused}}} \mathbf{g}_{\text{orient}}$ [S1, unofficial].

4.  **Distribute Gradient to Constituent Normals (Normal Fusion):**
    The fused normal is $\mathbf{n}_{\text{fused}} = \lambda\mathbf{n}_1 + (1 - \lambda)\mathbf{n}_2$ [S1, unofficial]. Distribute $\mathbf{g}_{\text{fused}}$ to $\mathbf{n}_1$ and $\mathbf{n}_2$ [S1, unofficial]. If the dot product $\mathbf{n}_1 \cdot \mathbf{n}_2 < 0$ (inconsistent directions in forward pass), flip the sign of the gradient for $\mathbf{n}_2$ [S1, unofficial].
    $$
    \frac{\partial \mathbf{n}_{\text{fused}}}{\partial \mathbf{n}_1} = \lambda, \quad \frac{\partial \mathbf{n}_{\text{fused}}}{\partial \mathbf{n}_2} = (1 - \lambda) \cdot \text{sign}(\mathbf{n}_1 \cdot \mathbf{n}_2) \quad (34)
    $$
    $$
    \mathbf{g}_1 = \lambda \mathbf{g}_{\text{fused}}, \quad \mathbf{g}_2 = (1 - \lambda) \cdot \text{sign}(\mathbf{n}_1 \cdot \mathbf{n}_2) \mathbf{g}_{\text{fused}} \quad (34)
    $$

5.  **Compute Gradients w.r.t. Finite Difference Vectors:**
    For each normal estimate $\mathbf{n}_X$ (where $X \in \{1, 2\}$), compute the vectors $\mathbf{v}_x^{\mathbf{n}_X}$ and $\mathbf{v}_y^{\mathbf{n}_X}$ derived from finite differences of 3D points [S1, unofficial].
    $$
    \mathbf{v}_x^{\mathbf{n}_X} = \mathbf{P}_{\text{world}}^{\text{nx}}(u + \text{STEP}_X, v) - \mathbf{P}_{\text{world}}^{\text{nx}}(u - \text{STEP}_X, v)
    $$
    $$
    \mathbf{v}_y^{\mathbf{n}_X} = \mathbf{P}_{\text{world}}^{\text{nx}}(u, v + \text{STEP}_X) - \mathbf{P}_{\text{world}}^{\text{nx}}(u, v - \text{STEP}_X)
    $$
    The normal is $\mathbf{n}_X = \mathbf{v}_x^{\mathbf{n}_X} \times \mathbf{v}_y^{\mathbf{n}_X}$ [S1, unofficial]. The gradients of $\mathbf{n}_X$ w.r.t. these vectors are given by the source as:
    $$
    \frac{\partial \mathbf{n}_X}{\partial \mathbf{v}_x^{\mathbf{n}_X}} = \mathbf{v}_y^{\mathbf{n}_X}, \quad \frac{\partial \mathbf{n}_X}{\partial \mathbf{v}_y^{\mathbf{n}_X}} = \mathbf{v}_x^{\mathbf{n}_X} \quad (35)
    $$
    To apply the chain rule correctly for vector gradients, the upstream gradient $\mathbf{g}_X$ scales the accumulation via cross products: $\mathbf{g}_{v_x} = \mathbf{v}_y^{\mathbf{n}_X} \times \mathbf{g}_X$ and $\mathbf{g}_{v_y} = \mathbf{g}_X \times \mathbf{v}_x^{\mathbf{n}_X}$ [G].

6.  **Distribute Normal Gradients to 3D Points:**
    Accumulate gradients into the 3D points $\mathbf{P}_{\text{world}}^{\text{nx}}$ in the neighborhood [S1, unofficial]. For $\mathbf{n}_X$ with gradient $\mathbf{g}_X$, the source specifies the following atomic accumulations:
    $$
    \frac{\partial \mathbf{n}_X}{\partial \mathbf{P}_{\text{world}}^{\text{nx}}(u + \text{STEP}_{-X}, v)} \mathrel{+}= \mathbf{v}_x^{\text{nx}}, \quad \frac{\partial \mathbf{n}_X}{\partial \mathbf{P}_{\text{world}}^{\text{nx}}(u - \text{STEP}_{-X}, v)} \mathrel{-}= \mathbf{v}_x^{\text{nx}}
    $$
    $$
    \frac{\partial \mathbf{n}_X}{\partial \mathbf{P}_{\text{world}}^{\text{nx}}(u, v + \text{STEP}_{-X})} \mathrel{+}= \mathbf{v}_y^{\text{nx}}, \quad \frac{\partial \mathbf{n}_X}{\partial \mathbf{P}_{\text{world}}^{\text{nx}}(u, v - \text{STEP}_{-X})} \mathrel{-}= \mathbf{v}_y^{\text{nx}}
    $$
    In implementation, these directions are scaled by the dot product of the incoming normal gradient and the orthogonal vector, or equivalently computed via the cross-product chain rule $\mathbf{g}_{v_x}$ and $\mathbf{g}_{v_y}$ [G]. The process is repeated for both $\mathbf{n}_1$ and $\mathbf{n}_2$ and accumulated atomically [S1, unofficial].

7.  **Compute Gradients w.r.t. Depth:**
    Propagate gradients from 3D points to depth $\tilde{\mathbf{D}}(u, v)$ using the Jacobian of the backprojection chain $\mathbf{P}_{\text{world}} = \mathbf{R}_{\text{cam}}^{\text{world}} \mathbf{P}_{\text{cam}}(\tilde{\mathbf{D}}(u, v))$ [S1, unofficial].
    $$
    \frac{\partial \mathbf{P}_{\text{world}}}{\partial \tilde{\mathbf{D}}(u, v)} = \mathbf{R}_{\text{cam}}^{\text{world}} \begin{bmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \\ 0 \end{bmatrix} \quad (37)
    $$
    The source displays a 4D vector with a trailing zero; standard backprojection uses a 3D vector $\begin{bmatrix} (u - c_x)/f_x \\ (v - c_y)/f_y \\ 1 \end{bmatrix}$ multiplied by the $3 \times 3$ rotation matrix [G]. The depth gradient is computed as $\frac{\partial \mathcal{L}}{\partial \tilde{\mathbf{D}}(u, v)} = \sum_{\text{spatial}} \frac{\partial \mathcal{L}}{\partial \mathbf{P}_{\text{world}}} \cdot \frac{\partial \mathbf{P}_{\text{world}}}{\partial \tilde{\mathbf{D}}(u, v)}$ [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_normal_loss_gradients(
    g_N_target, # Gradient of loss w.r.t. target normal, shape (H, W, 3)
    N_pred,     # Predicted normalized normal, shape (H, W, 3)
    n_fused,    # Unnormalized fused normal, shape (H, W, 3)
    n1,         # Constituent normal 1, shape (H, W, 3)
    n2,         # Constituent normal 2, shape (H, W, 3)
    lambda_w,   # Fusion weight lambda
    is_flipped, # Boolean mask (H, W)
    P_world,    # 3D points, shape (H, W, 3)
    STEP,       # Integer step size
    R_cam_world,# Rotation matrix (3, 3)
    cx, cy, fx, fy # Camera intrinsics
):
    """
    Computes gradients w.r.t. P_world and depth following the UniGS normal loss backpropagation.
    Returns:
        dP_world: Gradient w.r.t. 3D points, shape (H, W, 3)
        dDepth: Gradient w.r.t. depth, shape (H, W)
    """
    H, W, _ = N_pred.shape
    dP_world = np.zeros_like(P_world)
    
    # 1. Seed Gradient: dL/dN_pred = -1/|Omega| * N_target
    g_N = g_N_target 
    
    # 2. Orientation Flip: negate if flipped
    g_orient = np.where(is_flipped[:, :, np.newaxis], -g_N, g_N)
    
    # 3. Normalization Backprop: dN/dn_fused = (I - N N^T) / ||n_fused||
    norm_n_fused = np.linalg.norm(n_fused, axis=-1, keepdims=True)
    norm_n_fused = np.maximum(norm_n_fused, 1e-8)
    N_outer = np.einsum('...i,...j->...ij', N_pred, N_pred)
    I_3 = np.eye(3)
    projector = (I_3 - N_outer) / norm_n_fused[:, :, np.newaxis]
    g_fused = np.einsum('...ij,...j->...i', projector, g_orient)
    
    # 4. Normal Fusion: n_fused = lambda * n1 + (1-lambda) * n2
    dot_n1_n2 = np.sum(n1 * n2, axis=-1)
    sign_flip = np.where(dot_n1_n2 < 0, -1.0, 1.0)
    g_n1 = lambda_w * g_fused
    g_n2 = (1.0 - lambda_w) * sign_flip[:, :, np.newaxis] * g_fused
    
    # 5 & 6. Finite Differences to 3D Points
    for g_nX in [g_n1, g_n2]:
        # Compute v_x and v_y from finite differences
        # v_x = P(u+STEP, v) - P(u-STEP, v)
        # v_y = P(u, v+STEP) - P(u, v-STEP)
        u_plus = np.clip(np.arange(W) + STEP, 0, W-1)
        u_minus = np.clip(np.arange(W) - STEP, 0, W-1)
        v_plus = np.clip(np.arange(H) + STEP, 0, H-1)
        v_minus = np.clip(np.arange(H) - STEP, 0, H-1)
        
        P_u_plus = P_world[:, u_plus, :]
        P_u_minus = P_world[:, u_minus, :]
        P_v_plus = P_world[v_plus, :, :]
        P_v_minus = P_world[v_minus, :, :]
        
        v_x = P_u_plus - P_u_minus
        v_y = P_v_plus - P_v_minus
        
        # Chain rule for cross product n = v_x x v_y
        g_vx = np.cross(v_y, g_nX)
        g_vy = np.cross(g_nX, v_x)
        
        # Accumulate to points
        np.add.at(dP_world, (slice(None), u_plus, slice(None)), g_vx)
        np.subtract.at(dP_world, (slice(None), u_minus, slice(None)), g_vx)
        np.add.at(dP_world, (v_plus, slice(None), slice(None)), g_vy)
        np.subtract.at(dP_world, (v_minus, slice(None), slice(None)), g_vy)

    # 7. Depth Gradient: dP_world / dDepth
    u, v = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
    vec_cam = np.stack([
        (u - cx) / fx,
        (v - cy) / fy,
        np.ones_like(u)
    ], axis=-1)
    J = np.einsum('ij,hwj->hwi', R_cam_world, vec_cam)
    dDepth = np.sum(dP_world * J, axis=-1)
    
    return dP_world, dDepth
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides precise geometric gradients by explicitly modeling the normal estimation pipeline (fusion, normalization, finite differences) [S1, unofficial].
*   **Limitations:** Computationally heavier than simple MSE losses due to the chain of derivatives [G]. Sensitive to the choice of STEP size and neighborhood consistency [G].
*   **When to use:** When optimizing 3D point positions or depth maps using normal supervision from monocular priors [S1, unofficial].
*   **When not to use:** When computational resources are extremely limited or when normal consistency is not a primary goal [G].

## Background
The method originates from **UniGS: Unified Geometry-Aware Gaussian Splatting for Multimodal Rendering** [S1, unofficial], published in 2025. It addresses the need for geometric consistency in Gaussian Splatting by differentiating through a normal estimation module that fuses multiple normal estimates and handles orientation flips [S1, unofficial].

## Sources
[S1] UniGS: Unified Geometry-Aware Gaussian Splatting for Multimodal Rendering, https://doi.org/10.48550/arxiv.2510.12174, fetched 2026-11-03 (unofficial)
