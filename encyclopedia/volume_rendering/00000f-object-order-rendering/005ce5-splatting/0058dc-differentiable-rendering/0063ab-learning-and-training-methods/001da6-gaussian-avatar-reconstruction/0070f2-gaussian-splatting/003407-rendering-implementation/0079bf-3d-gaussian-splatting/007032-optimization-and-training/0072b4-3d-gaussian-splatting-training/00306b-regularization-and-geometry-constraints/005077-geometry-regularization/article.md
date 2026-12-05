# Geometry Regularization

Also called: Gaussian Flattening, Normal Consistency and Flattening

## Overview
Geometry regularization improves the geometric fidelity and smoothness of 3D Gaussian Splatting reconstructions by constraining the shape of the Gaussian covariance matrices, distinct from depth supervision which only constrains the location of the surface [S1, unofficial][S2, unofficial]. It addresses artifacts such as "floaters" and noisy geometry by enforcing that Gaussians align with the underlying surface structure [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Per-Gaussian scaling factors $s \in \mathbb{R}^3$, per-Gaussian rotation matrices $R$, per-Gaussian opacities, and optionally rendered depth maps and their derived normals [S1, unofficial][S2, unofficial].
*   **Outputs:** Gradient updates for Gaussian parameters (specifically scaling and rotation) to minimize geometric loss [G].

**Data Structures:**
*   **Scaling Factor ($s$):** A vector of size 3 for each Gaussian, representing the extent along the principal axes defined by the rotation [S2, unofficial].
*   **OptimizationParams:** A configuration structure containing a boolean flag `use_normal_loss` to enable this regularization [S1, unofficial].

**Steps:**
1.  **Enable Regularization:** Check if the `use_normal_loss` flag is set in the optimization parameters [S1, unofficial].
2.  **Calculate Scaling Components:** For each Gaussian, retrieve the scaling vector $s = [s_x, s_y, s_z]$ [S2, unofficial].
3.  **Identify Smallest Axis:** Determine the minimum component of the scaling vector: $s_{min} = \min(s_x, s_y, s_z)$ [S2, unofficial].
4.  **Compute Flattening Loss:** Calculate the loss term that drives $s_{min}$ towards zero, encouraging the Gaussian to flatten into a 2D surfel aligned with the surface [S2, unofficial].
    $$ \mathcal{L}_{flatten} = s_{min} $$
5.  **Enforce Normal Consistency (Optional/Combined):** If depth maps are available, compute normals from the rendered depth map and align them with the per-Gaussian normals derived from the rotation matrix $R$ and the flattened axis [S1, unofficial].
    $$ \mathcal{L}_{normal} = 1 - |n_{depth} \cdot n_{gaussian}| $$
6.  **Combine Losses:** Add the regularization terms to the total loss:
    $$ \mathcal{L}_{total} = \mathcal{L}_{photo} + \lambda_{flatten} \mathcal{L}_{flatten} + \lambda_{normal} \mathcal{L}_{normal} $$
    where $\lambda$ is a hyperparameter weighting the regularization strength [Parent].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_geometry_regularization(s, use_normal_loss, depth_normals=None, lambda_flatten=1.0, lambda_normal=1.0):
    """
    s: Tensor of shape (N, 3) containing per-Gaussian scaling factors.
    use_normal_loss: Boolean flag to enable normal consistency.
    depth_normals: Optional Tensor of shape (N, 3) containing normals from rendered depth maps.
    lambda_flatten, lambda_normal: Hyperparameters weighting each loss term.
    Returns: Total regularization loss and gradients for s.
    """
    # Step 2 & 3: Identify smallest scaling component
    s_min = torch.min(s, dim=1).values  # Shape (N,)
    
    # Step 4: Compute flattening loss
    loss_flatten = s_min
    
    # Step 5: Compute normal consistency loss if enabled
    loss_normal = torch.tensor(0.0, device=s.device)
    if use_normal_loss and depth_normals is not None:
        # n_gaussian is derived from the Gaussian rotation matrix R and the axis corresponding to s_min
        # For implementation, assume n_gaussian is precomputed or extracted from R
        n_gaussian = get_gaussian_normals_from_rotation(s, R) 
        # Align depth normals with Gaussian normals
        dot_product = torch.abs(torch.sum(depth_normals * n_gaussian, dim=1))
        loss_normal = 1.0 - dot_product
        
    # Step 6: Combine losses
    total_loss = loss_flatten * lambda_flatten + loss_normal * lambda_normal
    return total_loss
```

**Parameters:**
*   `use_normal_loss`: Boolean. Enables the geometry regularization pipeline [S1, unofficial].
*   $\lambda_{flatten}$: Weight for the flattening loss. Not given in the sources.
*   $\lambda_{normal}$: Weight for the normal consistency loss. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Minimizing $s_{min}$ to zero can lead to numerical instability if not regularized (e.g., adding a small epsilon) [G].
*   **Boundary Conditions:** If a Gaussian is already flat, the gradient for the smallest axis vanishes [G].
*   **Disentangling Background:** Geometry regularization helps disentangle sky/distant background from foreground geometry, reducing floaters [S1, unofficial]. (Note: The source attributes background disentangling specifically to the Sky Dome feature, not geometry regularization itself.)

## Subtopics

### Scaling Loss for Geometry Modeling
A specific implementation of geometry regularization that focuses exclusively on flattening Gaussian kernels into 3D surfels aligned with the surface [S2, unofficial]. It minimizes the smallest component of the scaling factor $s \in \mathbb{R}^3$ towards zero [S2, unofficial]. This aids in determining Gaussian normals by selecting the shortest scaled edge as the surface normal direction [S2, unofficial]. It is chosen when the primary goal is to enforce planar surface structures without necessarily using depth map supervision for normal alignment [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Adds minimal overhead per iteration, primarily involving the computation of the minimum scaling component and dot products for normal alignment [S1, unofficial][S2, unofficial].
*   **Memory Complexity:** No additional significant memory requirements beyond storing the scaling factors and normals [S1, unofficial][S2, unofficial].
*   **Strengths:** Reduces "floaters" (noisy, isolated Gaussians) and improves surface smoothness [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires careful tuning of $\lambda$ to avoid over-constraining the geometry. May not be sufficient alone for complex, non-planar structures without additional depth supervision [S2, unofficial].
*   **When to Use:** When the scene contains planar surfaces or when floaters are prevalent [G]. When depth maps are available, it can be combined with normal consistency [S1, unofficial][S2, unofficial].
*   **When Not to Use:** For highly volumetric or non-surface-like scenes where flattening is inappropriate [G].

## Background
Originated as a technique to improve the geometric quality of 3D Gaussian Splatting reconstructions [S1, unofficial][S2, unofficial]. The concept of flattening Gaussians to surfels is discussed in the context of modular frameworks like GauStudio [S2, unofficial]. The specific implementation with `use_normal_loss` in Julia-based pipelines (GaussianSplatting.jl) highlights its role in reducing floaters and improving surface alignment [S1, unofficial].

## Sources
[S1] Better Gaussian Splatting in Julia, https://pxl-th.github.io/blog/better-gs-julia/, fetched 2026-10-26 (unofficial)
[S2] GauStudio: A Modular Framework for 3D Gaussian Splatting and Beyond, https://doi.org/10.48550/arXiv.2403.19632, fetched 2026-10-30 (unofficial)
