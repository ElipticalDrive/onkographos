# Hard and Soft Depth Regularization
## Overview
Hard and Soft Depth Regularization is a geometric constraint method for 3D Gaussian Splatting that prevents detail loss and blurred appearance by decoupling the optimization of Gaussian positions and opacities from their shape parameters [S1]. It addresses the conflict where forcing anisotropic Gaussian shapes to fit smooth monocular depth estimates degrades complex color appearance [S1]. Unlike standard depth regularization that updates all parameters, this method freezes shape parameters (scale and rotation) and uses two distinct depth renders to independently update center positions ("Hard") and opacities ("Soft") [S1].

## How it works
**Inputs:**
*   Set of 3D Gaussians $\mathcal{G}$, each defined by center $\mu$, covariance $\Sigma$ (parameterized by scale $s$ and rotation quaternion $q$), opacity $\alpha$, and spherical harmonics coefficients for color [G].
*   Camera pose and intrinsics for the current training view [G].
*   Monocular depth estimate $D_{mono}$ for the current view [S1].

**Outputs:**
*   Updated Gaussian parameters: centers $\mu$ and opacities $\alpha$ [S1].
*   Gradients $\nabla_\mu \mathcal{L}_{depth}$ and $\nabla_\alpha \mathcal{L}_{depth}$ derived from the depth loss [S1].

**Data Structures:**
*   Gaussian attributes are stored in contiguous arrays or structures of arrays (SoA) for efficient GPU access:
    *   `centers`: $N \times 3$ float32 tensor.
    *   `scales`: $N \times 3$ float32 tensor.
    *   `rotations`: $N \times 4$ float32 tensor (quaternions).
    *   `opacities`: $N \times 1$ float32 tensor (sigmoid output).
    *   `colors`: $N \times C$ float32 tensor (SH coefficients) [G].

**Steps:**

1.  **Freeze Shape Parameters:**
    During the depth regularization step, the gradients for scale $s$ and rotation $q$ are explicitly zeroed out or excluded from the optimizer's update step to ensure the geometric shape of the primitives remains fixed [S1].

2.  **Render First Depth Map (Hard Depth):**
    Render a depth map $D_{hard}$ from the current Gaussian state [S1]. This depth map is used to compute gradients that update only the center positions $\mu$ [S1].

3.  **Render Second Depth Map (Soft Depth):**
    Render a second depth map $D_{soft}$ from the current Gaussian state [S1]. This depth map is used to compute gradients that update only the opacities $\alpha$ [S1].

4.  **Compute Depth Loss:**
    Calculate the loss $\mathcal{L}_{depth}$ between the rendered depth maps and the monocular depth estimate $D_{mono}$ [S1]. Common choices include scale-invariant log depth loss or L1 loss [S1].
    $$ \mathcal{L}_{depth} = \mathcal{L}(D_{rendered}, D_{mono}) $$

5.  **Compute Gradients:**
    Compute gradients of $\mathcal{L}_{depth}$ with respect to the rendered depth, then backpropagate through the rendering equation to obtain gradients with respect to Gaussian parameters [G]. Extract $\nabla_\mu \mathcal{L}_{depth}$ from the first render pass and $\nabla_\alpha \mathcal{L}_{depth}$ from the second render pass [S1].

6.  **Update Parameters:**
    Apply the gradients independently to balance coarse depth fitting with fine color appearance [S1]:
    *   Update centers: $\mu \leftarrow \mu - \eta \cdot \nabla_\mu \mathcal{L}_{depth}$ [S1].
    *   Update opacities: $\alpha \leftarrow \alpha - \eta \cdot \nabla_\alpha \mathcal{L}_{depth}$ [S1].
    *   Do not update $s$ or $q$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hard_and_soft_depth_regularization(gaussians, camera, mono_depth, lr):
    """
    Performs one step of Hard and Soft Depth Regularization.
    """
    # Step 1: Freeze shape parameters by detaching them from the computation graph [G].
    centers = gaussians.centers.clone().requires_grad_(True)
    opacities = gaussians.opacities.clone().requires_grad_(True)
    scales = gaussians.scales.detach()
    rotations = gaussians.rotations.detach()
    colors = gaussians.colors

    # Step 2: Render Hard Depth Map (gradient isolation for centers) [G].
    depth_hard = standard_differentiable_rasterization_depth(centers, opacities, scales, rotations, colors, camera)
    loss_hard = scale_invariant_log_loss(depth_hard, mono_depth)
    loss_hard.backward()
    grad_centers = centers.grad.clone()
    centers.grad.zero_()
    opacities.grad = None

    # Step 3: Render Soft Depth Map (gradient isolation for opacities) [G].
    depth_soft = standard_differentiable_rasterization_depth(centers, opacities, scales, rotations, colors, camera)
    loss_soft = scale_invariant_log_loss(depth_soft, mono_depth)
    loss_soft.backward()
    grad_opacities = opacities.grad.clone()
    opacities.grad.zero_()
    centers.grad = None

    # Step 6: Update parameters independently [S1].
    gaussians.centers -= lr * grad_centers
    gaussians.opacities -= lr * grad_opacities
    return gaussians

def standard_differentiable_rasterization_depth(centers, opacities, scales, rotations, colors, camera):
    # Standard front-to-back alpha-blending depth rasterization kernel [G].
    # Projects Gaussians, sorts by depth, and accumulates weighted depth per pixel.
    pass # Standard rasterization step [G]

def scale_invariant_log_loss(rendered_depth, mono_depth):
    # Scale-invariant log depth loss [G].
    diff = torch.log(rendered_depth + 1e-6) - torch.log(mono_depth + 1e-6)
    return torch.mean(diff**2) - torch.mean(diff)**2
```

**Parameters:**
*   Learning rate $\eta$: Not given in the sources [G].
*   Loss function for depth: Not given in the sources, but scale-invariant losses are mentioned as common in the field [S1].

**Edge Cases and Pitfalls:**
*   **Geometry Conflict:** Applying depth regularization directly to NeRF-style MLPs or un-frozen Gaussian shapes forces the primitive geometry to conform to smooth monocular depth, which conflicts with complex color appearance and causes detail loss [S1].
*   **Noise Sensitivity:** Gaussian radiance fields are more sensitive to small depth errors than NeRFs, which may result in noisy distribution of primitives and failures in regions with complex textures [S1].
*   **Scale Invariance:** Existing scale-invariant depth losses often align depth maps to a fixed scale, which can overlook minor depth variations [S1].

## Subtopics

### [Global-Local Depth Normalization](9179-global-local-depth-normalization.md)
Global-Local Depth Normalization is a depth regularization technique for 3D Gaussian Splatting that prevents scale-invariant losses from overlooking minor depth variations, thereby improving detailed geometry reshaping in texture-rich regions. It sets itself apart from standard scale-invariant losses by combining global scale preservation with local scale amplification, addressing the issue where existing methods align depth maps to a fixed global scale and ignore small local errors. It builds on [Hard and Soft Depth Regularization](9178-hard-and-soft-depth-regularization.md) and differs from siblings [Depth Reinitialization](9233-depth-reinitialization.md), [Position Regularization](11049-position-regularization.md), and [Coherent 3D Gaussian Optimization](14045-coherent-3d-gaussian-optimization.md) by explicitly decoupling absolute scale maintenance from local error amplification during gradient computation.

### [Depth Reinitialization](9233-depth-reinitialization.md)
Depth Reinitialization is a regularization strategy that alleviates 'overlapping' and 'under-reconstruction' artifacts in 3D Gaussian Splatting by leveraging dense depth information to reorganize the spatial distribution of Gaussians. It sets itself apart from sibling methods by rejecting standard alpha-blended depth maps in favor of geometric mid-point depths to generate clean, artifact-free point clouds for reinitialization.

### [Isotropic Regularization](10092-isotropic-regularization.md)
Isotropic Regularization is a geometric constraint used in continuous SLAM-based Gaussian Splatting to prevent the formation of highly elongated Gaussian primitives along the viewing ray direction. Standard differentiable rasterization imposes no constraint on Gaussian scaling along the viewing ray, which causes artifacts and tracking instability in continuous SLAM scenarios where viewpoints are not carefully selected. The method explicitly penalizes scale anisotropy to encourage spherical primitives, distinguishing it from parent strategies that enforce depth consistency or position constraints.

### [Position Regularization](11049-position-regularization.md)
Position Regularization prevents floating artifacts and dramatic geometry shifts in 3D Gaussian Splatting by constraining Gaussian centers to remain close to a reference surface or their initial positions. It operates as a geometric prior constraint, distinct from depth-consistency methods in its parent category [9178-hard-and-soft-depth-regularization.md].

### [Coherent 3D Gaussian Optimization](14045-coherent-3d-gaussian-optimization.md)
Coherent 3D Gaussian Optimization is a regularization strategy for 3D Gaussian Splatting that enforces spatial coherence in Gaussian positions and opacities during training, specifically addressing artifacts in sparse-view novel view synthesis. It sets itself apart from standard 3DGS by replacing independent per-pixel residual updates with a learned implicit decoder that produces smooth, coherent residual fields for depth and opacity, supplemented by multiview total variation and optical flow constraints. This prevents the "semi-transparent" artifacts and detail loss common when optimizing Gaussians against sparse input views.

### [Near-Far Regularization](21604-near-far-regularization.md)
Near-Far Regularization ($R_{nf}$) is a geometric constraint applied during the optimization of 3D Gaussian Splatting to enforce robust 3D structure reconstruction by ensuring Gaussians aggregate tightly at object surfaces. It differs from sibling methods like [Depth Reinitialization](9233-depth-reinitialization.md) or [Position Regularization](11049-position-regularization.md) by explicitly minimizing the distance between the weighted depths of the nearest and farthest significant Gaussians on each ray, rather than merely moving centers or reinitializing positions. This approach complements [Hard and Soft Depth Regularization](9178-hard-and-soft-depth-regularization.md) by adding a specific penalty for spread-out Gaussian distributions along the ray depth axis.

### Geometric Regularization via Bilateral Filter
A regularization loss that enforces coherent motion by grouping Gaussians in image space using a bilateral filter approach, avoiding the dampening of independent motion caused by spatial KNN [S2]. For a training image $I$ at time $t_I$, it samples another time $t'$ and computes the 6D screw-axis representation of the transformation between $t_I$ and $t'$ for each Gaussian [S2]. The geometric loss $\mathcal{L}_{geo}$ is computed as the weighted sum of squared distances between screw-axis representations of neighboring pixels:
$$ \mathcal{L}_{\text{geo}} = \sum_{p' \in \mathcal{N}(p)} k_{c,c'} k_{d,d'} k_{p,p'} \|s_p - s_{p'}\|^2 $$
where $k_{c,c'}$ is color similarity, $k_{d,d'}$ is depth similarity, $k_{p,p'}$ is spatial distance weight, and $s_p, s_{p'}$ are screw-axis representations [S2]. Unlike standard bilateral filters, the loss is not divided by the sum of weights because the goal is comparison, not energy conservation [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Prevents detail loss and blurred appearance by avoiding the deformation of Gaussian shapes to fit smooth depth [S1]. Balances coarse depth fitting with fine color appearance [S1].
*   **Limitations:** Does not address scale-invariant loss issues directly (addressed by variants like Global-Local Depth Normalization) [S1]. Sensitive to noise in monocular depth estimates [S1].
*   **When to Use:** When monocular depth estimates are smooth and may conflict with high-frequency color details, and when preserving the original Gaussian shape is critical for visual quality [S1].

## Background
Originated in the context of optimizing sparse-view 3D Gaussian Radiance Fields, specifically addressing the limitations of existing depth regularization strategies for NeRFs when applied to Gaussian fields [S1]. The method was proposed to resolve the geometry conflict where forcing Gaussian shapes to fit smooth monocular depth results in loss of details and blurred appearance [S1]. It is cited in the paper "DNGaussian: Optimizing Sparse-View 3D Gaussian Radiance Fields with Global-Local Depth Normalization" [S1].

## Sources
[S1] DNGaussian: Optimizing Sparse-View 3D Gaussian Radiance Fields with Global-Local Depth Normalization, https://doi.org/10.1109/cvpr52733.2024.01963, fetched 2026-10-26
[S2] Adaptive Spatio‐Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion, https://doi.org/10.1111/cgf.70410, fetched 2026-10-26
