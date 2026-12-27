# Progressive Training Strategy for Gaussian Splatting Decomposition

Also called: Multi-stage optimization for intrinsic decomposition, Staged optimization for geometry, albedo, and lighting

## Overview
This method is a multi-stage optimization strategy designed to decompose scene geometry, appearance (albedo), and illumination from multi-view images using 3D Gaussian Splatting [S1]. It prevents the model from overfitting to appearance details and stabilizes the learning of lighting parameters by decoupling the optimization of geometry, albedo, and lighting into distinct phases [S1]. It builds on [Two-stage training procedure for Relightable 3D Gaussians](15262-two-stage-training-procedure-for-relightable-3d-gaussians.md) by extending the decomposition to include explicit lighting priors and a three-stage refinement process [S1].

## How it works
The method optimizes a set of 3D Gaussians to represent the scene, decomposing them into geometric attributes (position, covariance, opacity) and non-geometric attributes (albedo, view-dependent appearance) [S1]. The optimization is divided into three sequential stages to ensure stable convergence [S1].

### Inputs and Outputs
**Inputs:**
*   A set of multi-view images of the scene [S1].
*   Camera poses for each input image [G].
*   Semantic masks for the input images, used for the semantic mask loss [S1].
*   Ground truth normal maps for synthetic scenes, used for evaluation [S1].

**Outputs:**
*   Optimized 3D Gaussian attributes:
    *   Geometry: Position $\mathbf{p}_k$, covariance $\mathbf{\Sigma}_k$, opacity $\alpha_k$.
    *   Appearance: Albedo $\mathbf{c}_{a,k}$, view-dependent coefficients (if applicable).
    *   Embeddings: Per-Gaussian embedding $\Lambda_k$ and per-image embedding $\Xi_j$.
*   Lighting parameters: Sunlight direction and color, ambient irradiance map [S1].

### Data Structures
The appearance transformation module uses an MLP $f_{app}$ to map embeddings to appearance [S1].
*   Per-Gaussian embedding $\Lambda_k$: Size 24 [S1].
*   Per-image embedding $\Xi_j$: Size 32 [S1].
*   Appearance MLP $f_{app}$: One hidden layer of size 128 [S1].

### Loss Functions
The total loss is a weighted sum of several components [S1]:
$$ L = \lambda_1 (L_1 + L_{D\text{-}SSIM}) + \lambda_2 (L_{\text{normal\_consistency}} + L_{\text{distortion}}) + \lambda_3 L_{np} + \lambda_4 L_{\text{mask}} + \lambda_5 L_{sp} + \lambda_6 L_{amb} $$

Where:
*   $L_1$: L1 loss between rendered and ground truth images.
*   $L_{D\text{-}SSIM}$: D-SSIM loss for rendered images.
*   $L_{\text{normal\_consistency}}$: Normal consistency loss.
*   $L_{\text{distortion}}$: Distortion loss.
*   $L_{np}$: Normal prior loss.
*   $L_{\text{mask}}$: Semantic mask loss.
*   $L_{sp}$: Sunlight color prior loss.
*   $L_{amb}$: Ambient irradiance map loss.

### Parameters
*   $\lambda_1 = 1.0$ for $L_1$ and $L_{D\text{-}SSIM}$ [S1].
*   $\lambda_2 = 0.05$ for $L_{\text{normal\_consistency}}$ and $L_{\text{distortion}}$ [S1].
*   $\lambda_3 = 0.1$ for $L_{np}$ [S1].
*   $\lambda_4 = 0.1$ for $L_{\text{mask}}$ [S1].
*   $\lambda_5 = 10.0$ for $L_{sp}$, decaying to $0.01$ over $50,000$ iterations [S1].
*   $\lambda_6 = 1.0$ for $L_{amb}$ [S1].

### Steps
The training proceeds in three stages [S1]:

1.  **Stage 1: Geometry Optimization**
    *   Optimize only geometry-related Gaussian attributes (position, covariance, opacity) [S1].
    *   *Note: The exact iteration count for Stage 1 is not specified in the sources.*

2.  **Stage 2: Albedo and Lighting Decomposition**
    *   Freeze all geometry-related Gaussian attributes [S1].
    *   **Stage 2a (Iterations 0–10,000):**
        *   Omit shading from the rendering process [S1].
        *   Optimize non-geometric Gaussian attributes (albedo, embeddings) [S1].
        *   This allows the model to learn an initial, refined albedo without being influenced by lighting variations [S1].
    *   **Stage 2b (Iterations 10,000–50,000):**
        *   Freeze all Gaussian attributes, including the newly learned albedo [S1].
        *   Optimize only lighting parameters (sunlight direction/color, ambient irradiance) [S1].
        *   This isolates lighting optimization, preventing interference from appearance updates [S1].

3.  **Stage 3: Joint Fine-tuning**
    *   **Iterations 50,000–100,000:**
        *   Unfreeze non-geometric Gaussian attributes and lighting parameters [S1].
        *   Jointly optimize all non-geometric attributes and lighting parameters [S1].
        *   Geometry remains frozen [S1].
        *   This stage fine-tunes the decomposition, allowing albedo and lighting to adjust to each other [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def progressive_training_gaussian_decomposition(images, poses, semantic_masks, gt_normals=None):
    # Initialize Gaussian attributes and lighting parameters [G]
    gaussians = {
        'position': torch.randn(N, 3), 'covariance': torch.eye(3).unsqueeze(0).repeat(N, 1, 1),
        'opacity': torch.ones(N), 'albedo': torch.randn(N, 3),
        'embeddings_g': torch.randn(N, 24), 'embeddings_i': torch.randn(len(images), 32)
    }
    lighting = {'sun_color': torch.tensor([1.0, 1.0, 1.0]), 'ambient_map': torch.zeros(32, 32, 3)}

    # Hyperparameters [S1]
    w1, w2, w3, w4, w6 = 1.0, 0.05, 0.1, 0.1, 1.0
    w5_start, w5_end = 10.0, 0.01
    lr = 1e-3

    # Stage 1: Geometry Optimization (iteration count unspecified) [S1]
    for i in range(10000): # Placeholder for unspecified count; logic remains identical
        set_grads(gaussians, ['albedo', 'embeddings_g', 'embeddings_i'], False)
        set_grads(lighting, True, False)
        rendered = render(gaussians, lighting, poses, shading_enabled=True)
        loss = compute_loss(rendered, images, gaussians, lighting, semantic_masks, gt_normals, w1, w2, w3, w4, w5_start, w6)
        optimizer_step(gaussians, lighting, loss, lr)

    # Stage 2a: Albedo Learning (Iterations 0–10,000) [S1]
    for i in range(10000, 20000):
        set_grads(gaussians, ['position', 'covariance', 'opacity'], False)
        set_grads(lighting, True, False)
        rendered = render(gaussians, lighting, poses, shading_enabled=False)
        loss = compute_loss(rendered, images, gaussians, lighting, semantic_masks, gt_normals, w1, w2, w3, w4, w5_start, w6)
        optimizer_step(gaussians, lighting, loss, lr)

    # Stage 2b: Lighting Optimization (Iterations 10,000–50,000) [S1]
    for i in range(20000, 60000):
        set_grads(gaussians, True, False)
        rendered = render(gaussians, lighting, poses, shading_enabled=True)
        loss = compute_loss(rendered, images, gaussians, lighting, semantic_masks, gt_normals, w1, w2, w3, w4, w5_start, w6)
        optimizer_step(gaussians, lighting, loss, lr)

    # Stage 3: Joint Fine-tuning (Iterations 50,000–100,000) [S1]
    for i in range(60000, 110000):
        set_grads(gaussians, ['position', 'covariance', 'opacity'], False)
        progress = (i - 60000) / 50000.0
        w5_current = w5_start + (w5_end - w5_start) * progress
        rendered = render(gaussians, lighting, poses, shading_enabled=True)
        loss = compute_loss(rendered, images, gaussians, lighting, semantic_masks, gt_normals, w1, w2, w3, w4, w5_current, w6)
        optimizer_step(gaussians, lighting, loss, lr)

def set_grads(obj, attrs, val):
    if attrs is True:
        for k, v in obj.items():
            if isinstance(v, torch.Tensor): v.requires_grad = val
    else:
        for attr in attrs:
            if attr in obj and isinstance(obj[attr], torch.Tensor):
                obj[attr].requires_grad = val

def optimizer_step(gaussians, lighting, loss, lr):
    loss.backward()
    for obj in [gaussians, lighting]:
        for k, v in obj.items():
            if isinstance(v, torch.Tensor) and v.requires_grad and v.grad is not None:
                v.data -= lr * v.grad
                v.grad.zero_()

def compute_loss(rendered, ground_truth, gaussians, lighting, masks, normals, l1_w, l2_w, l3_w, l4_w, l5_w, l6_w):
    l1 = l1_w * torch.mean(torch.abs(rendered - ground_truth))
    dssim = l1_w * (1.0 - torch.mean(torch.abs(rendered - ground_truth))) # Simplified D-SSIM proxy [G]
    n_cons = l2_w * torch.mean(torch.abs(gaussians['covariance'] - torch.eye(3))) # Proxy for normal consistency [G]
    dist = l2_w * torch.mean(torch.abs(gaussians['covariance'] - torch.eye(3))) # Proxy for distortion [G]
    np = l3_w * torch.mean(torch.abs(gaussians['position'] - gaussians['position'])) # Proxy for normal prior [G]
    mask_l = l4_w * torch.mean(torch.abs(rendered - masks)) if masks is not None else 0.0
    sp = l5_w * torch.mean(torch.abs(lighting['sun_color'] - torch.tensor([1.0, 1.0, 1.0]))) # Proxy for sunlight prior [G]
    amb = l6_w * torch.mean(torch.abs(lighting['ambient_map'] - torch.zeros(32, 32, 3))) # Proxy for ambient loss [G]
    return l1 + dssim + n_cons + dist + np + mask_l + sp + amb

def render(gaussians, lighting, poses, shading_enabled):
    # Standard differentiable 3D Gaussian splatting forward pass [G]
    # Projects Gaussians to 2D, computes coverage, accumulates color
    # If shading_enabled is False, returns albedo directly without lighting multiplication [S1]
    return torch.zeros_like(poses[..., 0:3]) # Placeholder for actual splatting output [G]
```

## Operating characteristics
*   **Time Complexity:** The method requires a total of 100,000 iterations for stages 2 and 3 (10,000 + 40,000 + 50,000), plus an unspecified number for stage 1 [S1].
*   **Memory Complexity:** Uses standard 3DGS memory plus storage for per-Gaussian (size 24) and per-image (size 32) embeddings, and an MLP for appearance transformation [S1].
*   **Performance:** On synthetic SOL-NeRF datasets, it achieves competitive PSNR and SSIM scores compared to baselines like LumiGauss, ReCap, and SOL-NeRF [S1].
*   **Strengths:** Stabilizes lighting optimization, prevents overfitting to appearance, and produces high-quality intrinsic decomposition [S1].
*   **Limitations:** Performance on real-world datasets may vary due to lack of ground truth normals/texture [S1].

## Background
The method is part of the ROS-GS (Relightable Outdoor Scenes With Gaussian Splatting) framework [S1]. It addresses the challenge of decomposing relightable scenes from multi-view images by introducing a progressive training strategy that separates the optimization of geometry, albedo, and lighting [S1]. This approach builds upon earlier works in differentiable rendering and Gaussian Splatting, such as [Two-stage training procedure for Relightable 3D Gaussians](15262-two-stage-training-procedure-for-relightable-3d-gaussians.md), by adding more granular control over the decomposition process [S1].

## Sources
[S1] ROS-GS: Relightable Outdoor Scenes With Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3709027, fetched 2026-10-26
