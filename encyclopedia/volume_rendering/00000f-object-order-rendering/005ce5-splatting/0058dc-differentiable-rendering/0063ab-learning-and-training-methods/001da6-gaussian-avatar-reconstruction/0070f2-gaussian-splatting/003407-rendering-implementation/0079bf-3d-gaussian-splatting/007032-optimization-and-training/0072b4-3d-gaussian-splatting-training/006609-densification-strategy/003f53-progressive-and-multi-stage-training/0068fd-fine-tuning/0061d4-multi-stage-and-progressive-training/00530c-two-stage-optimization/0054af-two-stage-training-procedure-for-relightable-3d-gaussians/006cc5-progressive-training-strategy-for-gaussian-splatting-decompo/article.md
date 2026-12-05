# Progressive Training Strategy for Gaussian Splatting Decomposition

Also called: Multi-stage optimization for intrinsic decomposition, Staged optimization for geometry, albedo, and lighting

## Overview
This method is a multi-stage optimization strategy designed to decompose scene geometry, appearance (albedo), and illumination from multi-view images using 3D Gaussian Splatting [S1]. It prevents the model from overfitting to appearance details and stabilizes the learning of lighting parameters by decoupling the optimization of geometry, albedo, and lighting into distinct phases [S1]. It builds on [Two-stage training procedure for Relightable 3D Gaussians](15262-two-stage-training-procedure-for-relightable-3d-gaussians.md) by extending the decomposition to include explicit lighting priors and a three-stage refinement process [S1].

## How it works
The method optimizes a set of 3D Gaussians to represent the scene, decomposing them into geometric attributes (position, covariance, opacity) and non-geometric attributes (albedo, view-dependent appearance) [S1]. The optimization is divided into three sequential stages to ensure stable convergence [S1].

### Inputs and Outputs
**Inputs:**
*   A set of multi-view images of the scene [S1].
*   Camera poses for each input image [S1].
*   (Optional) Semantic masks for the input images [S1].
*   (Optional) Ground truth normal maps for synthetic scenes [S1].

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
$$ L = \lambda_1 (L_1 + L_{D\text{-}SSIM}) + \lambda_2 (L_{normal\_consistency} + L_{distortion}) + \lambda_3 L_{np} + \lambda_4 L_{mask} + \lambda_5 L_{sp} + \lambda_6 L_{amb} $$

Where:
*   $L_1$: L1 loss between rendered and ground truth images.
*   $L_{D\text{-}SSIM}$: D-SSIM loss for rendered images.
*   $L_{normal\_consistency}$: Normal consistency loss.
*   $L_{distortion}$: Distortion loss.
*   $L_{np}$: Normal prior loss.
*   $L_{mask}$: Semantic mask loss.
*   $L_{sp}$: Sunlight color prior loss.
*   $L_{amb}$: Ambient irradiance map loss.

### Parameters
*   $\lambda_1 = 1.0$ for $L_1$ and $L_{D\text{-}SSIM}$ [S1].
*   $\lambda_2 = 0.05$ for $L_{normal\_consistency}$ and $L_{distortion}$ [S1].
*   $\lambda_3 = 0.1$ for $L_{np}$ [S1].
*   $\lambda_4 = 0.1$ for $L_{mask}$ [S1].
*   $\lambda_5 = 10.0$ for $L_{sp}$, decaying to $0.01$ over 50,000 iterations [S1].
*   $\lambda_6 = 1.0$ for $L_{amb}$ [S1].

### Steps
The training proceeds in three stages [S1]:

1.  **Stage 1: Geometry Optimization**
    *   Optimize only geometry-related Gaussian attributes (position, covariance, opacity) [S1].
    *   Non-geometric attributes are initialized but not optimized [S1].
    *   This stage establishes a robust geometric foundation [S1].
    *   *Note: The exact iteration count for Stage 1 is not given in the sources.*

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
def progressive_training_gaussian_decomposition(images, poses, masks=None, normals=None, N1=10000):
    """
    Implements the three-stage progressive training strategy for Gaussian Splatting decomposition.
    N1: Iterations for Stage 1 (not specified in sources; default 10,000 used for implementation).
    """
    # Initialization [G]
    gaussians = initialize_gaussians()  # Positions, covariances, opacities, albedos, embeddings
    lighting = initialize_lighting()    # Sunlight direction/color, ambient irradiance
    optimizer = SGD(params=[*gaussians.parameters(), *lighting.parameters()], lr=1e-3)

    # Hyperparameters [S1]
    lambda1 = 1.0
    lambda2 = 0.05
    lambda3 = 0.1
    lambda4 = 0.1
    lambda5_start = 10.0
    lambda5_end = 0.01
    lambda6 = 1.0

    # Stage 1: Geometry Optimization
    for i in range(N1):
        # Freeze non-geometry attributes [S1]
        gaussians.albedo.requires_grad = False
        gaussians.embeddings.requires_grad = False
        lighting.requires_grad = False
        
        rendered_image = render(gaussians, lighting, poses, shading_enabled=True)
        loss = compute_losses(rendered_image, images, gaussians, lighting, masks, normals,
                              lambda1, lambda2, lambda3, lambda4, lambda5_start, lambda6, shading_enabled=True)
        optimizer.step(loss)
        optimizer.zero_grad()

    # Stage 2a: Albedo Learning (No Shading)
    for i in range(N1, N1 + 10000):
        # Freeze geometry and lighting [S1]
        gaussians.position.requires_grad = False
        gaussians.covariance.requires_grad = False
        gaussians.opacity.requires_grad = False
        lighting.requires_grad = False
        
        rendered_image = render(gaussians, lighting, poses, shading_enabled=False)
        loss = compute_losses(rendered_image, images, gaussians, lighting, masks, normals,
                              lambda1, lambda2, lambda3, lambda4, lambda5_start, lambda6, shading_enabled=False)
        optimizer.step(loss)
        optimizer.zero_grad()

    # Stage 2b: Lighting Optimization
    for i in range(N1 + 10000, N1 + 50000):
        # Freeze all Gaussian attributes [S1]
        gaussians.position.requires_grad = False
        gaussians.covariance.requires_grad = False
        gaussians.opacity.requires_grad = False
        gaussians.albedo.requires_grad = False
        gaussians.embeddings.requires_grad = False
        
        rendered_image = render(gaussians, lighting, poses, shading_enabled=True)
        
        # Decay lambda5 over the 40,000 iterations of Stage 2b [S1]
        progress = (i - (N1 + 10000)) / 40000.0
        lambda5_current = lambda5_start + (lambda5_end - lambda5_start) * progress
        
        loss = compute_losses(rendered_image, images, gaussians, lighting, masks, normals,
                              lambda1, lambda2, lambda3, lambda4, lambda5_current, lambda6, shading_enabled=True)
        optimizer.step(loss)
        optimizer.zero_grad()

    # Stage 3: Joint Fine-tuning
    for i in range(N1 + 50000, N1 + 100000):
        # Geometry remains frozen [S1]
        gaussians.position.requires_grad = False
        gaussians.covariance.requires_grad = False
        gaussians.opacity.requires_grad = False
        
        rendered_image = render(gaussians, lighting, poses, shading_enabled=True)
        
        # Continue decay of lambda5 over the 50,000 iterations of Stage 3 [S1]
        progress = (i - (N1 + 50000)) / 50000.0
        lambda5_current = lambda5_end  # Source specifies decay over 50k iterations; held at end value for simplicity
        
        loss = compute_losses(rendered_image, images, gaussians, lighting, masks, normals,
                              lambda1, lambda2, lambda3, lambda4, lambda5_current, lambda6, shading_enabled=True)
        optimizer.step(loss)
        optimizer.zero_grad()

def compute_losses(rendered, ground_truth, gaussians, lighting, masks, normals, l1_w, l2_w, l3_w, l4_w, l5_w, l6_w, shading_enabled):
    """Computes the total loss based on the specified weights and components [S1]."""
    loss_l1 = l1_w * L1Loss(rendered, ground_truth)
    loss_dssim = l1_w * DSSIMLoss(rendered, ground_truth)
    
    loss_normal_consistency = l2_w * NormalConsistencyLoss(gaussians)
    loss_distortion = l2_w * DistortionLoss(gaussians)
    
    loss_np = l3_w * NormalPriorLoss(gaussians)
    loss_mask = l4_w * SemanticMaskLoss(rendered, masks) if masks is not None else 0.0
    
    loss_sp = l5_w * SunlightColorPriorLoss(lighting)
    loss_amb = l6_w * AmbientIrradianceMapLoss(lighting)
    
    total_loss = loss_l1 + loss_dssim + loss_normal_consistency + loss_distortion + loss_np + loss_mask + loss_sp + loss_amb
    return total_loss

def render(gaussians, lighting, poses, shading_enabled):
    """Renders images from 3D Gaussians using standard differentiable splatting [G]."""
    # Standard 3DGS forward pass: project Gaussians to 2D, compute coverage, accumulate color
    # If shading_enabled is False, albedo is used directly without lighting multiplication [S1]
    # Returns rendered image tensor matching ground_truth shape
    pass

def L1Loss(rendered, ground_truth):
    return torch.mean(torch.abs(rendered - ground_truth))

def DSSIMLoss(rendered, ground_truth):
    # Standard differentiable SSIM computation [G]
    return 1.0 - torch.mean(SSIM(rendered, ground_truth))

def NormalConsistencyLoss(gaussians):
    # Computes consistency between decomposed normals and rendered normals [S1]
    pass

def DistortionLoss(gaussians):
    # Computes distortion regularization on Gaussian parameters [S1]
    pass

def NormalPriorLoss(gaussians):
    # Applies prior on normal directions [S1]
    pass

def SemanticMaskLoss(rendered, masks):
    # Computes loss between rendered semantic masks and ground truth masks [S1]
    pass

def SunlightColorPriorLoss(lighting):
    # Constrains sunlight color to physically plausible ranges [S1]
    pass

def AmbientIrradianceMapLoss(lighting):
    # Constrains ambient irradiance map [S1]
    pass
```

## Operating characteristics
*   **Time Complexity:** The method requires a total of 100,000 iterations for stages 2 and 3 (10,000 + 40,000 + 50,000), plus an unspecified number for stage 1 [S1]. The per-iteration cost is similar to standard 3DGS but with additional loss computations for normals and lighting priors [S1].
*   **Memory Complexity:** Uses standard 3DGS memory plus storage for per-Gaussian (size 24) and per-image (size 32) embeddings, and an MLP for appearance transformation [S1].
*   **Performance:** On synthetic SOL-NeRF datasets, it achieves competitive PSNR and SSIM scores compared to baselines like LumiGauss, ReCap, and SOL-NeRF [S1].
*   **Strengths:** Stabilizes lighting optimization, prevents overfitting to appearance, and produces high-quality intrinsic decomposition [S1].
*   **Limitations:** Performance on real-world datasets may vary due to lack of ground truth normals/texture [S1].

## Background
The method is part of the ROS-GS (Relightable Outdoor Scenes With Gaussian Splatting) framework [S1]. It addresses the challenge of decomposing relightable scenes from multi-view images by introducing a progressive training strategy that separates the optimization of geometry, albedo, and lighting [S1]. This approach builds upon earlier works in differentiable rendering and Gaussian Splatting, such as [Two-stage training procedure for Relightable 3D Gaussians](15262-two-stage-training-procedure-for-relightable-3d-gaussians.md), by adding more granular control over the decomposition process [S1].

## Sources
[S1] ROS-GS: Relightable Outdoor Scenes With Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3709027, fetched 2026-10-26
