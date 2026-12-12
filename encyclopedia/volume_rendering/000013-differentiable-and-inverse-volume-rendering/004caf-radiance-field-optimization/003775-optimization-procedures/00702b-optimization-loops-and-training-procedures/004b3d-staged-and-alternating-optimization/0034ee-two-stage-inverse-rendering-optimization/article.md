# Two-Stage Inverse Rendering Optimization

Also called: Hybrid Differentiable Rendering for Inverse Rendering, Two-Stage Optimization Strategy

## Overview
Two-Stage Inverse Rendering Optimization decouples the recovery of scene geometry from material reflectance and illumination by alternating between an approximate differentiable renderer and a physically-based ray tracer [S1, S2]. It solves the ill-posed nature of inverse rendering by first establishing a robust geometric proxy using silhouette constraints, then refining photorealistic appearance by optimizing BRDF parameters and environment maps under physically accurate light transport [S1, S2]. This approach differs from simultaneous optimization methods (like [NeRF Training Loop](970-nerf-training-loop.md)) by avoiding the gradient conflicts between geometry and appearance, and from pure neural field methods by leveraging explicit triangle meshes or Gaussian splats for direct engine deployment [S1, S2].

## How it works
The method operates in two distinct phases [S1, S2]. The specific implementation details vary slightly depending on whether the geometric proxy is a triangle mesh (S1) or 3D Gaussians (S2), but the logical flow remains consistent: Geometry Proxy Construction followed by Physically-Based Reflectance Optimization [S1, S2].

### Inputs and Outputs
**Inputs:**
*   A set of $N$ input images $\{I_k\}_{k=1}^N$ with known camera parameters (extrinsics $E_k$, intrinsics $K_k$) [S1, S2].
*   (Optional) Binary foreground masks $M_k$ for each image [S2].
*   (Optional) Sparse point cloud or rough mesh from Structure-from-Motion (SfM) and Multi-View Stereo (MVS) as initialization [S1].

**Outputs:**
*   Optimized geometry: Vertex positions $\theta_p$ (mesh) or Gaussian attributes $\{\mu, \Sigma, \alpha, n\}$ (Gaussians) [S1, S2].
*   Optimized material parameters: Diffuse albedo $\theta_d$ (or $\rho$), specular albedo $\theta_s$ (or $\rho_s$), roughness $r$ (or $\alpha$) [S1, S2].
*   Optimized illumination: Environment map $L_{env}$ [S1, S2].

### Data Structures and Layout
The scene is represented by a tuple of parameters $\Theta$ [S1]. The variables are partitioned into geometric and reflectance sets [S1, S2].

**Variables:**
*   $\mu$: Position (3D vector) [S2].
*   $\Sigma$: Covariance matrix (3x3) [S2].
*   $c$: Color (RGB) [S2].
*   $\alpha$: Opacity (scalar) [S2].
*   $n$: Normal (3D vector) [S2].
*   $\theta_p$: Vertex positions (Mesh) [S1].
*   $\theta_d$: Diffuse albedo texture [S1].
*   $\theta_s$: Specular albedo texture [S1].
*   $\rho$: Albedo (scalar/vector per pixel/vertex) [S2].
*   $r$: Roughness (scalar) [S2].
*   $L_{env}$: Environment map radiance [S1, S2].

**Layout:**
*   **Stage 1 (Geometry):** Trains $\{\mu, \Sigma, c, \alpha, n\}$ (Gaussians) or $\theta_p$ (Mesh) [S1, S2]. Freezes $\{\rho, r, L_{env}\}$ [S1, S2].
*   **Stage 2 (Reflectance):** Freezes geometric attributes $\{\mu, \Sigma, c, \alpha, n\}$ or $\theta_p$ [S1, S2]. Trains $\{\rho, r, L_{env}\}$ [S1, S2].

### Numbered Steps

#### Stage 1: Geometry Optimization (Initial Proxy)
The goal is to create a geometry proxy that accurately matches the object's silhouette and surface orientation [S1, S2].

1.  **Initialization:**
    *   If using Mesh (S1): Generate a rough mesh using SfM and MVS [S1]. Initialize environment map channels to $(0.5, 0.5, 0.5)$ (white light) [S1].
    *   If using Gaussians (S2): Initialize standard 3D Gaussian splats from SfM points [S2].
2.  **Forward Pass (Approximate Renderer):**
    *   Render silhouette images $I_{sil}(\theta_p)$ or opacity $\hat{\alpha}$ and color $\hat{C}$ using an approximate differentiable renderer (e.g., Soft Rasterizer for mesh [S1], or standard Gaussian Splatting for Gaussians [S2]).
    *   For Gaussians, jointly train normals $\hat{n}$ [S2].
3.  **Loss Computation:**
    *   Compute the initialization loss $L_{init}$ [S2] or geometry loss $L_{geo}$ [S1].
    *   **Silhouette/Opacity Loss:**
        *   Mesh (S1): $L_{sil} = 1 - \frac{\tilde{I}_{sil} \otimes I_{sil}}{\tilde{I}_{sil} \oplus I_{sil}}$ [S1].
        *   Gaussians (S2): $L_{mask} = \|\hat{\alpha} - M\|_1$, where $M$ is the binary foreground mask [S2].
    *   **Color Loss (Gaussians only):** $L_c$ from standard Gaussian splatting [S2].
    *   **Normal Loss (Gaussians only):** $L_n$ [S2].
    *   **Mesh Regularizers (Mesh only):**
        *   Laplacian: $L_{lap} = \|LV\|_2$, where $V$ is the $n \times 3$ vertex coordinate matrix and $L$ is the Laplacian matrix [S1].
        *   Normal Consistency: $L_{normal} = \sum_{i,j} [1 - (n_i \cdot n_j)]$, summed over triangle pairs $(i,j)$ sharing an edge [S1].
        *   Edge Length: $L_{edge} = \sum_i e_i$, where $e_i$ is the length of the $i$-th edge [S1].
    *   **Combined Loss:**
        *   Gaussians: $L_{init} = L_c + L_n + \lambda_{mask} L_{mask}$ [S2].
        *   Mesh: $L_{geo} = \lambda_{sil} L_{sil} + \lambda_{lap} L_{lap} + \lambda_{normal} L_{normal} + \lambda_{edge} L_{edge}$ [S1].
4.  **Optimization:**
    *   Update geometric parameters ($\theta_p$ or $\{\mu, \Sigma, c, \alpha, n\}$) using gradient descent [S1, S2].
    *   **Parameters:**
        *   Iterations: 30,000 (Gaussians) [S2] or 200 iterations per view (Mesh) [S1].
        *   Learning Rate: $0.0001$ [S1].
        *   Image Downsampling: Factor of 4 [S1].

#### Stage 2: Reflectance Optimization (Physically-Based)
The goal is to optimize material properties and lighting using a physically-based differentiable renderer (e.g., Mitsuba 2, OptiX) [S1, S2].

1.  **Freeze Geometry:**
    *   Fix the geometric parameters obtained in Stage 1 [S1, S2].
2.  **Forward Pass (Physically-Based Renderer):**
    *   Render images using the rendering equation [S1]:
        $$ L_o(\omega_o; x) = \int_{\Omega} L_i(\omega_i) f_r(\omega_o, \omega_i; x) (\omega_i \cdot n) d\omega_i $$
    *   **Reflectance Model (Cook-Torrance):**
        $$ f_r(\omega_o, \omega_i; x) = \theta_d(x) + \theta_s(\omega_o, \omega_i; x) $$
        $$ \theta_d(x) = \frac{\rho_d(x)}{\pi} $$
        $$ \theta_s(\omega_o, \omega_i; x) = \rho_s(x) \frac{D(h, \alpha) G(\omega_o, \omega_i, n(x))}{(n(x) \cdot \omega_i)(n(x) \cdot \omega_o)\pi} $$
        *   $D(h, \alpha)$ is the GGX microfacet distribution [S1].
        *   $G$ is the shadowing-masking function [S1].
        *   Fresnel effect is ignored [S1].
    *   **Ray Tracing Settings:**
        *   Bounce depth: 3 [S1].
        *   Samples per pixel (spp): 4 [S1].
        *   Environment Map Resolution: $512 \times 128$ (S1) or $16 \times 32$ with hemisphere sampling (S2) [S1, S2].
3.  **Loss Computation:**
    *   **Photometric Loss:**
        $$ L_{rgb} = \|\tilde{I}_{rgb} - I_{rgb}(\theta_r)\|_1 $$
        where $\tilde{I}_{rgb}$ is ground truth and $I_{rgb}(\theta_r)$ is rendered color [S1].
        *   Gaussians use $L_{1pbr}$ with unit weight [S2].
    *   **Regularization $R(\theta_r)$ (Mesh only):**
        $$ R(\theta_r) = \sum_p \left( \theta_s[p] - \frac{\sum_q \theta_s[q] k_{p,q}}{\sum_q k_{p,q}} \right)^2 + \sum_p \frac{(\theta_d[p] - \theta_d[q])^2}{2\sigma_2^2} $$
        $$ k_{p,q} = \exp\left( -\frac{\|p-q\|_2^2}{2\sigma_1^2} \right) $$
        where $p, q$ are specific mesh vertices/pixels [S1].
    *   **Combined Loss:**
        $$ L_{ref} = \lambda_{rgb} L_{rgb} + \lambda_{reg} R(\theta_r) $$ [S1].
4.  **Optimization:**
    *   Update reflectance parameters $\theta_r = (\theta_d, \theta_s)$ (or $\rho, r$) and environment map $L_{env}$ [S1, S2].
    *   **Parameters:**
        *   Iterations: 400 [S1, S2].
        *   Note: Longer training degrades relighting quality as albedo absorbs illumination information [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def two_stage_inverse_rendering(input_images, camera_params, masks=None, geometry_type="MESH"):
    """
    Implements the Two-Stage Inverse Rendering Optimization.
    Supports both Mesh (S1) and Gaussian (S2) geometries.
    """
    # --- Stage 1: Geometry Optimization ---
    
    # Initialize Geometry Proxy
    if geometry_type == "MESH":
        # S1: Reconstruct mesh from SfM/MVS points
        mesh = initialize_mesh_from_sfm(input_images, camera_params)
        # Initialize Environment Map (White Light)
        L_env = np.ones((512, 128, 3)) * 0.5
        # Parameters to optimize
        theta_p = mesh.vertices # Vertex positions
        theta_d = mesh.diffuse_texture
        theta_s = mesh.specular_texture
    elif geometry_type == "GAUSSIAN":
        # S2: Initialize 3D Gaussians from SfM points
        gaussians = initialize_3d_gaussians_from_sfm(input_images, camera_params)
        # Parameters to optimize
        mu = gaussians.positions
        Sigma = gaussians.covariances
        c = gaussians.colors
        alpha = gaussians.opacities
        n = gaussians.normals
        # Frozen in Stage 1
        rho = None 
        r = None
        L_env = None

    # Stage 1 Optimization Loop
    for stage1_iter in range(30000 if geometry_type == "GAUSSIAN" else 200 * len(input_images)):
        
        # Render Silhouette/Opacity using Approximate Renderer (Soft Rasterizer / Splatting)
        if geometry_type == "MESH":
            I_sil = render_silhouette_soft_rasterizer(mesh, camera_params)
            # Compute Silhouette Loss: L_sil = 1 - (I_sil * target) / (I_sil + target)
            L_sil = compute_silhouette_loss(I_sil, target_silhouettes)
            # Compute Mesh Regularizers
            L_lap = compute_laplacian_loss(mesh)
            L_normal = compute_normal_consistency_loss(mesh)
            L_edge = compute_edge_length_loss(mesh)
            L_geo = lambda_sil * L_sil + lambda_lap * L_lap + lambda_normal * L_normal + lambda_edge * L_edge
            # Backprop to update theta_p
            update_parameters(theta_p, L_geo)
            
        elif geometry_type == "GAUSSIAN":
            # Render Color and Opacity
            C_hat, alpha_hat = render_gaussian_splats(gaussians, camera_params)
            
            # Compute Losses
            L_c = compute_color_loss(C_hat, input_images)
            L_n = compute_normal_loss(n, input_images) # Joint normal training
            L_mask = compute_mask_loss(alpha_hat, masks) # Requires binary masks M
            L_init = L_c + L_n + lambda_mask * L_mask
            
            # Backprop to update mu, Sigma, c, alpha, n
            update_parameters([mu, Sigma, c, alpha, n], L_init)

    # --- Stage 2: Reflectance Optimization ---
    
    # Freeze Geometry
    if geometry_type == "MESH":
        frozen_geometry = theta_p
        trainable_params = [theta_d, theta_s, L_env]
    elif geometry_type == "GAUSSIAN":
        frozen_geometry = [mu, Sigma, c, alpha, n]
        trainable_params = [rho, r, L_env]

    # Stage 2 Optimization Loop
    for stage2_iter in range(400):
        
        # Render using Physically-Based Differentiable Renderer (Ray Tracing)
        # Settings: bounce_depth=3, spp=4, downsampling=4
        I_rgb = render_pbr_raytracer(
            geometry=frozen_geometry, 
            albedo=theta_d if geometry_type=="MESH" else rho,
            specular=theta_s if geometry_type=="MESH" else rho, # Note: S1 uses separate textures, S2 uses rho/r
            roughness=r if geometry_type=="GAUSSIAN" else None,
            env_map=L_env,
            camera_params=camera_params
        )
        
        # Compute Photometric Loss
        L_rgb = compute_l1_loss(I_rgb, input_images)
        
        # Compute Regularization (Mesh only)
        if geometry_type == "MESH":
            R_theta = compute_reflectance_regularization(theta_s, theta_d)
            L_ref = lambda_rgb * L_rgb + lambda_reg * R_theta
        else:
            # Gaussians use L1pbr with unit weight
            L_ref = L_rgb 
            
        # Backprop to update reflectance and environment map
        update_parameters(trainable_params, L_ref)

    return frozen_geometry, trainable_params
```

### Edge Cases and Pitfalls
*   **Overfitting in Stage 2:** Longer training in Stage 2 degrades relighting quality because the albedo begins to absorb illumination information [S2]. Limit iterations to 400 [S1, S2].
*   **Memory Consumption:** Physically-based rendering is memory-intensive [S1]. Use downsampling (factor 4) and limited ray bounce depth (3) to avoid excessive GPU memory usage [S1].
*   **Fresnel Effect:** The method ignores the Fresnel effect in the reflectance model, which may limit accuracy for highly reflective surfaces where Fresnel is observable [S1].
*   **Mask Availability:** Stage 2 for Gaussians requires binary foreground masks $M$ for the opacity-mask loss; these must be provided or generated [S2].

## Operating characteristics
*   **Time Complexity:** 
    *   Stage 1 (Geometry): ~0.5 hours per example on NVIDIA RTX 3090 (Mesh) [S1]; ~15 minutes on NVIDIA RTX A6000 (Gaussians, 30k iters) [S2].
    *   Stage 2 (Reflectance): 1.5–2.5 hours per example on NVIDIA RTX 3090 (Mesh) [S1]; ~10 minutes on NVIDIA RTX A6000 (Gaussians, 400 iters) [S2].
*   **Memory Complexity:** High during Stage 2 due to ray tracing. Mitigated by downsampling and limited bounce depth [S1].
*   **Strengths:** 
    *   Decouples geometry and appearance, leading to more stable convergence than joint optimization [S1, S2].
    *   Produces explicit geometry (mesh/Gaussians) and physically plausible materials, allowing direct deployment in graphics engines [S1].
    *   Better specular handling compared to SDF-based methods like PhySG or IDR [S1].
*   **Limitations:** 
    *   Requires high-quality initialization (SfM/MVS) for Stage 1 [S1].
    *   Computationally expensive due to the two-stage process and ray tracing [S1, S2].
    *   Ignores Fresnel effects [S1].
*   **When to use:** When high-fidelity relighting and explicit geometry are required, and computational resources allow for multi-hour optimization per scene [S1, S2].

## Background
Two-Stage Inverse Rendering Optimization was introduced to address the limitations of simultaneous optimization methods in inverse rendering, which often suffer from gradient conflicts between geometry and appearance [S1, S2]. The method leverages the observation that geometry can be robustly estimated using silhouette constraints with approximate renderers, while appearance requires physically accurate light transport [S1]. It differs from NeRF, IDR, and PhySG by using triangle meshes and PBR materials (Cook-Torrance) instead of SDFs/occupancy functions and Spherical Gaussians, enabling direct deployment on graphics engines [S1]. The Gaussian-based variant (VisibilitySplat) extends this by using 3D Gaussian Splatting as the geometry proxy, optimizing BRDF parameters and environment maps jointly in the second stage [S2].

## Sources
[S1] Efficient Multi-View Inverse Rendering Using a Hybrid Differentiable Rendering Method, https://doi.org/10.24963/ijcai.2023/205, fetched 2026-10-26
[S2] VisibilitySplat: Ray-Traced Occlusion for Relighting with 3D Gaussian Splatting, https://doi.org/10.24132/csrn.2026-e17, fetched 2026-10-26
