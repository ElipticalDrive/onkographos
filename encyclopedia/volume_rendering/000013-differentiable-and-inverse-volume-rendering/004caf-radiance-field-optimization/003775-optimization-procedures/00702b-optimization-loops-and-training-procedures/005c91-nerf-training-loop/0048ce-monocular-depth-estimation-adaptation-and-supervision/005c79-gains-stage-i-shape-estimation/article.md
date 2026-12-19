# GAINS Stage I: Shape Estimation

Also called: GAINS Shape Estimation, GAINS Stage 1

## Overview
GAINS Stage I is the geometry optimization phase of the GAINS pipeline, designed to reconstruct robust 3D shape from a sparse set of input RGB images using 2D Gaussian Splatting (2DGS) [S1]. It solves the problem of overfitting to captured viewpoints and generating novel-view artifacts common in standard 2DGS when input views are limited (e.g., 4–16 views) [S1]. It distinguishes itself from sibling methods by combining standard re-rendering losses with specific learning-based priors: monocular depth/normal consistency, local depth ranking, and Score Distillation Sampling (SDS) from a latent diffusion model, applied sequentially to stabilize geometry before material estimation [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Set of $N$ input RGB images $\{I_i\}_{i=1}^N$ [S1].
*   Camera parameters $C_i = \{K_i, R_i, t_i\}$ (intrinsics and extrinsics) for each view [S1].
*   Optional ground-truth alpha masks for outlier removal [S1].
*   Pre-trained monocular depth and normal estimation model to generate reference depth $\hat{D}_i$ and normals $\tilde{N}_i$ [S1].
*   Pre-trained latent diffusion model $\epsilon_\phi$ for SDS guidance [S1].

**Outputs:**
*   Optimized 2DGS geometry representation $G = \{\mu_j, S_j, R_j, \sigma_j\}_{j=1}^M$, where $\mu_j$ is position, $S_j$ scaling, $R_j$ rotation, and $\sigma_j$ opacity [S1]. Surface normals $n_j$ are derived from $R_j$ [S1].

### Data Structures
The scene is represented as a set of $M$ 2D Gaussian primitives [S1]. Each primitive $j$ stores:
*   $\mu_j \in \mathbb{R}^3$: 3D position [S1].
*   $S_j \in \mathbb{R}^3$: Scaling vector [S1].
*   $R_j \in \mathbb{R}^{3 \times 3}$: Rotation matrix [S1].
*   $\sigma_j \in \mathbb{R}$: Opacity [S1].
*   (Implicit) Surface normal $n_j$ computed from $R_j$ [S1].

### Parameters
*   Total iterations for Stage I: 16,000 [S1].
*   $\lambda_{DC} = 0.005$: Depth consistency loss weight [S1].
*   $\lambda_{DR} = 10$: Depth ranking loss weight [S1].
*   $\lambda_{NC} = 1$: Normal consistency loss weight [S1].
*   $\lambda_{N} = 0.25$: Normal guided loss weight [S1].
*   $\lambda_{SDS} = 0.0001$: Diffusion guidance weight [S1].
*   $\lambda_{BCE} = 0.75$: Binary Cross-Entropy loss weight (if masks provided) [S1].
*   SDS guidance scale: 100 [S1].
*   SDS activation threshold: Iteration 10,000 [S1].
*   Novel viewpoints sampled: 100 [S1].
*   Diffusion timestep range: $t \sim U(0.02, 0.98)$ [S1].
*   Floater removal interval: Every 1,000 iterations [S1].

### Steps

1.  **Initialization:** Initialize 2DGS primitives $G$ using standard 2DGS shape estimation initialization [S1].
2.  **Iterative Optimization (1 to 16,000):** For each iteration $k$:
    
    a. **Sample Views:** Sample a set of input views $I_i$ and their camera parameters $C_i$ [S1]. If SDS is active, sample 100 novel viewpoints $C_j$ [S1].
    
    b. **Render Geometry:** Render the geometry $G$ at sampled views to obtain:
       *   Rendered color images $R_{color}(C_i, G)$ [S1].
       *   Rendered depth images $D_i$ [S1].
       *   Rendered surface normals $N_i$ [S1].
       *   For novel views $C_j$, render geometry $R_{geo}(C_j, G)$ [S1].
    
    c. **Compute Losses:**
    
       i. **Re-rendering Loss ($L_{col}$):**
       $$L_{col} = (1 - \lambda)L_1 + \lambda L_{D-SSIM}$$
       where $\lambda$ is a standard SSIM weight (value not specified in [S1], typically 0.2 in 2DGS [G]). $L_1$ is the L1 distance between rendered and input images [S1].
       
       ii. **Depth Distortion Loss ($L_{DD}$):** Optional loss to reduce depth ambiguity by bringing intersected Gaussians closer along each ray [S1].
       
       iii. **Normal Consistency Loss ($L_{NC}$):**
       $$L_{NC} = 1 - N_i^T \tilde{N}_i$$
       where $\tilde{N}_i$ are surface normals obtained from depth [S1].
       
       iv. **Depth Consistency Loss ($L_{DC}$):**
       $$L_{DC} = 1 - PCC(D_i, \hat{D}_i)$$
       where $\hat{D}_i$ is the monocularly estimated depth for view $i$, and $PCC(\cdot)$ is the Pearson Correlation Coefficient [S1].
       
       v. **Local Depth Ranking Loss ($L_{DR}$):** Applied to prevent geometric collapse from hard constraints and alleviate long-range ambiguity [S1]. (Formula not explicitly provided in [S1]; implemented as local depth ranking loss from [9] [S1]).
       
       vi. **Normal Guided Loss ($L_N$):**
       $$L_N = L_1(\tilde{N}_i, \hat{N}_i) + 0.1 \cdot L_1(\tilde{N}_i, N_i) + TV(\tilde{N}_i, \hat{N}_i)$$
       where $\tilde{N}_i$ are reference normals from the monocular estimator, $\hat{N}_i$ are surface normals reconstructed from depth, and $N_i$ are rendered normals [S1]. $TV$ denotes Total Variation loss [S1].
       
       vii. **Diffusion Guidance Loss ($L_{SDS}$):** (Only if $k > 10,000$) [S1]
       1. Render geometry at novel viewpoint $C_j$: $R_{geo}(C_j, G)$ [S1].
       2. Apply forward diffusion: $Z_j = \alpha_t R_{geo}(C_j, G) + \sigma_t \epsilon$, where $t \sim U(0.02, 0.98)$ and $\epsilon \sim \mathcal{N}(0, I)$ [S1].
       3. Calculate SDS loss:
       $$L_{SDS} = \mathbb{E}_{t, \epsilon} w(t) \|\epsilon_\phi(Z_j; t) - \epsilon\|_2^2$$
       where $\epsilon_\phi$ is the pre-trained diffusion model, and $w(t)$ is the weighting function [S1].
       
       viii. **Outlier Removal Loss ($L_{BCE}$):** (Only if ground-truth alpha masks $M_i$ are provided) [S1]
       $$L_{BCE} = BCE(R_{alpha}(C_i, G), M_i)$$
       where $R_{alpha}$ is the rendered alpha mask [S1].
       
       ix. **KNN Floater Removal:** If $k \pmod{1000} == 0$, apply KNN-based floater removal to $G$ [S1].
    
    d. **Total Loss:**
    $$L_{total} = L_{col} + \lambda_{DC} L_{DC} + \lambda_{DR} L_{DR} + \lambda_{NC} L_{NC} + \lambda_{N} L_{N} + \lambda_{SDS} L_{SDS} + \lambda_{BCE} L_{BCE}$$
    Note: $\lambda_{DD}$ is not given a specific value in [S1], but is part of the standard 2DGS loss [S1].
    
    e. **Update:** Perform gradient descent on $G$ using $L_{total}$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gains_stage_i_shape_estimation(input_images, camera_params, alpha_masks=None, 
                                   monocular_depth_model=None, monocular_normal_model=None, 
                                   diffusion_model=None, num_iterations=16000, 
                                   num_novel_views=100):
    """
    Optimizes 2DGS geometry using GAINS Stage I losses.
    """
    # Initialize 2DGS primitives G
    G = initialize_2dgs(input_images, camera_params)
    
    # Hyperparameters
    lambda_dc = 0.005
    lambda_dr = 10
    lambda_nc = 1
    lambda_n = 0.25
    lambda_sds = 0.0001
    lambda_bce = 0.75
    sds_start_iter = 10000
    sds_guidance_scale = 100
    floater_removal_interval = 1000
    lambda_ssims = 0.2  # Standard 2DGS SSIM weight [G]
    
    for k in range(1, num_iterations + 1):
        total_loss = 0.0
        
        # 1. Process input views
        for i, (I_i, C_i) in enumerate(zip(input_images, camera_params)):
            # Render geometry
            R_color, R_depth, R_normal, R_alpha = render_2dgs(G, C_i)
            
            # Get monocular priors
            D_hat_i = monocular_depth_model(I_i)
            N_tilde_i = monocular_normal_model(I_i)
            
            # a. Re-rendering Loss (L_col)
            L_col = (1 - lambda_ssims) * L1_loss(R_color, I_i) + lambda_ssims * LD_SSIM_loss(R_color, I_i)
            total_loss += L_col
            
            # b. Normal Consistency Loss (L_NC)
            L_nc = 1.0 - dot_product(R_normal, N_tilde_i)
            total_loss += lambda_nc * L_nc
            
            # c. Depth Consistency Loss (L_DC)
            L_dc = 1.0 - pearson_correlation(R_depth, D_hat_i)
            total_loss += lambda_dc * L_dc
            
            # d. Local Depth Ranking Loss (L_DR)
            # Formula not explicitly given in [S1]; implemented as local depth ranking loss from [9] [S1]
            L_dr = compute_depth_ranking_loss(R_depth, D_hat_i)
            total_loss += lambda_dr * L_dr
            
            # e. Normal Guided Loss (L_N)
            N_hat_i = compute_normals_from_depth(R_depth)
            L_n = L1_loss(N_tilde_i, N_hat_i) + 0.1 * L1_loss(N_tilde_i, R_normal) + TV_loss(N_tilde_i, N_hat_i)
            total_loss += lambda_n * L_n
            
            # f. Outlier Removal Loss (L_BCE)
            if alpha_masks is not None:
                M_i = alpha_masks[i]
                L_bce = binary_cross_entropy(R_alpha, M_i)
                total_loss += lambda_bce * L_bce
        
        # 2. Diffusion Guidance (L_SDS) - Only after iteration 10000
        if k > sds_start_iter:
            for j in range(num_novel_views):
                # Sample novel viewpoint C_j
                C_j = sample_novel_viewpoint()
                
                # Render geometry
                R_geo = render_geometry(G, C_j)
                
                # Forward diffusion
                t = uniform_sample(0.02, 0.98)
                epsilon = normal_sample(0, 1)
                alpha_t, sigma_t = get_diffusion_schedule(t)
                Z_j = alpha_t * R_geo + sigma_t * epsilon
                
                # SDS Loss
                epsilon_pred = diffusion_model.predict_noise(Z_j, t)
                w_t = get_sds_weight(t)
                L_sds = mean_squared_error(epsilon_pred, epsilon)
                total_loss += lambda_sds * L_sds
        
        # 3. Gradient Step
        gradients = compute_gradients(total_loss, G)
        update_parameters(G, gradients)
        
        # 4. Floater Removal
        if k % floater_removal_interval == 0:
            G = knn_floater_removal(G)
            
    return G
```

### Edge Cases and Pitfalls
*   **Overfitting:** Standard 2DGS loss overfits to captured viewpoints under sparse inputs, causing novel viewpoint artifacts [S1]. Mitigated by adding depth, normal, and diffusion priors [S1].
*   **SDS Effectiveness:** SDS loss is ineffective in early optimization stages when the shape is far from the target [S1]. Mitigated by starting SDS after iteration 10,000 [S1].
*   **Monocular Priors:** Hallucinations or systematic biases in monocular depth/normal estimation may adversely affect material and lighting estimation [S1]. The use of correlation-based depth loss and ranking loss helps mitigate this [S1].
*   **Alpha Masks:** If ground-truth alpha masks are not provided, the method assumes the scene should reconstruct the background as well [S1].

## Operating characteristics

*   **Time Complexity:** Dominated by rendering 2DGS primitives and diffusion model inference for SDS [S1]. SDS is applied to 100 novel views per iteration, but only after iteration 10,000 [S1]. Total iterations: 16,000 [S1].
*   **Memory Complexity:** Depends on the number of 2DGS primitives $M$ and the memory required for the diffusion model and monocular estimators [S1].
*   **Performance:** Designed for sparse input views (4-16 views) [S1].
*   **Strengths:** Robust geometry reconstruction under sparse views; prevents overfitting; stabilizes material estimation in Stage II [S1].
*   **Limitations:** Relies on pre-trained monocular and diffusion models; SDS is computationally expensive and delayed; assumes known camera parameters [S1].
*   **When to use:** When reconstructing geometry from a sparse set of RGB images for inverse rendering [S1].
*   **When not to use:** When dense input views are available, as standard 2DGS may suffice [S1].

## Background

*   **Origin:** GAINS (Gaussian-based Inverse Rendering from Sparse Multi-view Captures) was introduced by P. Noras et al. in 2025 [S1].
*   **Development:** The method builds on 2D Gaussian Splatting (2DGS) [8] and adapts it for inverse rendering [S1]. It leverages established best practices from sparse-view Gaussian-based geometry reconstruction methods [9, 37, 38] and recent successes in leveraging diffusion models for zero-shot 3D reconstruction [18, 40] [S1].
*   **Usage:** Used for robust and accurate geometry and material property reconstruction from sparse RGB images [S1].

## Sources

[S1] GAINS: Gaussian-Based Inverse Rendering from Sparse Multi-view Captures, https://doi.org/10.1007/978-3-032-37602-2_18, fetched 2026-10-29
