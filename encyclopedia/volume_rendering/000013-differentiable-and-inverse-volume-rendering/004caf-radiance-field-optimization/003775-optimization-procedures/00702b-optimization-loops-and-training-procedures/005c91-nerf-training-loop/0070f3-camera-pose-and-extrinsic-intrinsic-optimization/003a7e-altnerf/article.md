# AltNeRF

Also called: Alternating Depth-Pose Optimization

## Overview
AltNeRF is a framework for creating resilient Neural Radiance Field (NeRF) representations from monocular videos without relying on known camera poses [S1]. It solves the problem of suboptimal NeRF reconstruction caused by imprecise initial camera poses and lack of explicit 3D supervision by using an alternating algorithm to harmonize NeRF outputs with self-supervised monocular depth estimation (SMDE) priors [S1]. Unlike methods that strictly align rendered depth with depth priors, AltNeRF uses error-tolerant regularization to handle the inherent imprecision of depth estimates, progressively refining both the scene geometry and camera poses through two coupled modules: a Scene Prior Module (SPM) and a Scene Representation Module (SRM) [S1].

## How it works
AltNeRF operates via an alternating optimization loop between two components: the Scene Prior Module (SPM) and the Scene Representation Module (SRM) [S1].

### Inputs and Outputs
*   **Input:** A monocular video sequence $V = \{I_0, I_1, \dots, I_N\}$ and known camera intrinsics $K$ [S1].
*   **Output:** A refined NeRF representation $f_n$ (density $\sigma$ and color $c$) and refined camera poses $P$ for all frames [S1].

### Data Structures and Layouts

**Scene Prior Module (SPM)**
SPM consists of two networks, $f_d$ and $f_p$, pretrained on a large dataset to accumulate 3D recovery priors [S1].
*   **Depth Network ($f_d$):**
    *   **Encoder:** ResNet-50 with the fully-connected layer removed [S1].
    *   **Decoder:** Ten $3 \times 3$ convolutional layers (two per scale) with bilinear up-sampling [S1].
    *   **Input:** Image $I$.
    *   **Output:** Depth map $D$ [S1].
*   **Pose Network ($f_p$):**
    *   **Structure:** ResNet-34 [S1].
    *   **Input:** Pair of images $(I_t, I_s)$ (target and source) [S1].
    *   **Output:** Vector of 9 elements: first 6 are continuous rotation representation, last 3 are translations, representing relative pose $P_{t \to s}$ [S1].

**Scene Representation Module (SRM)**
SRM learns the continuous volumetric field and refines poses [S1].
*   **NeRF Network ($f_n$):**
    *   **Structure:** Eight fully-connected layers with skip connections for density output, one linear layer for color [S1].
    *   **Input:** 3D point $p \in \mathbb{R}^3$ and unit viewing direction $d \in \mathbb{R}^3$ [S1].
    *   **Output:** Density $\sigma$ and color $c$ [S1].

### Numbered Steps

1.  **SPM Pretraining and Initialization:**
    *   Pretrain SPM on a large dataset (e.g., NYUv2, VOID) using photometric loss $L_p$, distilling loss $L_r$, and edge-aware smoothness loss $L_s$ [S1].
    *   For the target video, establish a world coordinate system aligning with the first frame $I_0$ (identity matrix) [S1].
    *   Predict relative transformations $P_{i-1 \to i}$ between adjacent frames using $f_p$ [S1].
    *   Calculate initial camera poses $P_i$ using the chain rule: $P_i = P_{i-1 \to i} \times P_{i-1}$ [S1].
    *   Compute initial depth maps $D_i$ using $f_d$ [S1].

2.  **Alternating Loop (Cycle $i$):**
    The loop consists of $N_{alt}$ alternations. In each cycle $i$:

    **Step 2a: SRM Optimization (Scene Representation and Pose Refinement)**
    *   **Initialization:** Use SPM's pose $P_i$ as the prior $P_0$. Optimize a residual pose $\Delta P$ such that the refined pose is $\hat{P} = \Delta P \times P_0$ [S1].
    *   **Warmup Learning:** Set the initial learning rate for $\Delta P$ to a low value. Linearly increase it to the original rate after 1K iterations to allow SRM to learn a scene prototype before updating the pose significantly [S1].
    *   **Rendering:** For each ray $r = o + td$, compute transmittance $T(t) = \exp(-\int_{t_n}^{t} \sigma(s) ds)$ and rendered color $\hat{C}(r)$ [S1]:
        $$ \hat{C}(r) = \int_{t_n}^{t_f} T(t)\sigma(t)c(t) dt $$
    *   **Rendered Depth:** Compute mean terminating distance $\hat{D}(r)$ [S1]:
        $$ \hat{D}(r) = \int_{t_n}^{t_f} T(t)\sigma(t)t dt $$
    *   **Multi-view Consistency Check:** Compute uncertainty $U_t = \|D_t - D_{s \to t}\|_1$, where $D_{s \to t}$ are depth maps warped from nearby source views using current poses. Use Softmin weighting on this uncertainty to mitigate unreliable estimates [S1].
    *   **Loss Calculation:**
        *   Reconstruction Loss $L_c$:
            $$ L_c = \|\hat{C}(r) - C(r)\|_2 $$
        *   Error-Tolerant Depth Regularization Loss $L_e$:
            $$ L_e = H\left(\max\left(\frac{\|\hat{D} - D\|_1}{\hat{D} + D} - \epsilon, 0\right)\right) $$
            where $H(\cdot)$ is Huber loss, $D$ is the depth prior from SPM, and $\epsilon$ is a tolerance coefficient [S1].
        *   Total SRM Loss $L_{sr}$:
            $$ L_{sr} = L_c + \gamma \cdot L_e $$
            where $\gamma$ balances reconstruction and depth regularization [S1].
    *   **Update:** Optimize NeRF weights and residual pose $\Delta P$ for $S_r$ iterations using $L_{sr}$ [S1].
    *   **Output:** SRM outputs refined depth $\hat{D}_{i+1}$ and refined pose $\hat{P}_{i+1}$ [S1].

    **Step 2b: SPM Fine-tuning (Distillation)**
    *   **Input:** Refined outputs $\hat{D}_{i+1}$ and $\hat{P}_{i+1}$ from SRM [S1].
    *   **Distillation Loss $L_r$:** Replace the reference depth $D_r$ (from off-the-shelf estimator like DPT) with the rendered depth $\hat{D}_{i+1}$ [S1]:
        $$ L_r = 1 - \text{SSIM}(D, \hat{D}_{i+1}) + 0.1 \times (E_r \oplus E / \text{size}(E)) $$
        where $E_r$ and $E$ are occluding boundary maps of $D_r$ and $\hat{D}_{i+1}$ respectively, and $\oplus$ is XOR [S1].
    *   **Total SPM Loss $L_{pt}$:**
        $$ L_{pt} = L_p + L_r + 1.0 \times 10^{-3} \times L_s $$
        where $L_p$ is photometric loss and $L_s$ is edge-aware smoothness loss [S1].
    *   **Update:** Fine-tune SPM networks ($f_d, f_p$) for $S_p$ iterations using $L_{pt}$ [S1].
    *   **Output:** Updated depth $D_{i+1}$ and pose $P_{i+1}$ [S1].

3.  **Iteration:** Repeat Step 2 for $N_{alt}$ cycles.

### Formulas and Definitions

*   **Photometric Loss ($L_p$):**
    $$ L_p(I_t, \hat{I}_t) = (1 - \text{SSIM}(I_t, \hat{I}_t)) + \frac{\alpha}{2}(1 - \alpha)\|I_t - \hat{I}_t\|_1 $$
    where $\alpha = 0.85$ [S1].
*   **Edge-aware Smoothness Loss ($L_s$):**
    $$ L_s = |\partial_x D|e^{-|\partial_x I|} + |\partial_y D|e^{-|\partial_y I|} $$
    where $\partial_x, \partial_y$ are image gradients [S1].
*   **Transmittance:**
    $$ T(t) = \exp\left(-\int_{t_n}^{t} \sigma(s) ds\right) $$
*   **Pose Chain Rule:**
    $$ P_i = P_{i-1 \to i} \times P_{i-1} $$
*   **Refined Pose:**
    $$ \hat{P} = \Delta P \times P_0 $$

### Parameters and Typical Values

*   $\gamma$: Scalar hyper-parameter balancing reconstruction and depth regularization.
    *   LLFF, CO3D: 0.08 [S1]
    *   ScanNet, Captures: 0.15 [S1]
*   $S_r$: Number of SRM iterations per alternation. Value: 50K [S1].
*   $S_p$: Number of SPM fine-tuning iterations per alternation. Value: 500 [S1].
*   $N_{alt}$: Number of full alternating cycles. Value: 2 [S1].
*   SPM Pretrain LR: $10^{-4}$ [S1].
*   SPM Fine-tune LR: $5.0 \times 10^{-5}$ [S1].
*   SRM NeRF LR: Initial $10^{-3}$, exponentially decays to $10^{-4}$ [S1].
*   SRM Pose LR: Initial $10^{-5}$, linearly increases to $2.0 \times 10^{-3}$ after 1K iterations, then exponentially decays to $10^{-5}$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def altnerf(video_frames, intrinsics_K):
    """
    video_frames: List of images [I_0, ..., I_N]
    intrinsics_K: Camera intrinsic matrix
    """
    # 1. Initialize SPM (Pretrained)
    # f_d: Depth network (ResNet-50 encoder, Conv decoder)
    # f_p: Pose network (ResNet-34)
    # These are assumed to be loaded with pretrained weights
    
    # 2. Initial Pose and Depth Estimation via SPM
    N = len(video_frames)
    poses = [IdentityMatrix()] # P_0
    depths = [f_d(video_frames[0])] # D_0
    
    for i in range(1, N):
        # Predict relative pose between i-1 and i
        rel_pose = f_p(video_frames[i-1], video_frames[i])
        # Chain rule for absolute pose
        poses.append(rel_pose * poses[i-1])
        # Predict depth for current frame
        depths.append(f_d(video_frames[i]))
        
    # 3. Alternating Optimization Loop
    for alt_iter in range(2): # N_alt = 2
        # --- SRM Step ---
        # Initialize SRM NeRF weights (random or pretrained)
        nerf_weights = init_nerf_weights()
        
        # Initialize residual pose delta (zeros)
        delta_poses = [ZeroVector() for _ in range(N)]
        
        # Warmup schedule for pose LR
        pose_lr_schedule = WarmupSchedule(start_lr=1e-5, peak_lr=2e-3, warmup_iters=1000)
        
        for sr_iter in range(50000): # S_r = 50K
            # Current effective pose for each frame
            current_poses = []
            for i in range(N):
                # Refined pose P_hat = Delta_P * P_prior
                # Note: Matrix multiplication order depends on convention (left/right)
                # Source says P_hat = Delta_P * P. Assuming Delta_P is applied first or as residual.
                # Implementation detail: Delta_P is usually a 6D vector or 4x4 matrix.
                # Here we assume Delta_P is a transformation matrix.
                refined_p = delta_poses[i] * poses[i] 
                current_poses.append(refined_p)
            
            # Compute gradients for NeRF and Delta Poses
            loss_c = 0.0
            loss_e = 0.0
            
            for i in range(N):
                # Cast rays for frame i using current_poses[i] and intrinsics_K
                rays = cast_rays(video_frames[i], current_poses[i], intrinsics_K)
                
                # Render color and depth
                rendered_colors, rendered_depths = render_nerf(rays, nerf_weights)
                
                # Reconstruction Loss
                loss_c += sum_squared_diff(rendered_colors, video_frames[i])
                
                # Depth Regularization Loss (Error-Tolerant)
                # D is the prior depth from SPM (depths[i])
                # Use multi-view consistency weighting if available
                uncertainty = compute_uncertainty(depths[i], rays, current_poses, intrinsics_K)
                weight = softmin(uncertainty)
                
                # Huber loss on normalized depth difference
                depth_diff = abs(rendered_depths - depths[i]) / (rendered_depths + depths[i] + epsilon)
                depth_diff = max(depth_diff - epsilon, 0)
                loss_e += huber_loss(depth_diff) * weight
            
            # Total Loss
            total_loss = loss_c + gamma * loss_e
            
            # Backpropagate
            # Update NeRF weights
            nerf_weights -= nerf_lr * gradient(nerf_weights, total_loss)
            
            # Update Delta Poses (with warmup LR)
            current_pose_lr = pose_lr_schedule.get_lr(sr_iter)
            for i in range(N):
                delta_poses[i] -= current_pose_lr * gradient(delta_poses[i], total_loss)
                
        # Output of SRM: Refined Poses and Depths
        refined_poses = []
        refined_depths = []
        for i in range(N):
            refined_poses.append(delta_poses[i] * poses[i])
            # Re-render depth for refined poses to get refined depth map
            rays = cast_rays(video_frames[i], refined_poses[i], intrinsics_K)
            _, refined_depths.append(render_nerf_depth(rays, nerf_weights))
            
        # --- SPM Fine-tuning Step ---
        # Fine-tune f_d and f_p using distillation loss
        for sp_iter in range(500): # S_p = 500
            loss_pt = 0.0
            for i in range(N):
                # Predict depth and relative pose using current SPM
                pred_depth = f_d(video_frames[i])
                if i > 0:
                    rel_pose = f_p(video_frames[i-1], video_frames[i])
                else:
                    rel_pose = IdentityMatrix()
                    
                # Distillation Loss: Compare pred_depth with refined_depths[i]
                # L_r = 1 - SSIM(D, D_hat) + 0.1 * XOR_boundary_loss
                ssim_term = 1 - ssim(pred_depth, refined_depths[i])
                boundary_loss = compute_boundary_xor(pred_depth, refined_depths[i])
                loss_r = ssim_term + 0.1 * boundary_loss
                
                # Photometric Loss (reconstruction)
                # Warp source views using predicted pose and depth
                warped_images = warp_views(video_frames, pred_depth, rel_pose, intrinsics_K)
                loss_p = photometric_loss(video_frames[i], warped_images)
                
                # Smoothness Loss
                loss_s = smoothness_loss(pred_depth, video_frames[i])
                
                loss_pt += loss_p + loss_r + 1e-3 * loss_s
            
            # Backpropagate to SPM weights
            f_d -= sp_lr * gradient(f_d, loss_pt)
            f_p -= sp_lr * gradient(f_p, loss_pt)
            
        # Update global poses and depths for next alternation
        poses = refined_poses
        depths = refined_depths
        
    return nerf_weights, poses
```

### Edge Cases and Pitfalls
*   **Dynamic Objects:** SMDE is susceptible to dynamic objects. The distilling strategy in SPM helps mitigate this, but severe dynamics may still degrade performance [S1].
*   **View-Dependent Appearances:** Can degrade SMDE performance. The distilling strategy addresses this [S1].
*   **Non-Convex Optimization:** Joint optimization of pose and NeRF is highly non-convex. Poor initialization can lead to suboptimal solutions. Using SPM as a prior and warmup learning for pose refinement helps converge to the global minimum [S1].
*   **Imprecise Priors:** Depth priors from SPM are not precise. Strict alignment with priors can mislead NeRF. The error-tolerant regularization ($L_e$) with Huber loss and tolerance $\epsilon$ prevents this [S1].
*   **Uncertainty:** Depth estimates can be unreliable. Multi-view consistency check computes uncertainty $U_t$ and uses Softmin weighting to mitigate the effect of unreliable estimates in loss functions [S1].

## Operating characteristics
*   **Time Complexity:** Training takes 150K-200K total iterations, costing 4.0-6.4 hours on a single RTX 3090 GPU [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Scaling:** The method is designed for monocular videos. The number of iterations scales with the number of frames [S1].
*   **Strengths:** Resilient to imprecise camera poses and lack of explicit 3D supervision. Uses error-tolerant regularization to handle noisy depth priors. Alternating algorithm synergistically boosts SPM and SRM [S1].
*   **Limitations:** Relies on the quality of the pretrained SPM. Susceptible to dynamic objects and view-dependent appearances if not properly handled by distilling [S1].
*   **When to use:** When camera poses are unknown and only monocular video is available. When high-quality depth priors are not available from other sources [S1].
*   **When not to use:** When known camera poses are available (standard NeRF training is more efficient). When the scene contains significant dynamic objects that cannot be handled by the distilling strategy [S1].

## Background
AltNeRF was proposed in the paper "AltNeRF: Learning Robust Neural Radiance Field via Alternating Depth-Pose Optimization" presented at the Thirty-Eighth AAAI Conference on Artificial Intelligence (AAAI-24) [S1]. It addresses the challenges of existing NeRF approaches that encounter suboptimal outcomes due to the lack of explicit 3D supervision and imprecise camera poses [S1]. The framework builds upon Self-supervised Monocular Depth Estimation (SMDE) and Neural Radiance Fields (NeRF) [S1]. It introduces an alternating algorithm to harmonize NeRF outputs with SMDE, enhancing the integrity of depth priors and progressively refining NeRF representations [S1].

## Sources
[S1] AltNeRF: Learning Robust Neural Radiance Field via Alternating Depth-Pose Optimization, https://doi.org/10.1609/aaai.v38i6.28360, fetched 2026-10-26
