# WildSplat
## Overview
WildSplat is a feedforward 3D Gaussian Splatting framework designed for appearance-conditioned novel-view synthesis from sparse, unposed, in-the-wild images [S1]. It solves the problem of inconsistent photometric conditions by explicitly decoupling geometry from appearance, allowing the model to reconstruct a consistent 3D structure while rendering it under the appearance of a designated reference image [S1]. Unlike optimization-based methods that require precomputed poses and dense inputs, or existing feedforward methods that assume photometric consistency, WildSplat operates in a single forward pass on sparse, unposed inputs [S1].
## How it works
**Inputs and Outputs:**
The model takes a set of $N$ context images $\{I_i\}_{i=1}^N$ and a single reference image $I_{ref}$ [S1]. It outputs:
1. A set of 3D Gaussian primitives $\mathcal{G}$ with positions $\mu \in \mathbb{R}^{G \times 3}$, rotations $q \in \mathbb{R}^{G \times 4}$, scales $s \in \mathbb{R}^{G \times 3}$, and opacities $\alpha \in \mathbb{R}^G$, where $G$ is the number of Gaussians [S1].
2. Conditioned spherical harmonics coefficients $\mathcal{C}_{ref} \in \mathbb{R}^{G \times 3 \times (k+1)}$ of degree $k$, conditioned on $I_{ref}$ [S1].
3. Camera poses $\{p_i\}$ for the context images [S1].

**Data Structures:**
*   **Patch Tokens:** $T_i^{(0)} = E_{geo}(I_i) \in \mathbb{R}^{P \times D}$, where $P$ is the number of patches and $D$ is the feature dimension [S1].
*   **Camera Tokens:** Learnable tokens $C_i \in \mathbb{R}^{5 \times D}$ concatenated with patch tokens [S1].
*   **Content Features:** Aggregated multi-scale representations $\mathbf{F}_{content}$ extracted from the geometry branch, serving as the geometric scaffold [S1].
*   **Reference Tokens:** $T_{ref} \in \mathbb{R}^{P_a \times D}$, local dense appearance tokens from the reference image, where $P_a$ is the number of patches [S1].
*   **Global Descriptor:** $T_{[CLS]}$, the global descriptor from the transformer encoder [S1].

**Algorithm Steps:**
1.  **Geometry Branch (Appearance-Invariant Structure):** Process each context image $I_i$ independently using a DINOv2-based geometry encoder $E_{geo}$ to obtain initial patch tokens $T_i^{(0)}$ [S1]. Concatenate learnable camera tokens $C_i$ with $T_i^{(0)}$ [S1]. Refine the combined tokens through $L$ alternating attention blocks to get $T_i^{(k)}$ and $C_i^{(k)}$ [S1]. Extract and aggregate multi-scale representations from a subset of transformer layers $\mathcal{K} = \{l_1, \dots, l_K\}$ to form the content features $\mathbf{F}_{content}$ [S1]. Predict Gaussian geometry $\mathcal{G}$ and camera poses $\{p_i\}$ from the refined features [S1].
2.  **Appearance Branch (Target Appearance Injection):** Extract features from the reference image $I_{ref}$ to obtain reference tokens $T_{ref}$ [S1]. Decode $T_{[CLS]}$ using an AdaLN-Zero layer into scale $\gamma$, shift $\beta$, and adaptive gating $\eta$ [S1]. Modulate the content features to shift them into the target appearance domain:
    $$ \tilde{\mathbf{T}}_i^{(k)} = \gamma \odot \mathbf{F}_{content} + \beta $$
    [S1]. Use the modulated content features $\tilde{\mathbf{T}}_i^{(k)}$ as queries ($Q$) and the reference tokens $T_{ref}$ as keys ($K$) and values ($V$) in a cross-attention mechanism to aggregate condition-specific appearance details [S1]. Decode the attended features to produce the conditioned spherical harmonics coefficients $\mathcal{C}_{ref}$ [S1].
3.  **Conditioned Rasterization:** Render novel views using tile-based differentiable rasterization $\mathcal{R}$ of 3D Gaussian Splatting [S1]:
    $$ \{\hat{I}_i\} = \mathcal{R}(\mathcal{G}, \mathcal{C}_{ref}, \{p_i\}) $$
    where $\{\hat{I}_i\}$ are the predicted outputs [S1].
4.  **Geometry-Guided View Sampling (Training Data Selection):** Construct an overlap matrix $S$ and a scale matrix $R$ using Structure-from-Motion (SfM) points [S1]. Filter valid view pairs where $S \ge \tau_s$ and $R \ge \tau_r$ [S1]. Select starting rows $C$ where the sum of valid columns $> \tau_n$ [S1]. Initialize a queue with a uniform sample from $C$ [S1]. Iteratively pop a view $u$, sample up to $K$ neighbors from valid unvisited views, push to the queue, and add to the index set $\mathcal{I}$ until $N$ views are selected [S1].
5.  **Joint Multi-Reference Supervision:** Randomly sample $M$ images $\{I_m\}$ from the batch as target references [S1]. Extract conditioned appearance $\{\mathcal{C}_{ref,m}\}$ for each reference [S1]. Render images $\{\hat{I}_m\}$ conditioned on their respective appearance [S1]. Supervise with photometric loss [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def wildsplat_forward(context_images, ref_image, geo_encoder, appearance_encoder, 
                      attention_blocks, adaln_zero, cross_attn, geo_head, pose_head, color_head,
                      C_learnable, P, D):
    # 1. Geometry Branch
    patch_tokens_list = []
    for img in context_images:
        tokens = geo_encoder(img).reshape(-1, D)  # (P, D)
        patch_tokens_list.append(tokens)
        
    refined_tokens_list = []
    refined_camera_tokens_list = []
    for tokens in patch_tokens_list:
        combined = concatenate_along_axis([tokens, C_learnable], axis=0)  # (P+5, D)
        for block in attention_blocks:
            combined = block(combined)
        refined_tokens_list.append(combined[:P, :])
        refined_camera_tokens_list.append(combined[P:, :])
        
    content_features = stack_along_axis(refined_tokens_list, axis=0)  # (N, P, D)
    geometry = geo_head(content_features)
    poses = pose_head(stack_along_axis(refined_camera_tokens_list, axis=0))
    
    # 2. Appearance Branch
    ref_tokens = appearance_encoder(ref_image).reshape(-1, D)  # (Pa, D)
    t_cls = content_features[:, 0, :]  # (N, D)
    
    gamma, beta, eta = adaln_zero(t_cls)  # (N, D) each
    gamma = gamma.reshape(N, 1, D)
    beta = beta.reshape(N, 1, D)
    
    modulated_features = gamma * content_features + beta
    attended_features = cross_attn(query=modulated_features, key=ref_tokens, value=ref_tokens)
    c_ref = color_head(attended_features)
    
    # 3. Rasterization
    # Standard tile-based differentiable rasterization of 3D Gaussians
    # For each pixel, sort overlapping Gaussians by depth, compute coverage and color via alpha blending
    rendered_images = standard_3dgs_rasterize(geometry, c_ref, poses)
    
    return rendered_images, geometry, c_ref, poses

def compute_loss(rendered_images, ground_truth_images, poses, gt_poses):
    l_mse = mean_squared_error(rendered_images, ground_truth_images)
    # Standard structural similarity loss
    l_ssim = structural_similarity_loss(rendered_images, ground_truth_images)
    # Standard learned perceptual image patch similarity loss
    l_lpips = learned_perceptual_similarity_loss(rendered_images, ground_truth_images)
    l_rgb = 1.0 * l_mse + 0.05 * l_ssim + 0.05 * l_lpips
    l_pose = mean_squared_error(poses, gt_poses)
    total_loss = l_rgb + 10.0 * l_pose
    return total_loss
```

**Parameters:**
*   $\lambda_1 = 10$ (pose loss weight) [S1].
*   $\lambda_2 = 1.0$ (MSE loss weight) [S1].
*   $\lambda_3 = 0.05$ (SSIM loss weight) [S1].
*   $\lambda_4 = 0.05$ (LPIPS loss weight) [S1].
*   Thresholds $\tau_s, \tau_r, \tau_n$ for view sampling are predefined [S1].

**Edge Cases and Pitfalls:**
*   **Varying Focal Lengths:** Standard sampling relying on camera extrinsics fails on in-the-wild datasets with varying focal lengths, where minor pose shifts alter captured content [S1].
*   **Photometric Interference:** Content features from the geometry branch retain original photometric properties, potentially interfering with target appearance conditioning [S1].
## Operating characteristics
*   **Time Complexity:** Single forward pass, enabling real-time novel view synthesis without per-scene optimization [S1].
*   **Memory Complexity:** Depends on the number of Gaussians $G$ and the number of context images $N$ [S1].
*   **Measured Performance:**
    *   On MegaScenes with 12 views: PSNR 19.20, SSIM 0.683, LPIPS 0.210 [S1].
    *   On Phototourism with 12 views: PSNR 21.47, SSIM 0.788, LPIPS 0.137 [S1].
*   **Strengths:** Handles sparse, unposed, in-the-wild images; decouples geometry and appearance; no per-scene optimization required [S1].
*   **When to Use:** When fast, appearance-conditioned novel view synthesis is needed from sparse, unposed, in-the-wild image collections [S1].
## Background
WildSplat was introduced by X. Zhang et al. in 2024 [S1]. It is the first feedforward 3D Gaussian Splatting framework capable of appearance-conditioned novel-view synthesis for unposed in-the-wild images [S1]. The method addresses the limitations of existing feedforward frameworks that struggle to disentangle 3D geometry from illumination changes in in-the-wild photo collections [S1]. It builds on the VGGT-like architecture and DINOv2 for feature extraction, and uses AdaLN-Zero for modulation [S1].
## Sources
[S1] WildSplat: Feedforward Gaussian Splatting from Unposed In-the-Wild Images, https://doi.org/10.1007/978-3-032-37324-3_2, fetched 2026-10-29
