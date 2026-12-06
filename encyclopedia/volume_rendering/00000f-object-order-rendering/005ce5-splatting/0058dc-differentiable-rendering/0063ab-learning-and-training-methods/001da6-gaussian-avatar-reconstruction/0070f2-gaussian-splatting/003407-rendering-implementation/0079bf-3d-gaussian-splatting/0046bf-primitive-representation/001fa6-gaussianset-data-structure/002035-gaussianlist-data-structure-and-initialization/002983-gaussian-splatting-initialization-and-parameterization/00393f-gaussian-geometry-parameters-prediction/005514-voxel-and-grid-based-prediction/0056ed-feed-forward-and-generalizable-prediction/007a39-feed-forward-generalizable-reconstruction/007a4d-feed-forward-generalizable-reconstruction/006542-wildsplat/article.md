# WildSplat

Also called: WildSplat: Feedforward Gaussian Splatting from Unposed In-the-Wild Images

## Overview
WildSplat is a feedforward 3D Gaussian Splatting framework designed for appearance-conditioned novel-view synthesis from sparse, unposed, in-the-wild images [S1]. It solves the problem of inconsistent photometric conditions (varying lighting, weather, or season) that typically cause existing feedforward methods to entangle geometry with illumination [S1]. Unlike standard 3D Gaussian Splatting which requires per-scene optimization, or other feedforward methods that assume photometric consistency, WildSplat explicitly decouples geometry from appearance using a dual-branch architecture, allowing it to reconstruct appearance-invariant 3D structure while rendering target appearance conditioned on a reference image [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ context images $\{I_i\}_{i=1}^N$ and one reference image $I_{ref}$ [S1].
*   **Outputs:** A 3D Gaussian representation $\mathcal{G}$, conditioned spherical harmonics coefficients $\mathcal{C}_{ref}$, and camera poses $\{p_i\}$ for the context views [S1].
*   **Rendering:** The model renders novel views $\{\hat{I}_i\}$ using tile-based differentiable rasterization $\mathcal{R}$ of 3D Gaussian Splatting, given $\mathcal{G}$, $\mathcal{C}_{ref}$, and target camera poses $\{p_i\}$ [S1].

**Data Structures:**
The Gaussian set $\mathcal{G}$ consists of $G$ Gaussians with the following attributes [S1]:
*   Positions: $\mu \in \mathbb{R}^{G \times 3}$
*   Rotations: $q \in \mathbb{R}^{G \times 4}$ (quaternions)
*   Scales: $s \in \mathbb{R}^{G \times 3}$
*   Opacities: $\alpha \in \mathbb{R}^G$

The conditioned appearance $\mathcal{C}_{ref} \in \mathbb{R}^{G \times 3 \times (k+1)}$ contains spherical harmonics coefficients of degree $k$, conditioned on the reference image $I_{ref}$ [S1].

**Algorithm Steps:**

1.  **Geometry Branch (Appearance-Invariant Structure):**
    *   Process each of the $N$ context images $I_i$ independently through a DINOv2-based geometry encoder $E_{geo}$ to yield dense patch-level tokens $T_i^{(0)} = E_{geo}(I_i) \in \mathbb{R}^{P \times D}$ [S1].
    *   Concatenate learnable camera tokens $C_i \in \mathbb{R}^{5 \times D}$ with the patch tokens $T_i^{(0)}$ [S1].
    *   Refine the combined tokens through $L$ alternating attention blocks. Let $T_i^{(k)}$ and $C_i^{(k)}$ denote the patch and camera tokens after the $k$-th layer [S1].
    *   Extract and aggregate multi-scale representations from a subset of transformer layers $\mathcal{K} = \{l_1, \dots, l_K\}$ to form content features $\mathbf{F}_{content}$, which serve as the geometric scaffold [S1].
    *   Predict Gaussian geometry $\mathcal{G}$ ($\mu, q, s, \alpha$) and camera poses $\{p_i\}$ from these features [S1].

2.  **Appearance Branch (Target Appearance Injection):**
    *   Extract local dense appearance tokens $T_{ref} \in \mathbb{R}^{P_a \times D}$ from the reference image $I_{ref}$ using an appearance encoder [S1].
    *   **Global Pre-modulation:** To prevent the original photometric properties of $\mathbf{F}_{content}$ from interfering with the target appearance, apply an AdaLN-Zero layer [G] to the global descriptor $T_{[CLS]}$ of the content features. Decode $T_{[CLS]}$ into scale $\gamma$, shift $\beta$, and adaptive gating $\eta$ [S1]. Modulate the content features:
        $$ \tilde{T}_i^{(k)} = \gamma \cdot \text{LayerNorm}(\mathbf{F}_{content}) + \beta $$
        (Note: The source specifies the modulation parameters $\gamma, \beta, \eta$ are derived from $T_{[CLS]}$ and used to shift features into the target appearance domain [S1]. The exact formula for $\tilde{T}$ involves these parameters applied to the normalized content features).
    *   **Cross-Attention:** Use the modulated features $\tilde{T}_i^{(k)}$ as queries ($Q$) and the reference tokens $T_{ref}$ as keys ($K$) and values ($V$) to aggregate condition-specific details [S1].
    *   Decode the attended features to produce the conditioned spherical harmonics coefficients $\mathcal{C}_{ref}$ [S1].

3.  **Geometry-Guided View Sampling (Training):**
    *   Construct an overlap matrix $S$ and a scale matrix $R$ using Structure-from-Motion (SfM) points to quantify the ratio of shared 3D points and minimum depth ratio between views [S1].
    *   Filter valid view pairs where $S \ge \tau_s$ and $R \ge \tau_r$ [S1].
    *   Select starting rows $C$ where the sum of valid columns $> \tau_n$ [S1].
    *   Initialize a queue with a uniform sample from $C$. Iteratively pop a view $u$, sample up to $K$ neighbors from valid unvisited views, push to queue, and add to index set $\mathcal{I}$ until $N$ views are selected [S1]. This mitigates failures in varying focal lengths where minor pose shifts alter captured content [S1].

4.  **Joint Multi-Reference Supervision (Training):**
    *   Randomly sample $M$ images $\{I_m\}$ from the batch as target references [S1].
    *   Extract conditioned appearance $\{\mathcal{C}_{ref,m}\}$ for each reference [S1].
    *   Render images $\{\hat{I}_m\}$ conditioned on their respective appearance using the shared geometry $\mathcal{G}$ and poses $\{p_i\}$ [S1].
    *   Apply color jittering to input images and random cropping to references prior to feature extraction to prevent appearance leakage [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def wildsplat_forward(context_images, reference_image):
    """
    Performs a single forward pass of WildSplat.
    
    Args:
        context_images: List of N context images {I_i}.
        reference_image: Single reference image I_ref.
        
    Returns:
        gaussian_set: 3D Gaussian parameters (mu, q, s, alpha).
        c_ref: Conditioned spherical harmonics coefficients.
        poses: Camera poses {p_i} for context images.
    """
    # 1. Geometry Branch
    # Encode context images
    patch_tokens = []
    for I_i in context_images:
        T_i_0 = dino_v2_encoder(I_i) # E_geo
        patch_tokens.append(T_i_0)
        
    # Initialize camera tokens
    camera_tokens = [learnable_camera_tokens for _ in range(len(context_images))]
    
    # Refine through L attention blocks
    for k in range(L):
        combined_tokens = [concat(T, C) for T, C in zip(patch_tokens, camera_tokens)]
        # Attention blocks update T and C
        patch_tokens, camera_tokens = attention_blocks(combined_tokens)
        
    # Extract content features from specific layers K
    F_content = extract_multi_scale_features(patch_tokens, layers=K)
    
    # Predict geometry and poses
    gaussian_set, poses = geometry_decoder(F_content)
    
    # 2. Appearance Branch
    # Encode reference image
    T_ref = appearance_encoder(reference_image)
    
    # Global pre-modulation using AdaLN-Zero
    T_CLS = global_descriptor(F_content)
    gamma, beta, eta = adaln_zero(T_CLS)
    
    # Modulate content features
    F_content_norm = layer_norm(F_content)
    T_modulated = gamma * F_content_norm + beta
    
    # Cross-attention to inject appearance
    # Q = T_modulated, K = V = T_ref
    attended_features = cross_attention(T_modulated, T_ref, T_ref)
    
    # Decode conditioned appearance
    c_ref = appearance_decoder(attended_features)
    
    return gaussian_set, c_ref, poses

def wildsplat_render(gaussian_set, c_ref, poses, target_cameras):
    """
    Renders novel views using the predicted Gaussians and conditioned appearance.
    
    Args:
        gaussian_set: 3D Gaussian parameters.
        c_ref: Conditioned spherical harmonics coefficients.
        poses: Camera poses.
        target_cameras: Camera parameters for the views to render.
        
    Returns:
        rendered_images: List of rendered images.
    """
    rendered_images = []
    for cam in target_cameras:
        # Tile-based differentiable rasterization
        img = rasterize_3dgs(gaussian_set, c_ref, cam)
        rendered_images.append(img)
    return rendered_images

def geometry_guided_view_sampling(sfm_points, num_views, K, tau_s, tau_r, tau_n):
    """
    Selects N context views based on overlap and scale consistency.
    
    Args:
        sfm_points: Structure from Motion points.
        num_views: Number of views to select (N).
        K: Max neighbors to sample.
        tau_s: Overlap threshold.
        tau_r: Scale threshold.
        tau_n: Minimum valid connections threshold.
        
    Returns:
        selected_indices: List of selected view indices.
    """
    # Construct overlap matrix S and scale matrix R
    S = compute_overlap_matrix(sfm_points)
    R = compute_scale_matrix(sfm_points)
    
    # Filter valid pairs
    valid_mask = (S >= tau_s) & (R >= tau_r)
    
    # Select starting rows
    valid_rows = [i for i in range(len(S)) if sum(valid_mask[i]) > tau_n]
    
    # Initialize queue
    queue = [random.choice(valid_rows)]
    selected_indices = set(queue)
    
    while len(selected_indices) < num_views and queue:
        u = queue.pop(0)
        # Sample up to K neighbors from valid unvisited views
        candidates = [v for v in range(len(valid_mask[u])) 
                      if valid_mask[u][v] and v not in selected_indices]
        sampled = random.sample(candidates, min(K, len(candidates)))
        
        for v in sampled:
            queue.append(v)
            selected_indices.add(v)
            
    return list(selected_indices)
```

**Parameters:**
*   Loss balancing weights: $\lambda_1 = 10$ (pose), $\lambda_2 = 1.0$ (MSE), $\lambda_3 = 0.05$ (SSIM), $\lambda_4 = 0.05$ (LPIPS) [S1].
*   Thresholds for view sampling ($\tau_s, \tau_r, \tau_n$) and neighbor count $K$ are predefined but exact values are not specified in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Varying Focal Lengths:** Standard sampling relying on camera extrinsics fails on in-the-wild datasets where minor pose shifts alter captured content due to varying focal lengths. Mitigated by overlap-based sampling using SfM points [S1].
*   **Feature Entanglement:** Content features from the geometry branch retain original photometric properties, potentially interfering with target appearance conditioning. Mitigated by global pre-modulation using AdaLN-Zero to shift features into the target appearance domain [S1].

## Operating characteristics
*   **Time Complexity:** Single forward pass, significantly faster than per-scene optimization methods like NeRF-W or GS-W [S1].
*   **Memory Complexity:** Depends on the number of Gaussians $G$ and the feature dimensions of the DINOv2 encoder and transformer layers [S1].
*   **Performance:**
    *   On MegaScenes with 12 views: PSNR 19.20, SSIM 0.683, LPIPS 0.210 [S1].
    *   On Phototourism with 12 views: PSNR 21.47, SSIM 0.788, LPIPS 0.137 [S1].
*   **Strengths:** Handles sparse, unposed, in-the-wild images; decouples geometry from appearance; enables appearance editing [S1].
*   **Limitations:** Requires SfM points for view sampling during training; performance may degrade if overlap is insufficient [S1].

## Background
WildSplat was introduced by Zhang et al. in 2024 [S1]. It is the first feedforward 3D Gaussian Splatting framework capable of appearance-conditioned novel-view synthesis for unposed in-the-wild images [S1]. It addresses the limitations of optimization-based methods (which require precomputed poses and dense images) and existing feedforward methods (which assume photometric consistency) [S1].

## Sources
[S1] WildSplat: Feedforward Gaussian Splatting from Unposed In-the-Wild Images, https://doi.org/10.1007/978-3-032-37324-3_2, fetched 2026-10-29
