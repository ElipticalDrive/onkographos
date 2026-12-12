# DäRF

Also called: Monocular Depth Adaptation for boosting Radiance Fields from Sparse Input Views

## Overview
DäRF is a framework for robust few-shot NeRF reconstruction that combines NeRF with monocular depth estimation (MDE) through online complementary training [S1, unofficial]. It adapts the MDE network to NeRF's absolute scaling and multiview consistency while using MDE's geometry prior to regularize NeRF [S1, unofficial]. Unlike SCADE [50], which applies pretrained MDE only to seen views and uses probabilistic modeling for uncertainty, DäRF jointly optimizes NeRF and MDE at a specific scene and distills the monocular depth prior to NeRF at both seen and unseen views [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of sparse input RGB images $S = \{I_i\}$ with known camera poses; a pretrained MDE network $G_\phi$ (initially frozen, then adapted); a NeRF representation $F_\theta$ [S1, unofficial].
*   **Outputs:** Optimized NeRF parameters $\theta$ and adapted MDE parameters $\phi$; rendered images and depth maps for seen and unseen viewpoints [S1, unofficial].

**Data Structures:**
*   **NeRF ($F_\theta$):** Standard MLP taking 3D coordinate $x \in \mathbb{R}^3$ and viewing direction $d \in \mathbb{R}^2$, outputting color $\mathbf{c}$ and density $\sigma$ [S1, unofficial].
*   **MDE Network ($G_\phi$):** Takes an RGB image $I$, outputs a relative depth map $D^*$ [S1, unofficial].
*   **Ray Sampling:** Points $x_t$ sampled along rays $r$ from camera poses in $S$ [S1, unofficial].

**Numbered Steps:**
1.  **Ray Casting and Rendering:** For each input image $I_i$ and novel viewpoint, cast rays [S1, unofficial]. Sample points $x_t$ along rays [S1, unofficial]. Query $F_\theta$ to get density $\sigma_t$ and color $\mathbf{c}_t$ [S1, unofficial]. Render color $C$ and depth $D$ using volume rendering [S1, unofficial].
2.  **Monocular Depth Extraction:** Pass input image $I_i$ through $G_\phi$ to get relative depth $D^*$ [S1, unofficial]. For novel views, pass rendered color image through $G_\phi$ to get $D^*$ [S1, unofficial].
3.  **Patch-wise Scale-Shift Fitting:** To align relative depth $D^*$ with rendered metric depth $D$, compute local scale $w$ and shift $q$ for each image patch [S1, unofficial]. Global fitting fails due to depth differences between objects; patch-wise fitting handles local consistency [S1, unofficial].
    *   For a patch $p$, solve for $w_p, q_p$ minimizing:
        $$ \min_{w_p, q_p} \sum_{j \in p} \| w_p D^*_j + q_p - D_j \|^2 $$
    *   Apply stop-gradient $\text{sg}(\cdot)$ to $D$ or $D^*$ during this optimization to prevent gradient flow from NeRF loss to MDE during alignment calculation [G].
4.  **Confidence Modeling:** Verify accurate depth information to handle ambiguity (e.g., relative depths not being multiview-consistent, convexity problems) [S1, unofficial]. [G] Typically involves computing a confidence mask based on the residual error between aligned depth and rendered depth, or geometric consistency checks across views.
5.  **Depth Consistency Loss:** Compute loss between aligned MDE depth and rendered depth [S1, unofficial].
    $$ L_{depth} = \sum_{p} \sum_{j \in p} \text{Confidence}_{j} \| (w_p D^*_j + q_p) - D_j \|_1 $$
    where $\text{Confidence}_{j}$ is derived from the confidence modeling step [S1, unofficial].
6.  **Joint Optimization:** Update both $\theta$ and $\phi$ using the combined loss (color loss + depth loss) [S1, unofficial]. This adapts MDE to produce multiview-consistent geometry aligned with NeRF [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_darf(input_images, camera_poses, nerf_model, mde_network, num_epochs):
    for epoch in range(num_epochs):
        for image, pose in zip(input_images, camera_poses):
            # 1. Ray casting and rendering
            rays = cast_rays(pose)
            points = sample_points_along_rays(rays)
            density, color = nerf_model(points, rays.directions)
            rendered_color, rendered_depth = volume_render(color, density)
            
            # 2. Monocular depth extraction
            mde_depth = mde_network(image)
            rendered_mde_depth = mde_network(rendered_color)
            
            # 3. Patch-wise scale-shift fitting
            aligned_mde_depth = apply_patchwise_scale_shift(mde_depth, rendered_depth)
            aligned_mde_depth = stop_gradient(aligned_mde_depth)
            
            # 4. Confidence modeling
            confidence_mask = compute_confidence(aligned_mde_depth, rendered_depth)
            
            # 5. Depth consistency loss
            depth_loss = compute_l1_loss(aligned_mde_depth, rendered_depth, confidence_mask)
            color_loss = compute_color_loss(rendered_color, ground_truth_color)
            total_loss = color_loss + depth_loss
            
            # 6. Joint optimization
            update_parameters(nerf_model, mde_network, total_loss)
```

**Parameters:**
*   Patch size for scale-shift fitting: Not given in the sources. [S1, unofficial]
*   Learning rates for $\theta$ and $\phi$: Not given in the sources. [S1, unofficial]

**Edge Cases and Pitfalls:**
*   **Global Alignment Failure:** Using global scale-shift fitting fails if dominant objects skew statistics [S1, unofficial].
*   **Ambiguity:** MDE may produce inconsistent depths across views; addressed by joint optimization and confidence modeling [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Measured Performance:** Achieves state-of-the-art results quantitatively and qualitatively on real-world indoor and outdoor scene datasets for few-shot NeRF optimization [S1, unofficial].
*   **Strengths:** Robust geometry reconstruction and artifact removal in both unseen and seen viewpoints; adapts MDE to NeRF's absolute scaling; handles ambiguity via patch-wise fitting and joint optimization [S1, unofficial].
*   **Limitations:** Requires joint optimization of two networks; relies on pretrained MDE quality [S1, unofficial].
*   **When to use:** Few-shot NeRF reconstruction where sparse input views lead to ambiguity and artifacts [S1, unofficial].
*   **When not to use:** Not given in the sources. [S1, unofficial]

## Background
DäRF was proposed to address the challenges of using MDE with NeRF, specifically ambiguity problems exhibited by monocular depths [S1, unofficial]. It builds on the idea that MDE networks have strong generalization capability [S1, unofficial]. Unlike SCADE [50], which uses probabilistic modeling to handle MDE uncertainty, DäRF directly removes ambiguity by finetuning MDE with canonical geometry captured by NeRF [S1, unofficial]. The method was evaluated on real-world indoor and outdoor scene datasets [S1, unofficial].

## Sources
[S1] DaRF: Boosting Radiance Fields from Sparse Inputs with Monocular Depth Adaptation, https://doi.org/10.48550/arxiv.2305.19201, fetched 2026-10-29 (unofficial)
