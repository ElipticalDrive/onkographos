# Mini-Splatting

Also called: Constrained Gaussian Representation, Hard-constrained 3DGS, Mixed Integer 3DGS, Representing Scenes with a Constrained Number of Gaussians

## Overview
Mini-Splatting is a resource-efficient training and rendering framework for 3D Gaussian Splatting that explicitly constrains the total number of Gaussians to a hard limit $N_{max}$ [S1, unofficial][S2]. It solves the problem of inefficient spatial distribution in vanilla 3DGS, which suffers from "overlapping" and "under-reconstruction" phenomena that limit rendering speed and quality [S2]. Unlike its siblings [C3DGS](9184-c3dgs.md) and [CompGS](18575-compgs.md), which focus on quantization or structural pruning, Mini-Splatting pivots from direct simplification to spatial reorganization, leveraging both screen-space and world-space information to densify around objects and sparsify redundant areas [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians $\{G_i\}_{i=1}^{N_{init}}$ initialized from SfM points [G], with attributes $\mathbf{p}_i, \mathbf{q}_i, \mathbf{s}_i, \alpha_i, \mathbf{c}_{i, lm}$ [G].
*   **Output:** A constrained set of $N_{max}$ Gaussians optimized for visual fidelity and rendering efficiency [S2].

**Data Structures:**
The method maintains a fixed-size array of $N_{max}$ Gaussian entities [S1, unofficial]. Each entity stores:
*   $\mathbf{p}_i \in \mathbb{R}^3$: Position.
*   $\mathbf{q}_i \in \mathbb{R}^4$: Normalized quaternion for rotation.
*   $\mathbf{s}_i \in \mathbb{R}^3$: Scale.
*   $\alpha_i \in [0, 1]$: Opacity.
*   $\mathbf{c}_{i, lm}$: Spherical Harmonic coefficients [G].

**Algorithm Steps:**
The optimization runs for a total of $T_{total}$ steps (typically 30K) [S2]. The process is divided into densification and simplification phases [S2].

1.  **Initialization:** Initialize Gaussians from SfM points [G]. Set $N_{max}$ as the target count.
2.  **Densification Phase ($t < T_{dens}$):**
    *   **Blur Split:** Detect blurring areas in the rendered image [S2]. Split Gaussians located in these regions to increase local density [S2, S4]. This refines Gaussians in blurred regions [S4].
    *   **Depth Reinitialization:** Use merged depth points to reinitialize scene geometry and Gaussian positions [S2, S4]. Specifically, calculate new depth points from the mid-point of ray intersections with Gaussian ellipsoids to ensure geometric accuracy and avoid artifacts from alpha blending [S4].
    *   **Constraint:** During this phase, view-dependent colors (SH coefficients) are disabled to save resources, as they barely enhance densification [S2, S5].
3.  **Simplification Phase ($t \ge T_{dens}$):**
    *   **Intersection Preserving:** Retain only Gaussians that have the maximal impact on the rendered image, discarding redundant overlaps [S2, S4].
    *   **Sampling:** Sample points to preserve both the underlying geometric structure and the original rendering quality, reducing complexity [S2, S4].
    *   **Count Control:** The total Gaussian count is kept constant at $N_{max}$ by balancing splits and prunes/samples [S1, unofficial].
4.  **SH Enhancement:** After simplification (e.g., at iteration 15K), enable and increase the SH level to restore view-dependent colors [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mini_splatting_training(gaussians, images, cameras, N_max, T_total=30000, T_dens=15000, T_simp=20000):
    """
    Optimizes 3D Gaussians under a hard constraint N_max.
    """
    # Initialize Gaussians from SfM points [G]
    current_count = len(gaussians)
    
    for t in range(1, T_total + 1):
        # 1. Render and Compute Loss
        rendered_img = rasterize(gaussians, cameras)
        loss = compute_loss(rendered_img, images[t])
        
        # 2. Backpropagate Gradients
        if t < T_dens:
            disable_sh_gradients(gaussians)
        else:
            enable_sh_gradients(gaussians)
        optimize_step(gaussians, loss)
        
        # 3. Densification (until T_dens)
        if t < T_dens:
            # Blur Split: Split Gaussians in blurred regions
            blurred_mask = detect_blur(rendered_img, cameras)
            gaussians = blur_split(gaussians, blurred_mask)
            
            # Depth Reinitialization: Reposition based on depth mid-points
            depth_points = compute_depth_midpoints(gaussians, cameras)
            gaussians = reinitialize_depth(gaussians, depth_points)
            
            # Prune least important to maintain N_max if exceeded
            gaussians = prune_least_important(gaussians, N_max)
            
        # 4. Simplification (at T_dens and T_simp)
        if t == T_dens or t == T_simp:
            # Intersection Preserving: Keep high-impact Gaussians
            impact_scores = compute_visual_impact(gaussians, cameras)
            gaussians = retain_high_impact(gaussians, impact_scores, N_max)
            
            # Sampling: Preserve geometric structure
            gaussians = sample_gaussians(gaussians, N_max)
            
        # 5. SH Enhancement (after T_dens)
        if t == T_dens:
            increase_sh_degree(gaussians)
            
        # Final count enforcement
        assert len(gaussians) == N_max

# Standard helper operations
def rasterize(gaussians, cameras): return standard_3dgs_rasterizer(gaussians, cameras)
def compute_loss(rendered, target): return mean_squared_error(rendered, target)
def optimize_step(gaussians, loss): apply_adam_optimizer(gaussians, loss)
def disable_sh_gradients(gaussians): zero_gradients(gaussians.SH_coefficients)
def detect_blur(img, cameras): return compute_gradient_magnitude(img) > blur_threshold
def blur_split(gaussians, mask): return split_gaussians_in_regions(gaussians, mask)
def compute_depth_midpoints(gaussians, cameras): return ray_ellipsoid_intersection_midpoints(gaussians, cameras)
def reinitialize_depth(gaussians, depths): update_positions(gaussians, depths)
def prune_least_important(gaussians, N): return sort_by_importance(gaussians)[:N]
def enable_sh_gradients(gaussians): unmask_gradients(gaussians.SH_coefficients)
def increase_sh_degree(gaussians): upgrade_spherical_harmonic_basis(gaussians)
def compute_visual_impact(gaussians, cameras): return screen_space_coverage(gaussians, cameras)
def retain_high_impact(gaussians, scores, N): return sort_by_score(gaussians, scores)[:N]
def sample_gaussians(gaussians, N): return spatial_sampling(gaussians, N)
```

**Parameters:**
*   $N_{max}$: Hard limit on Gaussian count. Typical value: 0.49M for Mip-NeRF360 Outdoor [S2].
*   $T_{total}$: Total optimization steps. Typical value: 30K [S2].
*   $T_{dens}$: End of densification phase. Typical value: 15K [S2].
*   Simplification Iterations: 15K and 20K [S2].

**Edge Cases and Pitfalls:**
*   **Popping Artifacts:** Using fewer Gaussians results in larger Gaussians on average, which increases the prevalence of noticeable popping artifacts [S5].
*   **SH Redundancy:** View-dependent colors barely enhance densification; enabling them during densification wastes resources without improving spatial distribution [S2].
*   **Depth Accuracy:** Depth reinitialization requires a few initial iterations to estimate depth reliably; premature application may lead to geometric inaccuracies [S4].

## Subtopics

### Mini-Splatting-D
A quality-prioritized variant of Mini-Splatting that omits the simplification process to maximize rendering quality [S2]. It uses densification only, resulting in a higher Gaussian count (4.69M on Mip-NeRF360 Outdoor) but superior metrics (SSIM 0.831, PSNR 27.51) compared to standard Mini-Splatting and Zip-NeRF [S2]. It is chosen when storage is less critical than visual fidelity [S2].

### Mini-Splatting-C
A storage-compression variant based on Mini-Splatting [S2]. It stores Gaussian centers as float32, while other attributes (scales, SH coefficients) are processed using transform coding and standard zip compression [S2]. It is chosen when minimal file size is the primary goal [S2].

## Operating characteristics
**Time and Memory Complexity:**
*   **Training Time:** Significantly reduced [S2]. On Mip-NeRF360 (Outdoor), Mini-Splatting takes 17m56s vs 30m8s for 3DGS [S2].
*   **Peak GPU Memory:** Reduced [S2]. 2.61GB for Mini-Splatting vs 7.45GB for 3DGS on Mip-NeRF360 (Outdoor) [S2].
*   **Rendering FPS:** Increased [S2]. 410 FPS for Mini-Splatting vs 98 FPS for 3DGS [S2].
*   **Peak Rendering Memory:** Reduced [S2]. 0.40GB for Mini-Splatting vs 2.79GB for 3DGS [S2].

**Measured Performance:**
*   **Mip-NeRF360 (Outdoor):** 0.49M Gaussians (7x fewer than 3DGS's 3.36M) [S2]. SSIM 0.822 (vs 0.815), PSNR 27.34 (vs 27.21), LPIPS 0.217 (vs 0.214) [S2].
*   **Mip-NeRF360 (General):** SSIM 0.763, PSNR 25.83, LPIPS 0.273, Size 18.2 MB [S3].
*   **Model Size Reduction:** Up to 10x reduction compared to original 3DGS [S5].

**Strengths and Limitations:**
*   **Strengths:** Efficient spatial distribution reduces redundancy; hard constraint ensures predictable memory usage; faster training and rendering [S2].
*   **Limitations:** Fewer Gaussians lead to larger average size, increasing popping artifacts [S5]; simplification may slightly reduce peak quality compared to unconstrained 3DGS or Mini-Splatting-D [S2].

**When to Use:**
Use Mini-Splatting when resource efficiency (memory, training time, rendering speed) is critical and a hard limit on Gaussian count is required [S2]. Use Mini-Splatting-D when quality is prioritized over compression [S2]. Use Mini-Splatting-C when storage size is the primary constraint [S2].

## Background
Mini-Splatting was introduced by Guangchi Fang and Bing Wang from the Spatial Intelligence Group at The Hong Kong Polytechnic University [S2]. It addresses the limitations of vanilla 3DGS by analyzing the spatial distribution of Gaussians as a point cloud problem, identifying "overlapping" and "under-reconstruction" as key inefficiencies [S2]. The method was published in 2024 [S2].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians, https://doi.org/10.1007/978-3-031-72980-5_10, fetched 2026-10-26
[S3] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S4] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S5] Fast and Robust 3D Gaussian Splatting for Virtual Reality, https://doi.org/10.1145/3681756.3697947, fetched 2026-10-30
