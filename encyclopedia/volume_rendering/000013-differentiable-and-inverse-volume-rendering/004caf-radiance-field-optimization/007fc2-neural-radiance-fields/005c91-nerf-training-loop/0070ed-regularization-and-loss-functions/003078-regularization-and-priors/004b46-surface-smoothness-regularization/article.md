# Surface Smoothness Regularization

Also called: Depth Smoothness Regularization, Surface Smoothness on Integrated Unobserved Rays

## Overview
Surface Smoothness Regularization imposes piece-wise smoothness constraints on rendered depth from unobserved rays to alleviate spatial ambiguity and stabilize the joint optimization of blur kernels and radiance fields in sparse-view DeRF [S1]. It distinguishes itself from standard NeRF regularization by integrating "hidden rays" derived from the estimated blur kernel alongside traditional "unseen rays" sampled from constrained camera poses, specifically targeting the coupled uncertainty of geometry and defocus [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of target camera poses $\{P_i^{\text{target}}\}$, an estimated blur kernel $h$, and the current radiance field parameters [S1].
*   **Outputs:** A scalar regularization loss value $\mathcal{L}_{ss}$ used in the total loss function [S1].

**Data Structures**
*   **Integrated Unobserved Rays ($r_{iu}$):** A set of rays defined as the union of hidden rays ($r_q$) and unseen rays ($r_{us}$) [S1].
*   **Expected Depth ($\hat{d}$):** A scalar value per ray, computed via volume rendering integration [S1].
*   **Rendered Color ($\hat{C}$):** An RGB vector per ray [S1].

**Numbered Steps**

1.  **Generate Unseen Rays ($r_{us}$):**
    *   Define the spatial bounds for camera translation $t$ using the min and max of the target poses' translation vectors: $t_{\min} = \min(\{t_i^{\text{target}}\})$ and $t_{\max} = \max(\{t_i^{\text{target}}\})$ [S1].
    *   Sample translation $t$ uniformly within $[t_{\min}, t_{\max}]$ [S1].
    *   Compute the normalized mean up-axis $\bar{p}_u$ and mean focus point $\bar{p}_f$ from the target poses [S1].
    *   Sample a jitter $\epsilon \sim \mathcal{N}(0, 0.125)$ [S1].
    *   Construct the rotation matrix $R$ such that the camera roughly focuses on the central point: $R(\bar{p}_u, \bar{p}_f + \epsilon, t)$ [S1].
    *   Form the sampled pose $S_P = \{[R|t] \mid R \sim S_R|t, t \sim S_t\}$ [S1].
    *   Cast rays $r_{us}$ from these sampled poses into the scene [S1].

2.  **Generate Hidden Rays ($r_q$):**
    *   Utilize the estimated blur kernel $h$ to transform existing training rays [S1]. The kernel $h$ defines a ray transformation that approximates the color composition process of blur [S1].
    *   Derive hidden rays $r_q \sim h(r)$ from the main rays $r$ [S1]. These rays are not directly observed in training inputs but are induced by the blur characteristics [S1].

3.  **Form Integrated Unobserved Rays:**
    *   Combine the sets: $r_{iu} = \{r_q, r_{us}\}$ [S1].

4.  **Compute Expected Depth:**
    *   For each ray $r \in r_{iu}$, compute the expected depth $\hat{d}$ using the standard volume rendering integral [S1]:
        $$
        \hat{d} = \int_{t_n}^{t_f} \sigma(r(t))t \, dt
        $$
        where $\sigma(r(t))$ is the volume density and $t_n, t_f$ are the near and far clipping planes [S1].

5.  **Calculate Depth Smoothness Loss:**
    *   Organize the rays in $r_{iu}$ into a grid of patches $S_{ptc}$ [S1].
    *   Compute the horizontal and vertical weighted depth differences for each ray $r_{i,j}$ in the patch:
        $$
        \Delta \hat{d}_x(r_{i,j}) = \omega_{i+1,j} (\hat{d}(r_{i+1,j}) - \hat{d}(r_{i,j}))^2
        $$
        $$
        \Delta \hat{d}_y(r_{i,j}) = \omega_{i,j+1} (\hat{d}(r_{i,j+1}) - \hat{d}(r_{i,j}))^2
        $$
    *   Compute the pixel-wise color difference weight $\omega$:
        $$
        \omega_{i+k,j+l} = \exp(-|\hat{C}(r_{i,j}) - \hat{C}(r_{i+k,j+l})|)
        $$
        where $\hat{C}$ is the rendered color [S1].
    *   Sum the differences over all rays in the integrated unobserved set and the patch dimensions:
        $$
        \mathcal{L}_{ss}\{r_{iu}\} = \sum_{r \in r_{iu}} \sum_{i,j=1}^{S_{ptc}-1} (\Delta \hat{d}_x(r_{i,j}) + \Delta \hat{d}_y(r_{i,j}))
        $$
        [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_surface_smoothness_loss(target_poses, blur_kernel, radiance_field, patch_size):
    """
    Computes the Surface Smoothness Regularization loss.
    
    Args:
        target_poses: List of SE(3) camera poses [R|t] used for training.
        blur_kernel: The estimated blur kernel object h.
        radiance_field: The neural radiance field model.
        patch_size: Integer S_ptc defining the grid dimension for smoothness calculation.
        
    Returns:
        float: The scalar loss value L_ss.
    """
    # Helper definitions for standard operations
    def normalize(v): return v / (v.norm() + 1e-8)
    def mean(vecs): return sum(vecs) / len(vecs)
    def uniform_sample(low, high): return low + (high - low) * random.random()
    def normal_sample(mu, sigma): return mu + sigma * random.gauss(0, 1)
    def construct_rotation(up_axis, focus_point, position):
        # Standard camera look-at rotation matrix construction [G]
        forward = normalize(focus_point - position)
        right = normalize(cross(forward, up_axis))
        up = cross(right, forward)
        return matrix_from_columns(right, up, forward)
    def solve_least_squares_focus_point(poses):
        # Solve for focus point minimizing distance to all ray origins projected along directions [G]
        pass # Placeholder for standard least-squares solver [G]
    def cast_ray_from_pose(pose):
        # Generate ray origin and direction from SE(3) pose [G]
        pass # Placeholder for standard ray generation [G]
    def get_training_rays():
        # Return rays from the current training batch [G]
        pass # Placeholder for standard batch retrieval [G]

    # 1. Generate Unseen Rays (r_us)
    t_min = min(pose.t for pose in target_poses)
    t_max = max(pose.t for pose in target_poses)
    p_u = normalize(mean(pose.up_axis for pose in target_poses))
    p_f = solve_least_squares_focus_point(target_poses)
    
    unseen_rays = []
    for _ in range(patch_size * patch_size):
        t = uniform_sample(t_min, t_max)
        epsilon = normal_sample(0, 0.125)
        R = construct_rotation(p_u, p_f + epsilon, t)
        pose = Pose(R, t)
        ray = cast_ray_from_pose(pose)
        unseen_rays.append(ray)

    # 2. Generate Hidden Rays (r_q)
    main_rays = get_training_rays()
    hidden_rays = [blur_kernel.transform(ray) for ray in main_rays]

    # 3. Form Integrated Unobserved Rays
    integrated_rays = hidden_rays + unseen_rays

    # 4. Compute Expected Depth and Color
    depths = [radiance_field.render_depth(ray) for ray in integrated_rays]
    colors = [radiance_field.render_color(ray) for ray in integrated_rays]

    # 5. Calculate Loss
    loss = 0.0
    # Organize rays into patches of size patch_size x patch_size
    # The source sums over patches r in r_iu and indices i,j
    num_patches = len(integrated_rays) // (patch_size * patch_size)
    for p in range(num_patches):
        base_idx = p * patch_size * patch_size
        for i in range(patch_size - 1):
            for j in range(patch_size - 1):
                idx_curr = base_idx + i * patch_size + j
                idx_right = base_idx + (i + 1) * patch_size + j
                idx_down = base_idx + i * patch_size + (j + 1)

                d_curr = depths[idx_curr]
                d_right = depths[idx_right]
                d_down = depths[idx_down]

                c_curr = colors[idx_curr]
                c_right = colors[idx_right]
                c_down = colors[idx_down]

                w_right = exp(-abs(c_curr - c_right))
                w_down = exp(-abs(c_curr - c_down))

                loss += w_right * (d_right - d_curr)**2 + w_down * (d_down - d_curr)**2

    return loss
```

**Parameters**
*   **Jitter Variance:** $0.125$ for the normal distribution $\mathcal{N}(0, 0.125)$ [S1].
*   **Patch Size ($S_{ptc}$):** Not given in the sources.
*   **Blur Kernel ($h$):** Derived from the optimization process; its specific parameterization is not detailed in the regularization section [S1].

**Edge Cases and Pitfalls**
*   **Hidden Ray Dependency:** Hidden rays change during training as the blur kernel $h$ is optimized, unlike unseen rays which remain static [S1].
*   **Spatial Ambiguity:** The method specifically addresses challenges in sparse-view DeRF where depth prediction is difficult due to elongated density artifacts or painted-wall-like structures [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Stabilizes joint optimization of blur kernel and radiance fields; alleviates spatial ambiguity better than standard NeRF regularization [S1].
*   **Limitations:** Relies on the accuracy of the estimated blur kernel for hidden rays; performance degrades if the blur kernel is poorly estimated [S1].
*   **When to use:** Sparse-view DeRF training where spatial ambiguity and blur kernel estimation are coupled challenges [S1].
*   **When not to use:** Dense-view scenarios or non-blurry scenes where standard regularization suffices [S1].

## Background
Originating from the Sparse-DeRF method, this technique was introduced to address the limitations of existing NeRF regularization in the context of Deblurred Neural Radiance Fields (DeRF) from sparse views [S1]. It builds on the concept of using unobserved rays for regularization, as seen in RegNeRF, but extends it by incorporating blur-kernel-induced hidden rays [S1].

## Sources
[S1] Sparse-DeRF: Deblurred Neural Radiance Fields From Sparse View, https://doi.org/10.1109/tpami.2025.3563398, fetched 2026-10-27
