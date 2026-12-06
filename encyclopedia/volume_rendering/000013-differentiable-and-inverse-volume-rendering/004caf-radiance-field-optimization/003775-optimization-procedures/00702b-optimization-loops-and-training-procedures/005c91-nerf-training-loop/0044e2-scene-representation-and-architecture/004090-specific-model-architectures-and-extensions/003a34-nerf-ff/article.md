# NeRF-FF

Also called: Focus Frustums, NeRF-FF + iNGP, NeRF-FF + nerfacto, NeRF-FF + splatfacto, Neural Radiance Fields with Focus Frustums

## Overview
NeRF-FF is a plug-in strategy that mitigates the degradation of Neural Radiance Field (NeRF) reconstruction quality caused by out-of-focus (defocus blurred) regions in input images [S1]. It estimates binary image masks based on "Focus Frustums" (FFs)—the visible volume in scene space that is in-focus—allowing a subsequently trained NeRF model to omit out-of-focus image regions during training [S1]. NeRF-FF operates as a preprocessing stage that generates per-image binary masks [S1]. Unlike methods that use dynamic ray generation and blur kernels (e.g., PDRF, Deblur-NeRF), NeRF-FF relies on static ray assumptions, making it compatible with runtime-optimized NeRF variants like Instant-NGP [S1].

## How it works
NeRF-FF operates as a preprocessing stage that generates per-image binary masks. These masks are applied during the training of a subsequent NeRF model (e.g., Instant-NGP, nerfacto, or splatfacto) to restrict learning to in-focus pixels [S1]. The method consists of two main phases: preliminary geometry estimation and mask generation via Focus Frustum refinement [S1].

### Inputs and Outputs
*   **Inputs:** A set of $N$ defocus-blurred input images $\{I_i\}_{i=1}^N$, where $I_i \in [0, 255]^{3 \times W \times H}$ represents the color information for image $i$ with width $W$ and height $H$ [S1]. Camera intrinsics and extrinsics are required for depth projection [S1].
*   **Outputs:** A set of binary masks $\{M_i\}_{i=1}^N$, where $M_i(x, y) \in \{0, 1\}$ indicates whether pixel $(x, y)$ in image $i$ is considered in-focus [S1].

### Data Structures
*   **Depth Maps:** $D_i \in \mathbb{R}^{W \times H}$, representing the per-view depth maps derived from the preliminary NeRF inference. $D_i(x, y)$ is the depth of the pixel at $(x, y)$ [S1].
*   **Indicator Pixels:** $P_i$, a set of 2D coordinates $(x, y)$ identified as sharp edges indicating in-focus regions [S1].
*   **Focus Frustum (FF):** A volume defined by the camera view frustum clipped by a near plane at depth $n_i$ and a far plane at depth $f_i$ [S1]. It represents the visible in-focus volume for image $i$ [S1].
*   **Refined Focus Frustum (RFF):** An expanded volume defined by updated near plane $\hat{n}_i$ and far plane $\hat{f}_i$ [S1].
*   **Scene Points:** $S$, a set of randomly sampled high-density 3D points from the scene geometry [S1].

### Parameters
*   $\tau$: Threshold for the discrete Laplace operator to distinguish in-focus edges. Typical value: 80 [S1].
*   $\epsilon$: Hyperparameter controlling the trade-off between scene coverage and reconstruction quality. It defines the minimum fraction of refined Focus Frustums that must encompass each sampled point $p \in S$ [S1]. Range: $[0, 1.0]$. Typical value: 0.4 [S1].
    *   $\epsilon = 0$: Omits the Focus Frustum Refinement step.
    *   $\epsilon = 1$: Equivalent to training without NeRF-FF (no masking) [S1].

### Steps

1.  **Preliminary NeRF Training:** Train a preliminary NeRF model (e.g., Instant-NGP) on the blurry input images $\{I_i\}$ for a fixed number of iterations (e.g., 2,000 iterations) to obtain per-view depth maps $\{D_i\}$ [S1].
    *   *Note:* The preliminary model's appearance may suffer from blur, but the estimated geometry is adequate for depth map generation [S1].

2.  **Identify Indicator Pixels:** For each image $I_i$:
    *   Convert $I_i$ to grayscale.
    *   Apply the discrete Laplace operator $\square$ to the grayscale image [S1].
    *   Identify indicator pixels $P_i$ where the Laplace value exceeds $\tau$:
        $$ P_i = \{ (x, y) \mid \square(I_i)(x, y) > \tau \} $$
        [S1]

3.  **Initial Focus Frustum Estimation:** For each image $i$:
    *   Sample the depth map $D_i$ at the coordinates in $P_i$ to obtain a set of depth values [S1].
    *   Perform statistical analysis on these depth values to estimate the initial near plane $n_i$ and far plane $f_i$ (Depth of Field range) [S1].

4.  **Focus Frustum Refinement:** Iteratively expand the near and far planes of the Focus Frustums to ensure scene coverage while minimizing volume expansion [S1].
    *   Sample a set of high-density 3D points $S$ from the scene geometry [S1].
    *   Define the accumulated depth change $R$ as the sum of depth changes for the near and far planes of all Focus Frustums that encompass a point $p \in S$ [S1].
    *   Choose updated depths $\hat{n}_i$ and $\hat{f}_i$ such that $R$ is minimized, subject to the constraint that every point $p \in S$ is encompassed by at least a fraction $\epsilon$ of the refined Focus Frustums [S1].
    *   *Constraint:* Only Focus Frustums whose view frustum encompasses $p$ are considered for the calculation of $R$ for that point [S1].

5.  **Mask Generation:** For each image $i$:
    *   Reproject the dense scene points encompassed by the refined Focus Frustum (defined by $\hat{n}_i, \hat{f}_i$) into the image space [S1].
    *   Generate the binary mask $M_i$ using the depth map $D_i$:
        $$ M_i(x, y) = \begin{cases} 1, & \text{if } D_i(x, y) \in [\hat{n}_i, \hat{f}_i] \\ 0, & \text{otherwise} \end{cases} $$
        [S1]
    *   *Note:* Other boundaries of the Focus Frustum (side planes) are not explicitly checked because all pixels in the depth map are visible in their corresponding image [S1].

6.  **Subsequent NeRF Training:** Train the final NeRF model using the input images $\{I_i\}$ and the generated masks $\{M_i\}$ [S1]. During training, only pixels $I_i(x, y)$ where $M_i(x, y) = 1$ are used for loss computation [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nerff_pipeline(input_images, camera_intrinsics, camera_extrinsics, tau=80, epsilon=0.4):
    """
    NeRF-FF Pipeline.
    
    Args:
        input_images: List of N images, shape (W, H, 3), values [0, 255].
        camera_intrinsics: Camera parameters for depth projection.
        camera_extrinsics: Camera poses for each image.
        tau: Threshold for Laplace operator.
        epsilon: Fraction of frustums covering each scene point.
        
    Returns:
        masks: List of N binary masks, shape (W, H).
    """
    n_images = len(input_images)
    
    # Step 1: Preliminary NeRF Training
    preliminary_nerf = train_nerf(input_images, iterations=2000)
    
    # Generate depth maps from preliminary NeRF inference
    depth_maps = []
    for i in range(n_images):
        d_map = render_depth(preliminary_nerf, camera_extrinsics[i], camera_intrinsics)
        depth_maps.append(d_map)
        
    # Step 2 & 3: Identify Indicator Pixels and Initial FF Estimation
    initial_frustums = []
    for i in range(n_images):
        img = input_images[i]
        d_map = depth_maps[i]
        
        gray_img = to_grayscale(img)
        laplace_img = apply_discrete_laplace(gray_img)
        
        indicator_pixels = get_pixels_above_threshold(laplace_img, tau)
        
        indicator_depths = [d_map[p.y, p.x] for p in indicator_pixels]
        
        n_i, f_i = estimate_dof_range(indicator_depths)
        
        initial_frustums.append({'n': n_i, 'f': f_i, 'camera_idx': i})
        
    # Step 4: Focus Frustum Refinement
    scene_points = sample_high_density_points(preliminary_nerf, count=10000)
    
    refined_frustums = []
    for i in range(n_images):
        frustum = initial_frustums[i]
        n_i = frustum['n']
        f_i = frustum['f']
        camera_idx = frustum['camera_idx']
        
        view_frustum = get_view_frustum(camera_extrinsics[camera_idx], camera_intrinsics)
        
        visible_points = [p for p in scene_points if is_point_in_frustum(p, view_frustum)]
        
        visible_points_sorted = sorted(visible_points, key=lambda p: project_point_to_depth(p, camera_extrinsics[camera_idx], camera_intrinsics))
        
        depths = [project_point_to_depth(p, camera_extrinsics[camera_idx], camera_intrinsics) for p in visible_points_sorted]
        
        min_r = float('inf')
        best_n_hat = n_i
        best_f_hat = f_i
        
        target_count = int(epsilon * len(visible_points))
        
        # Sliding window to find interval [n_hat, f_hat] covering epsilon fraction of points with minimal expansion R
        for start_idx in range(len(visible_points_sorted) - target_count + 1):
            end_idx = start_idx + target_count - 1
            current_n_hat = depths[start_idx]
            current_f_hat = depths[end_idx]
            
            # Accumulated depth change R: sum of expansions beyond initial planes
            r = max(0, n_i - current_n_hat) + max(0, current_f_hat - f_i)
            
            if r < min_r:
                min_r = r
                best_n_hat = current_n_hat
                best_f_hat = current_f_hat
                
        refined_frustums.append({'n': best_n_hat, 'f': best_f_hat, 'camera_idx': i})
        
    # Step 5: Mask Generation
    masks = []
    for i in range(n_images):
        d_map = depth_maps[i]
        frustum = refined_frustums[i]
        n_hat = frustum['n']
        f_hat = frustum['f']
        
        mask = (d_map >= n_hat) & (d_map <= f_hat)
        masks.append(mask.astype(float))
        
    return masks

def train_final_nerf(input_images, masks, nerf_variant='instant_ngp'):
    """
    Train the final NeRF using masks to ignore out-of-focus regions.
    """
    final_nerf = train_nerf_with_masks(input_images, masks, variant=nerf_variant, iterations=4000)
    return final_nerf

# Helper functions
def train_nerf(images, iterations):
    # Trains a preliminary NeRF model on the given images for the specified number of iterations.
    pass

def render_depth(nerf, extrinsics, intrinsics):
    # Renders a depth map for the given camera pose using the NeRF model's volume rendering.
    pass

def to_grayscale(image):
    # Converts an RGB image to grayscale using standard luminance weights.
    pass

def apply_discrete_laplace(image):
    # Applies a 3x3 discrete Laplace operator kernel to the image.
    pass

def get_pixels_above_threshold(image, threshold):
    # Returns coordinates (x, y) where image values exceed the threshold.
    pass

def estimate_dof_range(depths):
    # Estimates near and far planes from a list of depth values (e.g., min/max or percentiles).
    pass

def sample_high_density_points(nerf, count):
    # Samples 3D points from the scene based on the NeRF's density field.
    pass

def get_view_frustum(extrinsics, intrinsics):
    # Constructs the 3D view frustum geometry for a camera pose.
    pass

def is_point_in_frustum(point, frustum):
    # Checks if a 3D point lies within the camera's view frustum.
    pass

def project_point_to_depth(point, extrinsics, intrinsics):
    # Projects a 3D point to the camera's depth along its optical axis.
    pass

def train_nerf_with_masks(images, masks, variant, iterations):
    # Trains a NeRF model using only pixels where the mask is 1.
    pass
```

### Edge Cases and Pitfalls
*   **Low $\tau$:** Causes bad performance because weak signals (texture in out-of-focus regions) are considered in-focus indicators, leading to incorrect initial Focus Frustums [S1].
*   **High $\tau$:** Causes slowly decreasing performance because sharp edges in in-focus regions are missed [S1]. However, the decline is small because the initial frustums are refined [S1].
*   **Fully Blurred Images:** NeRF-FF underperforms on datasets with fully blurred images [S1]. The preliminary NeRF produces low-quality dense reconstructions with "floater artifacts" (high optical density volumes with no ground truth counterpart), leading to erroneous depth maps and masks [S1].
*   **Floater Artifacts:** Even with partial blur, floater artifacts in the preliminary Instant-NGP reconstruction can persist in the final model, reducing image quality depending on camera position [S1].

## Operating characteristics
*   **Time Complexity:** The method adds a preliminary NeRF training step (e.g., 2,000 iterations) and a mask generation step [S1]. The subsequent NeRF training (e.g., 4,000 iterations) is accelerated by the static ray assumption of Instant-NGP [S1].
*   **Memory Complexity:** Requires storing depth maps for all input images and the preliminary NeRF model [S1]. The mask generation is lightweight.
*   **Measured Performance:** On the Ma et al. defocus real dataset, NeRF-FF + Instant-NGP reduces average training time to 45 seconds (including preliminary training), a two orders of magnitude acceleration compared to SOTA methods like PDRF or Deblur-NeRF [S1].
*   **Quality:** Achieves PSNR on par with SOTA methods (Deblur-NeRF, DP-NeRF, PDRF) and consistently outperforms them in SSIM [S1]. LPIPS scores are slightly lower than reference deblurring strategies but considered negligible [S1].
*   **Compatibility:** Compatible with Instant-NGP, nerfacto, and splatfacto (3D Gaussian Splatting) [S1].
*   **Limitations:** Not suitable for datasets containing fully blurred images due to floater artifacts and poor depth estimation [S1].

## Background
NeRF-FF was proposed by T. Wirth et al. in 2024 [S1]. It addresses the limitation of existing NeRF methods that handle defocus blur by using dynamic ray generation, which is incompatible with high-performance NeRF variants like Instant-NGP that rely on static rays and efficient volume pruning [S1]. The method leverages the observation that in-focus regions contain sharp edges, detectable via the discrete Laplace operator, to estimate in-focus volumes (Focus Frustums) [S1].

## Sources
[S1] NeRF-FF: a plug-in method to mitigate defocus blur for runtime optimized neural radiance fields, https://doi.org/10.1007/s00371-024-03507-y, fetched 2026-10-26
