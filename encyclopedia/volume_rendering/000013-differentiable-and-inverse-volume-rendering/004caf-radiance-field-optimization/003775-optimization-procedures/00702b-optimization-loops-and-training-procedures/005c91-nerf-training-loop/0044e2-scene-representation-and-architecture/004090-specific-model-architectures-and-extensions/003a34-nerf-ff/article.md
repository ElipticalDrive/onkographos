# NeRF-FF

Also called: Focus Frustums, NeRF-FF + iNGP, NeRF-FF + nerfacto, NeRF-FF + splatfacto, Neural Radiance Fields with Focus Frustums

## Overview
NeRF-FF is a plug-in strategy that mitigates the degradation of Neural Radiance Field (NeRF) reconstruction quality caused by out-of-focus (defocus blurred) regions in input images [S1]. It operates by estimating binary image masks that segment in-focus regions from out-of-focus regions, allowing a subsequently trained NeRF model to omit blurred pixels during training [S1]. Unlike methods that use dynamic ray generation or explicit blur kernels (e.g., PDRF, Deblur-NeRF), NeRF-FF relies on static ray assumptions, making it directly compatible with runtime-optimized NeRF variants like Instant-NGP, nerfacto, and splatfacto [S1].

## How it works
NeRF-FF functions as a preprocessing pipeline that generates per-image masks based on "Focus Frustums" (FFs)—the visible volume in scene space that is in-focus for a specific camera view [S1]. The method consists of two main phases: (1) estimation of initial Focus Frustums using a preliminary NeRF and edge detection, and (2) refinement of these frustums to ensure scene coverage, followed by mask generation and final training [S1].

### Inputs and Outputs
*   **Inputs:** A set of $N$ partially defocus blurred input images $I_i \in [0, 255]^{3 \times W \times H}$ for $i=1 \dots N$, along with their corresponding camera poses [S1].
*   **Outputs:** A set of binary masks $Mask_i(x,y)$ for each image, and a trained NeRF model representing the in-focus scene geometry and appearance [S1].

### Data Structures
*   **Preliminary NeRF Model:** An Instant-NGP instance trained on the raw blurred images to estimate scene geometry [S1]. It outputs per-view depth maps $D_i \in \mathbb{R}^{W \times H}$ [S1].
*   **Focus Frustum ($FF_i$):** Defined by a near plane depth $n_i$ and a far plane depth $f_i$ relative to the camera [S1]. The frustum represents the volume between these planes within the camera's view frustum [S1].
*   **Refined Focus Frustum ($RFF_i$):** The updated frustum with near plane $\hat{n}_i$ and far plane $\hat{f}_i$ after the refinement step [S1].
*   **Indicator Pixels ($P_i$):** A set of 2D coordinates $(x,y)$ in image $I_i$ identified as sharp edges indicating in-focus regions [S1].
*   **Scene Points ($S$):** A set of dense 3D points sampled from the scene geometry, used to evaluate coverage during refinement [S1].

### Parameters
*   $\tau$: Threshold for the discrete Laplace operator to distinguish in-focus edges [S1]. Typical value: 80 [S1].
*   $\epsilon$: Hyperparameter controlling the trade-off between scene coverage and reconstruction quality [S1]. It defines the minimum fraction of refined frustums that must encompass each sampled scene point [S1]. Range: $[0, 1.0]$ [S1]. Typical value: 0.4 [S1].
    *   $\epsilon = 0$: Omits the Focus Frustum Refinement step [S1].
    *   $\epsilon = 1$: Equivalent to training without NeRF-FF (no masking) [S1].

### Algorithm Steps

1.  **Preliminary Geometry Estimation:** Train a preliminary Instant-NGP model on the blurred input images $I_i$ for a fixed number of iterations (e.g., 2,000 iterations) [S1]. Generate per-view depth maps $D_i$ from the rays deployed during inference [S1].
2.  **Indicator Pixel Identification:** Convert each input image $I_i$ to grayscale [S1]. Apply the discrete Laplace operator $\square$ to the grayscale image [S1]. Identify indicator pixels $P_i$ where the Laplace value exceeds the threshold $\tau$:
    $$ P_i = \{ (x, y) \mid \square(I_i)(x, y) > \tau \} $$
    where $\square(I_i)(x, y)$ is the Laplace value at pixel $(x,y)$ [S1].
3.  **Initial Focus Frustum Estimation:** For each image $i$, sample the depth map $D_i$ at the coordinates in $P_i$ [S1]. Perform statistical analysis on these sampled depths to estimate the focus depth and range (Depth of Field, DoF) [S1]. This yields initial near and far planes $n_i$ and $f_i$ for the initial Focus Frustum $FF_i$ [S1].
4.  **Focus Frustum Refinement:** Iteratively expand the near and far planes of $FF_i$ to create refined frustums $RFF_i$ with planes $\hat{n}_i$ and $\hat{f}_i$ [S1]. The expansion minimizes the accumulated depth change $R$ while ensuring that every point $p \in S$ (from a set of dense scene points) is encompassed by at least a fraction $\epsilon$ of the refined frustums [S1]. Only frustums whose view frustum encompasses point $p$ are considered for the calculation of $R$ for that point [S1].
5.  **Mask Generation:** Reproject the dense scene points encompassed by the refined Focus Frustums $RFF_i$ into the respective image space [S1]. Generate a binary mask $Mask_i(x,y)$ for each image:
    $$ Mask_i(x,y) = \begin{cases} 1, & \text{if } D_i(x,y) \in [\hat{n}_i, \hat{f}_i] \\ 0, & \text{otherwise} \end{cases} $$
    Note: Since all pixels in the depth map are visible, other boundaries of the frustum (horizontal/vertical) do not need explicit checking for the mask generation [S1].
6.  **Final NeRF Training:** Train the final NeRF model (e.g., Instant-NGP, nerfacto, or splatfacto) using the input images $I_i$, but only considering pixels where $Mask_i(x,y) = 1$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nerff_pipeline(blurred_images, camera_poses, tau=80, epsilon=0.4):
    # [S1] Step 1: Train a preliminary Instant-NGP instance on the blurry input images to obtain per-view depth maps.
    # [G] Standard Instant-NGP training loop for 2000 iterations is assumed here.
    preliminary_model = train_preliminary_nerf(blurred_images, camera_poses, iterations=2000)
    depth_maps = [preliminary_model.get_depth_map(i, camera_poses[i]) for i in range(len(blurred_images))]

    # [S1] Step 2: Indicator Pixel Identification
    indicator_pixels = []
    for i, img in enumerate(blurred_images):
        gray = to_grayscale(img)
        laplace = apply_laplace_operator(gray)
        # Pi = {(x, y) | laplace(x, y) > tau}
        P_i = [(x, y) for x in range(gray.width) for y in range(gray.height) if laplace.get(x, y) > tau]
        indicator_pixels.append(P_i)

    # [S1] Step 3: Initial Focus Frustum Estimation
    initial_frustums = []
    for i, P_i in enumerate(indicator_pixels):
        D_i = depth_maps[i]
        sampled_depths = [D_i.get(x, y) for x, y in P_i]
        if not sampled_depths:
            # [G] Guard against empty indicator sets; source does not specify fallback.
            n_i, f_i = 0.0, 100.0
        else:
            # [G] Source mentions statistical analysis to estimate DoF but does not specify the exact estimator.
            # We use median and standard deviation as a standard proxy for depth range estimation.
            sorted_depths = sorted(sampled_depths)
            median_d = sorted_depths[len(sorted_depths)//2]
            std_d = (sum((d - median_d)**2 for d in sampled_depths) / len(sampled_depths))**0.5
            n_i, f_i = median_d - 2*std_d, median_d + 2*std_d
        initial_frustums.append({'n': n_i, 'f': f_i})

    # [G] Source mentions sampling dense scene points S but does not specify the sampling method.
    scene_points = sample_dense_scene_points(preliminary_model, camera_poses)

    # [S1] Step 4: Focus Frustum Refinement
    refined_frustums = []
    for i, frustum in enumerate(initial_frustums):
        n_i, f_i = frustum['n'], frustum['f']
        # [S1] Iteratively expand near and far planes until coverage constraint is met, minimizing accumulated depth change R.
        # [G] Exact optimization for minimizing R is not provided in sources. We expand until coverage is satisfied.
        while not check_coverage(scene_points, refined_frustums + [{'n': n_i, 'f': f_i}], epsilon):
            n_i -= 0.1
            f_i += 0.1
        refined_frustums.append({'n': n_i, 'f': f_i})

    # [S1] Step 5: Mask Generation
    masks = []
    for i, frustum in enumerate(refined_frustums):
        D_i = depth_maps[i]
        n_hat, f_hat = frustum['n'], frustum['f']
        # [S1] Mask_i(x, y) = 1 if D_i(x, y) in [n_hat, f_hat], else 0.
        mask = [[1 if n_hat <= D_i.get(x, y) <= f_hat else 0 for y in range(D_i.height)] for x in range(D_i.width)]
        masks.append(mask)

    # [S1] Step 6: Final NeRF Training
    # [G] Standard NeRF training loop for 4000 iterations using masked pixels is assumed here.
    trained_nerf = train_final_nerf(blurred_images, camera_poses, masks, iterations=4000)
    return trained_nerf

def to_grayscale(image):
    """Convert RGB image to grayscale using standard luminance weights."""
    gray = ImageData(image.width, image.height)
    for x in range(image.width):
        for y in range(image.height):
            r, g, b = image.get(x, y)
            gray.set(x, y, 0.299 * r + 0.587 * g + 0.114 * b)
    return gray

def apply_laplace_operator(gray_image):
    """Apply 3x3 discrete Laplace kernel [[0,1,0],[1,-4,1],[0,1,0]]."""
    laplace = ImageData(gray_image.width, gray_image.height)
    for x in range(1, gray_image.width - 1):
        for y in range(1, gray_image.height - 1):
            center = gray_image.get(x, y)
            neighbors = (gray_image.get(x-1, y) + gray_image.get(x+1, y) +
                         gray_image.get(x, y-1) + gray_image.get(x, y+1))
            laplace.set(x, y, neighbors - 4 * center)
    return laplace

def sample_dense_scene_points(preliminary_model, camera_poses):
    """Sample dense 3D points from the preliminary model's occupied space."""
    # [G] Source mentions sampling dense scene points S but does not specify the sampling method.
    # Standard practice is uniform sampling along camera rays or a 3D grid within bounds.
    points = []
    for pose in camera_poses:
        # Simplified ray sampling for demonstration
        for z in range(1, 100):
            point = [pose.origin.x + pose.direction.x * z,
                     pose.origin.y + pose.direction.y * z,
                     pose.origin.z + pose.direction.z * z]
            points.append(point)
    return points

def check_coverage(scene_points, frustums, epsilon):
    """Check if every point in scene_points is covered by at least epsilon fraction of frustums."""
    total_frustums = len(frustums)
    if total_frustums == 0:
        return False
    for p in scene_points:
        count = sum(1 for f in frustums if is_point_in_frustum(p, f))
        if count / total_frustums < epsilon:
            return False
    return True

def is_point_in_frustum(point, frustum):
    """Check if a 3D point is within the depth range [n, f] of the frustum."""
    # [G] Full view frustum projection check is assumed to be handled by the 
    # "encompassed" definition in the source. This function checks the depth component.
    depth = point[2] # Assuming Z is depth in camera space
    return frustum['n'] <= depth <= frustum['f']

class ImageData:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.data = {}
    def get(self, x, y):
        return self.data.get((x, y), 0)
    def set(self, x, y, val):
        self.data[(x, y)] = val

def train_preliminary_nerf(images, poses, iterations):
    # [S1] Returns an Instant-NGP instance trained for the specified iterations.
    pass

def train_final_nerf(images, poses, masks, iterations):
    # [S1] Returns a trained NeRF model using only masked pixels.
    pass
```

### Edge Cases and Pitfalls
*   **Low $\tau$ values:** Cause bad performance because weak signals (texture in out-of-focus regions) are considered in-focus indicators, leading to erroneous depth estimates [S1].
*   **High $\tau$ values:** Cause slowly decreasing performance as sharp edges in in-focus regions are missed [S1]. However, the decline is small because the initial frustums are refined [S1].
*   **Fully Blurred Images:** NeRF-FF is not suited for datasets containing fully blurred images [S1]. The preliminary NeRF produces low-quality dense reconstructions with "floater artifacts" (high optical density with no ground truth counterpart), leading to inferior depth maps and erroneous masks [S1].
*   **Dense Reconstruction Quality:** Mismatches between in-focus indicators and the spatial position of scene geometry cause erroneous depth estimates, negatively influencing initial Focus Frustum estimates [S1].

## Operating characteristics
*   **Time Complexity:** Training time is reduced to under 1 minute on end-consumer hardware (NVIDIA RTX 3090) for the full pipeline (preliminary + final NeRF), representing a two orders of magnitude acceleration compared to state-of-the-art methods like PDRF or Deblur-NeRF [S1]. Average training time is reported as 45 seconds [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** On the real-world defocus dataset by Ma et al., NeRF-FF + Instant-NGP achieves PSNR on par with SOTA methods (Deblur-NeRF, DP-NeRF, PDRF) and consistently outperforms them in SSIM by a fair margin, while trailing reference deblurring strategies slightly in LPIPS [S1]. On synthetic datasets with fully blurred images, it underperforms SOTA due to low-quality preliminary reconstruction [S1].
*   **Compatibility:** Compatible with Instant-NGP, nerfacto, and splatfacto (3D Gaussian Splatting) [S1]. Applying NeRF-FF masks to nerfacto and splatfacto improves PSNR, SSIM, and LPIPS with negligible impact on training duration [S1].
*   **Strengths:** High speed, compatibility with static-ray NeRF variants, robustness to partial defocus blur [S1].
*   **Limitations:** Fails on fully blurred images; sensitive to preliminary NeRF reconstruction quality; potential for floater artifacts in subsequent reconstruction [S1].

## Background
NeRF-FF was proposed by T. Wirth et al. in the paper "NeRF-FF: a plug-in method to mitigate defocus blur for runtime optimized neural radiance fields" [S1]. The method addresses the limitation of existing defocus mitigation techniques (like PDRF, Deblur-NeRF, DoF-NeRF) which rely on dynamic ray generation or explicit blur modeling, making them incompatible with high-performance NeRF variants like Instant-NGP [S1]. It builds on the principles of [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) [S1].

## Sources
[S1] NeRF-FF: a plug-in method to mitigate defocus blur for runtime optimized neural radiance fields, https://doi.org/10.1007/s00371-024-03507-y, fetched 2026-10-26
