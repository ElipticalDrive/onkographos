# Grid Ray Sampler

Also called: Primary Ray Sampling with Reparameterization, Reparameterized Primary Ray Sampling

## Overview
The Grid Ray Sampler generates a set of primary camera rays by sampling a 2D pixel grid, optionally applying a reparameterization function to enable differentiable rendering with respect to camera or scene parameters [S1, unofficial]. It supports both uniform coverage of the full grid and random subsampling of pixels [S3, unofficial]. It differs from its siblings, such as [Uniform Sphere Sampling](1669-uniform-sphere-sampling.md) or [Ray Casting](6080-ray-casting.md), by explicitly handling the mapping from discrete pixel coordinates to continuous ray origins and directions, including support for jittering and border sampling [S1, unofficial].

## How it works
**Inputs:**
*   Camera state: pose matrix, intrinsic matrix, world-to-object transform [S2, unofficial][S3, unofficial].
*   Film properties: `film_size` $(W, H)$, `rfilter` (filter type), `border_size`, `crop_offset`, `crop_size` [S1, unofficial].
*   Sampler state: samples per pixel (`spp`), random number generator [S1, unofficial].
*   Flags: `full_grid` (boolean, if true sample all pixels, otherwise sample `N_rays` randomly) [S3, unofficial].
*   Optional: Reparameterization function `reparam` [S1, unofficial].

**Outputs:**
*   Ray origins $\mathbf{o}$ and directions $\mathbf{d}$ for each sampled ray [S3, unofficial].
*   If reparameterization is active: displacement $\mathbf{d}_{reparam}$ and Jacobian determinant $J$ [S1, unofficial].

**Data Structures:**
*   Ray buffer: Array of structures or structure of arrays containing $\mathbf{o} \in \mathbb{R}^3$ and $\mathbf{d} \in \mathbb{R}^3$ [S2, unofficial].
*   Pixel coordinates: Integer indices $(x, y)$ and float coordinates $(u, v)$ [S1, unofficial][S3, unofficial].

**Steps:**

1.  **Initialize Film and Sampler:**
    *   Retrieve `film_size` $(W, H)$, `rfilter`, `border_size`, `crop_offset`, and `crop_size` [S1, unofficial].
    *   If `film.sample_border()` is true, adjust effective film size: $W_{eff} = W + 2 \cdot \text{border\_size}$, $H_{eff} = H + 2 \cdot \text{border\_size}$ [S1, unofficial].
    *   Retrieve `spp` (samples per pixel) [S1, unofficial].

2.  **Determine Ray Count:**
    *   If `full_grid` is true: $N_{rays} = W \cdot H$ [S3, unofficial].
    *   Else: $N_{rays}$ is a predefined parameter [S3, unofficial].

3.  **Generate Sample Indices:**
    *   Compute total samples: $N_{total} = W \cdot H \cdot \text{spp}$ [S1, unofficial].
    *   Generate integer indices $idx \in [0, N_{total}-1]$ [S1, unofficial].
    *   Optimize division by `spp` if `spp` is a power of 2 using bit shift, else use integer division [S1, unofficial].

4.  **Compute Pixel Coordinates:**
    *   For each $idx$, compute integer grid position:
        $$y = \lfloor idx / W_{eff} \rfloor$$
        $$x = idx - y \cdot W_{eff}$$
    *   If sampling border, subtract `border_size` from $x$ and $y$ [S1, unofficial].
    *   Add `crop_offset` to $x$ and $y$ [S1, unofficial].
    *   Convert to float: $(x_f, y_f) = (x, y)$ [S1, unofficial].
    *   Add random jitter from sampler: $(x_j, y_j) = (x_f, y_f) + \text{sampler.next\_2d()}$ [S1, unofficial].
    *   Rescale to $[0, 1]^2$ relative to crop:
        $$scale = 1 / \text{crop\_size}$$
        $$offset = -\text{crop\_offset} \cdot scale$$
        $$u = x_j \cdot scale + offset$$
        $$v = y_j \cdot scale + offset$$
    *   Store adjusted coordinates $(u, v)$ [S1, unofficial].

5.  **Select Pixels (if not full grid):**
    *   Generate random indices `select_inds` of size $N_{rays}$ from $[0, W \cdot H - 1]$ [S3, unofficial].
    *   Gather $(u, v)$ coordinates corresponding to `select_inds` [S3, unofficial].

6.  **Generate Camera Rays:**
    *   Extract ray origin $\mathbf{o}$ from camera pose: $\mathbf{o} = \text{pose}[:, :3, 3]$ [S3, unofficial].
    *   Lift pixel coordinates to camera space using intrinsics $K$:
        $$\mathbf{p}_{cam} = K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$
    *   Transform to world coordinates:
        $$\mathbf{p}_{world} = \text{pose} \cdot \begin{bmatrix} \mathbf{p}_{cam} \\ 1 \end{bmatrix}$$
    *   Compute direction: $\mathbf{d} = \mathbf{p}_{world} - \mathbf{o}$ [S3, unofficial].
    *   Normalize direction: $\mathbf{d} = \mathbf{d} / \|\mathbf{d}\|$ [S3, unofficial].
    *   Expand $\mathbf{o}$ to match batch dimensions of $\mathbf{d}$ [S3, unofficial].

7.  **Reparameterization (Optional):**
    *   If `reparam` is not None:
        *   Assert `rfilter` is not a box filter and `film.sample_border()` is true [S1, unofficial].
        *   Call `reparam(ray, depth=0)` to get displacement $\mathbf{d}_{reparam}$ and determinant $J$ [S1, unofficial].
        *   Create fake interaction point $\mathbf{p} = \mathbf{o} + \mathbf{d}_{reparam}$ [S1, unofficial].
        *   Sample direction $\mathbf{d}'$ from sensor using $\mathbf{p}$ and aperture sample [S1, unofficial].
        *   Update pixel coordinates: $pos\_f = \mathbf{d}'_{uv} + \text{crop\_offset}$ [S1, unofficial].
        *   Return ray, weight, adjusted coordinates, and $J$ [S1, unofficial].

**Parameters:**
*   `resolution`: integer defining image dimensions and ray buffer size, typical value 512 [S2, unofficial].
*   `framerate.count()`: uint32_t representing accumulated samples per pixel, passed to ray generator for coherence handling [S2, unofficial].

**Pitfalls:**
*   Reparameterization requires the film to sample borders and the filter to not be a box filter, as asserted in the code [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def grid_ray_sampler(
    camera_pose: torch.Tensor,
    intrinsics: torch.Tensor,
    film_size: tuple,
    border_size: int,
    crop_offset: tuple,
    crop_size: float,
    spp: int,
    full_grid: bool,
    n_rays: int,
    reparam_func=None,
    device: str = 'cpu'
) -> tuple:
    """
    Generate primary rays using Grid Ray Sampler.
    """
    W, H = film_size
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]

    # 1. Initialize Film
    if border_size > 0:
        W_eff, H_eff = W + 2 * border_size, H + 2 * border_size
    else:
        W_eff, H_eff = W, H

    # 2. Determine Ray Count
    N_rays = W * H if full_grid else n_rays

    # 3 & 4. Compute Pixel Coordinates
    if full_grid:
        ys = torch.arange(H_eff, device=device)
        xs = torch.arange(W_eff, device=device)
        y_grid, x_grid = torch.meshgrid(ys, xs, indexing='ij')
        coords = torch.stack([x_grid, y_grid], dim=-1).reshape(-1, 2)
    else:
        total_pixels = W * H
        select_inds = torch.randint(0, total_pixels, size=(N_rays,), device=device)
        ys = select_inds // W
        xs = select_inds % W
        coords = torch.stack([xs, ys], dim=-1).float()

    # Apply border adjustment
    if border_size > 0:
        coords = coords - border_size

    # Add crop offset
    crop_offset_tensor = torch.tensor(crop_offset, device=device).float()
    coords = coords + crop_offset_tensor

    # Add jitter and rescale
    jitter = torch.rand_like(coords)
    coords_f = coords + jitter
    scale = 1.0 / crop_size
    offset = -crop_offset_tensor * scale
    uv = coords_f * scale + offset

    # 5. Select pixels (if not full grid, uv is already selected)

    # 6. Generate Camera Rays
    rays_o = camera_pose[:3, 3].unsqueeze(0).expand(N_rays, -1)

    # Lift to camera space
    p_cam_x = (uv[:, 0] - cx) / fx
    p_cam_y = (uv[:, 1] - cy) / fy
    p_cam_z = torch.ones_like(p_cam_x)
    p_cam = torch.stack([p_cam_x, p_cam_y, p_cam_z], dim=-1)

    # Transform to world
    p_world_hom = torch.cat([p_cam, torch.ones_like(p_cam[:, :1])], dim=-1)
    world_coords = torch.matmul(p_world_hom, camera_pose.t())[:, :3]

    rays_d = world_coords - rays_o
    rays_d = torch.nn.functional.normalize(rays_d, dim=-1)

    # 7. Reparameterization
    if reparam_func is not None:
        # Assert conditions: rfilter is not box, sample_border is true
        displacement, det = reparam_func(rays_o, rays_d, depth=0)
        fake_p = rays_o + displacement
        # Sample direction from sensor using fake_p and aperture sample
        # Note: Exact sensor sampling logic is not provided in sources [S1, unofficial]
        new_uv = displacement[:, :2] + crop_offset_tensor
        return rays_o, rays_d, new_uv, det

    return rays_o, rays_d
```

## Subtopics

### [Ray Sampling and Neural Rendering Pipeline](4255-ray-sampling-and-neural-rendering-pipeline.md)
This method generates camera rays from pixel coordinates and camera parameters, passes them through an implicit neural renderer, and extracts rendered features (such as RGB color or geometry) into image tensors. It differs from its siblings, which focus on specific sampling strategies (e.g., stratified, near-middle-far, or PDF-based), by encompassing the entire pipeline from ray generation to final image tensor extraction and optional saving.

### [Near-Middle-Far Ray Generation](6817-near-middle-far-ray-generation.md)
Near-Middle-Far Ray Generation divides a camera ray into two distinct segments: a linear interpolation from the near plane to a middle point, and a disparity (inverse-linear) interpolation from the middle point to the far plane. It allocates a configurable fraction of samples to the near-middle segment and the remainder to the middle-far segment.

### [Refined Ray Generation via PDF Sampling](6837-refined-ray-generation-via-pdf-sampling.md)
Refined Ray Generation via PDF Sampling improves upon the Grid Ray Sampler by concentrating sample density in regions of high volumetric importance. While the parent sampler distributes points uniformly or randomly across the ray's near-far interval, this method uses the rendering weights from a previous iteration to construct a Probability Density Function (PDF), then resamples new depth positions according to that PDF. This reduces the number of samples required to achieve high-quality rendering by focusing computational effort on opaque or complex geometry.

### [Near-Far Linear Ray Generation](6841-near-far-linear-ray-generation.md)
Near-Far Linear Ray Generation generates a list of 3D sampling points along a camera ray segment defined by near ($t_{min}$) and far ($t_{max}$) distances for a specified number of samples. It sets itself apart from its siblings by providing the foundational uniform or disparity-based spacing logic upon which stratified, probabilistic, or depth-guided variants build. Unlike Inverse CDF Ray Sampling which adapts density to learned probabilities, or Depth-Guided Supersampling which uses external depth priors, this method relies on fixed geometric intervals.

### [Batch Stratified Pixel Sampling](9144-batch-stratified-pixel-sampling.md)
Batch Stratified Pixel Sampling is a method used in neural reconstruction pipelines to select a subset of pixels for optimization at each training iteration.

### [Grid-based Stratified Camera Sampling](11819-grid-based-stratified-camera-sampling.md)
Grid-based Stratified Camera Sampling generates camera rays by uniformly covering the scene volume using a 3D stratified grid for camera positions, combined with random selection of training view orientations. It differs from the parent Grid Ray Sampler by explicitly stratifying the camera position space across the scene bounds rather than just the pixel grid, and from siblings like Near-Middle-Far Ray Generation by decoupling position stratification from view orientation selection [G].

### [Stratified Cosine-Weighted Diffuse Ray Generation](12304-stratified-cosine-weighted-diffuse-ray-generation.md)
Generates stratified cosine-weighted diffuse rays for bounded one-bounce voxel global illumination, sampling from primary hit positions. It differs from its parent Grid Ray Sampler by transforming primary intersection points into secondary GI rays using stratified sampling to reduce variance, rather than sampling camera rays directly [G]. It is distinct from Refined Ray Generation via PDF Sampling by using a fixed cosine-weighted hemisphere distribution rather than importance sampling based on surface BRDFs [G].

### Ray Unification
A technique to map every ray starting location onto a sphere circumscribed around the view cell, ensuring that identical rays have identical depth values regardless of the camera position, easing the task for the oracle network [S4]. For arbitrary views looking outside the view cell, map the ray origin to the circumscribed sphere [S4]. For 360-degree object captures, apply the scheme inversely by placing the circumscribed sphere around the object [S4]. Without ray unification, the same ray is encoded differently depending on the starting location, requiring different depth values [S4]. Ray unification adds about 0.6 dB in PSNR compared to no unification [S4].

### Candidate Generation
A procedure to generate resampling candidates by tracing rays from the camera and sharing the same set of candidates at all texels, avoiding wasteful generation for invisible texels [S5]. Initialize rs+ and rs- as arrays of Reservoirs sized to the texture [S5]. For each pixel j, loop k from 1 to m: sample xj,k from pj [S5]. For each texel i where qi(xj,k) ≠ 0, update rs+[i] with xj,k and weight max(qi(xj,k), 0)/pj(xj,k), and rs-[i] with xj,k and weight max(-qi(xj,k), 0)/pj(xj,k) [S5].

### Depth Sample Generation with Raymarching and Free Space Sampling
If `voxel_sample_num < 1`, return original samples with zeroed `ray_sdf` [S6, unofficial]. Normalize ray origins to [-1, 1] range using `xyz_to_m1p1_pts` [S6, unofficial]. Perform raymarching through the occupancy structure for 'voxel' mode with `voxel_sample_num` samples per ray: `p_acc_struct_occ_->raymarch(normalized_origin, _samples.direction, "voxel", voxel_sample_num)` [S6, unofficial]. Index original samples by raymarch result indices `ridx` [S6, unofficial]. Convert raymarch sample positions from [-1, 1] to world coordinates: `samples.xyz = m1p1_pts_to_xyz(raymarch_results.samples)` [S6, unofficial]. Convert raymarch depth samples from [-1, 1] scale to world scale and compute SDF as difference from ray depth: `samples.ray_sdf = samples.depth - depth_samples` [S6, unofficial]. If `_sample_free` is true, sample free space points using `utils::sample_free_pts(_samples, k_free_sample_num)` and concatenate to samples [S6, unofficial]. Filter out points behind the surface by keeping only those with positive `ray_sdf`: `front_idx = (samples.ray_sdf > 0).squeeze().nonzero().squeeze()` [S6, unofficial]. If `aabb_sample` is false, skip raymarching and only sample free space points [S6, unofficial].

### FlexGrid Ray Sampler
Samples rays on a flexible grid with random scaling and shifting to avoid aliasing and improve coverage during training [S7, unofficial]. Initialize N_samples_sqrt = int(sqrt(N_samples)) [S7, unofficial]. Create meshgrid h, w in [-1, 1] with shape (N_samples_sqrt, N_samples_sqrt, 1) [S7, unofficial]. Set return_indices = False [S7, unofficial]. In sample_rays(H, W): If scale_anneal > 0, compute k_iter = iterations // 1000 * 3, then min_scale = max(min_scale, max_scale * exp(-k_iter * scale_anneal)), clamp to min(0.9, min_scale) [S7, unofficial]. Else min_scale = self.min_scale [S7, unofficial]. If random_scale, sample scale ~ Uniform(min_scale, max_scale), update h = h * scale, w = w * scale [S7, unofficial]. If random_shift, compute max_offset = 1 - scale, sample h_offset ~ Uniform(0, max_offset) * (randint(2)-0.5)*2, same for w_offset [S7, unofficial]. Update h += h_offset, w += w_offset [S7, unofficial]. Return torch.cat([h, w], dim=2) [S7, unofficial]. Parameters: N_samples (total number of rays to sample), random_shift (boolean, enables random grid offset), random_scale (boolean, enables random grid scaling), min_scale (float, lower bound for random scale, default 0.25), max_scale (float, upper bound for random scale, default 1.0), scale_anneal (float, annealing rate for min_scale over iterations, default -1, disabled) [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N_{rays} \cdot \text{spp})$ for ray generation, where $N_{rays}$ is the number of rays and `spp` is samples per pixel [G]. If `full_grid` is true, $N_{rays} = W \cdot H$ [S3, unofficial].
*   **Memory Complexity:** $O(N_{rays} \cdot \text{spp})$ to store ray origins and directions [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales linearly with image resolution and number of samples [G]. Parallel execution on GPU is typical [G].
*   **Strengths:** Supports differentiable rendering via reparameterization [S1, unofficial]. Flexible sampling (full grid or random) [S3, unofficial].
*   **Limitations:** Requires careful handling of borders and filters for reparameterization [S1, unofficial].
*   **When to use:** When differentiable ray sampling is needed or when flexible pixel sampling is required [G].
*   **When not:** When importance sampling is more efficient (use Refined Ray Generation via PDF Sampling) or when specific depth distributions are needed (use Near-Middle-Far) [G].

## Background
The Grid Ray Sampler is a fundamental component in differentiable rendering pipelines, particularly those involving Signed Distance Functions (SDFs) and neural radiance fields [S1, unofficial]. It enables the generation of primary rays that can be differentiated with respect to camera parameters, facilitating optimization of camera poses and scene geometry [S1, unofficial]. The method builds on standard ray generation techniques but adds support for reparameterization to handle discontinuities in rendering [S1, unofficial].

## Sources
[S1] Differentiable Signed Distance Function Rendering, https://github.com/rgl-epfl/differentiable-sdf-rendering, fetched 2026-10-26 (unofficial)
[S2] Mike-Leo-Smith/SolidVoxelization, https://github.com/Mike-Leo-Smith/SolidVoxelization, fetched 2026-10-27 (unofficial)
[S3] megvii-research/cv-master-ex, https://github.com/megvii-research/cv-master-ex, fetched 2026-10-27 (unofficial)
[S4] DONeRF: Towards Real‐Time Rendering of Compact Neural Radiance Fields using Depth Oracle Networks, https://doi.org/10.1111/cgf.14340, fetched 2026-10-26
[S5] Parameter-space ReSTIR for Differentiable and Inverse Rendering, https://doi.org/10.1145/3588432.3591512, fetched 2026-10-27
[S6] hku-mars/GS-SDF, https://github.com/hku-mars/GS-SDF, fetched 2026-10-27 (unofficial)
[S7] sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, https://github.com/sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, fetched 2026-10-26 (unofficial)
