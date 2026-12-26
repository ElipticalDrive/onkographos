# Ray Point Sampling

Also called: Points Sampling

## Overview
Ray Point Sampling generates query points along camera rays for volume rendering and neural field training by distributing samples within a defined 3D axis-aligned bounding box (AABB) [S1][S2, unofficial]. It solves the problem of determining where to evaluate the volume density and color fields along a ray to reconstruct the scene [S1]. Unlike [Background Point Sampling](6423-background-point-sampling.md) which targets empty space outside the object, or [Uncertainty-guided Point Sampling](13488-uncertainty-guided-point-sampling.md) which targets high-error regions, this method provides a baseline uniform distribution [S1]. It builds on [Ray-Bounding Box Intersection and Sampling Preparation](2364-ray-bounding-box-intersection-and-sampling-preparation.md) which computes the intersection intervals and step distances [S2, unofficial].

## How it works
**Inputs:**
*   `rays_o`: Ray origins [S2, unofficial].
*   `rays_d`: Ray directions [S2, unofficial].
*   `xyz_min`: Bounding box minimum corner [S2, unofficial].
*   `xyz_max`: Bounding box maximum corner [S2, unofficial].
*   `near`: Near clipping distance [S2, unofficial].
*   `far`: Far clipping distance, set to $10^9$ [S2, unofficial].
*   `stepsize`: Base step size scalar [S2, unofficial].
*   `voxel_size`: Voxel size scalar used to scale step distance [S2, unofficial].
*   `is_unbounded`: Boolean flag for unbounded scenes (e.g., DTU) [S1].

**Outputs:**
*   `ray_pts`: Sample points [S2, unofficial].
*   `ray_id`: Ray indices for each point [S2, unofficial].
*   `step_id`: Step indices for each point [S2, unofficial].

**Data Structures:**
*   Points are stored in a flat array with fields `x, y, z` (float32) [G].
*   Metadata arrays `ray_id` and `step_id` align with `ray_pts` [S2, unofficial].

**Parameters:**
*   `stepdist = stepsize * voxel_size` [S2, unofficial].
*   Maximum batch size: $512 \times 64 \times 32$ points [S1].

**Steps:**
1.  **Prepare Rays:** Ensure `rays_o` and `rays_d` are contiguous in memory [S2, unofficial].
2.  **Compute Step Distance:** Calculate the physical step distance:
    $$ stepdist = stepsize \times voxel\_size $$
    [S2, unofficial]
3.  **Uniform Sampling:** Generate uniformly distributed points along each ray within the bounding box [S1]. Call the sampling kernel `sample_pts_on_rays(rays_o, rays_d, xyz_min, xyz_max, near, far, stepdist)` [S2, unofficial]. This returns `ray_pts`, `mask_outbbox`, `ray_id`, `step_id`, `N_steps`, `t_min`, `t_max` [S2, unofficial]. For standard scenes, sample 64 points per ray in the foreground area [S1].
4.  **Filter In-Bounds:** Identify points inside the bounding box:
    $$ mask\_inbbox = \neg mask\_outbbox $$
    [S2, unofficial]
    Apply `mask_inbbox` to `ray_pts`, `ray_id`, and `step_id` to discard out-of-bounds samples [S2, unofficial].
5.  **Importance Sampling:** Add 32 points per ray using importance sampling on top of the uniform samples [S1].
6.  **Unbounded Scene Handling:** If `is_unbounded` is true (e.g., DTU dataset):
    *   Sample 32 additional points in contracted space [S1].
    *   Contracted space bounds are computed using camera frustum bounds [S2, unofficial].
7.  **Return:** Output the filtered `ray_pts`, `ray_id`, and `step_id` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_point_sampling(rays_o, rays_d, xyz_min, xyz_max, near, far, stepsize, voxel_size, is_unbounded=False):
    # 1. Ensure rays are contiguous in memory
    rays_o = [r for r in rays_o] # [G] Standard memory layout operation
    rays_d = [d for d in rays_d]

    # 2. Compute step distance
    stepdist = stepsize * voxel_size

    # 3. Uniform sampling along rays within bounding box
    # [G] Standard AABB ray intersection and uniform point generation
    ray_pts, mask_outbbox, ray_id, step_id, N_steps, t_min, t_max = \
        uniform_sample_rays(rays_o, rays_d, xyz_min, xyz_max, near, far, stepdist)

    # 4. Filter points inside bounding box
    mask_inbbox = [not m for m in mask_outbbox]
    ray_pts = [p for p, m in zip(ray_pts, mask_inbbox) if m]
    ray_id = [r for r, m in zip(ray_id, mask_inbbox) if m]
    step_id = [s for s, m in zip(step_id, mask_inbbox) if m]

    # 5. Importance sampling (add 32 points per ray)
    # [G] Standard importance sampling queries a coarse density field and resamples
    importance_pts, importance_ids, importance_steps = \
        importance_sample(rays_o, rays_d, xyz_min, xyz_max, stepdist, num_extra=32)
    ray_pts = ray_pts + importance_pts
    ray_id = ray_id + importance_ids
    step_id = step_id + importance_steps

    # 6. Unbounded scene handling
    if is_unbounded:
        # [G] Contracted space bounds are computed from camera frustums
        contracted_xyz_min, contracted_xyz_max = compute_contracted_bounds(rays_o, rays_d, near)
        extra_pts, extra_mask, extra_ids, extra_steps, _, _, _ = \
            uniform_sample_rays(rays_o, rays_d, contracted_xyz_min, contracted_xyz_max, near, far, stepdist)
        extra_mask_in = [not m for m in extra_mask]
        ray_pts = ray_pts + [p for p, m in zip(extra_pts, extra_mask_in) if m]
        ray_id = ray_id + [r for r, m in zip(extra_ids, extra_mask_in) if m]
        step_id = step_id + [s for s, m in zip(extra_steps, extra_mask_in) if m]

    return ray_pts, ray_id, step_id

def uniform_sample_rays(rays_o, rays_d, xyz_min, xyz_max, near, far, stepdist):
    # [G] Standard implementation: compute ray-AABB intersection intervals,
    # clamp to [near, far], and generate points at t = t_min + i * stepdist
    pass

def importance_sample(rays_o, rays_d, xyz_min, xyz_max, stepdist, num_extra):
    # [G] Standard implementation: query coarse density, compute CDF, resample
    pass

def compute_contracted_bounds(rays_o, rays_d, near):
    # [G] Standard implementation: compute frustum planes at near distance,
    # find tightest bounding box containing all frustum corners
    pass
```

## Subtopics

### Fine-stage Points Sampling
Filters out rays that do not intersect known free space [S3]. Adjusts the near- and far-bounds ($t_{near}$ and $t_{far}$) to the endpoints of the ray-box intersection [S3]. Does not adjust $t_{near}$ if the ray origin $x_0$ is already inside the BBox [S3]. This optimizes efficiency by skipping free space queries [S3].

### Edge Sample Retrieval
Retrieves samples lying on an edge defined by two vertices by filtering samples based on their distance from the ray origin [S4]. It iterates through a list of samples and selects those where the distance from the ray origin is between the distances of the two edge vertices [S4].

### [Random Point Sampling in Bounds](3914-random-point-sampling-in-bounds.md)
Generates uniformly distributed random points within a specified 3D axis-aligned bounding box (AABB) defined by minimum and maximum bounds. It solves the problem of initializing ray origins or query points for volume rendering and neural field training by ensuring spatial coverage without bias. Unlike [Background Point Sampling](6423-background-point-sampling.md) which targets empty space, or [Uncertainty-guided Point Sampling](13488-uncertainty-guided-point-sampling.md) which targets high-error regions, this method provides a baseline uniform distribution.

### [Background Point Sampling](6423-background-point-sampling.md)
Background Point Sampling generates sample points along rays for regions outside the object's bounding box to ensure accurate appearance modeling during optimization. It uses a non-uniform distribution controlled by a preservation parameter, allocating samples based on depth relative to the foreground object.

### [Uncertainty-guided Point Sampling](13488-uncertainty-guided-point-sampling.md)
Uncertainty-guided point sampling selects 2D coordinates within bounding boxes by prioritizing regions of high prediction uncertainty. It oversamples points randomly, selects a fraction via an uncertainty function, and fills the remainder with random points.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources. Maximum batch size is limited to $512 \times 64 \times 32$ points [S1].
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
*   **Origin:** Not given in the sources.
*   **History and Development:** Not given in the sources.
*   **Usage:** The method is commonly used in frameworks like Direct Voxel Grid Optimization (DVGO) and its variants [S2, unofficial].

## Sources
[S1] Volumetric Surfaces: Representing Fuzzy Geometries with Layered Meshes, https://doi.org/10.1109/cvpr52734.2025.01991, fetched 2026-10-26
[S2] gkouros/ref-dvgo, https://github.com/gkouros/ref-dvgo, fetched 2026-10-28 (unofficial)
[S3] Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00538, fetched 2026-10-26
[S4] Detail sculpting using cubical marching squares, https://doi.org/10.1145/1152399.1152402, fetched 2026-11-06
