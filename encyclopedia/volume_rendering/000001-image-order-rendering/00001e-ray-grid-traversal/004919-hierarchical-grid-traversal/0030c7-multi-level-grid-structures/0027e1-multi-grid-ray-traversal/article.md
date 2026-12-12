# Multi-Grid Ray Traversal

Also called: Grid Traversal (Multi-Grid), Ray traversal through multiple voxel grids

## Overview
Multi-Grid Ray Traversal traverses rays through multiple binary occupancy grids to generate ray intervals, sample positions, and termination planes [S1, unofficial]. It handles multiple grid levels (mipmaps) and axis-aligned bounding boxes (AABBs) by pre-computing ray-AABB intersections, sorting entry/exit events, and performing voxel traversal within valid intervals [S2, unofficial]. Unlike [Multi-Level Array Grid](3329-multi-level-array-grid.md) which uses a single hierarchical structure, this method explicitly manages multiple independent or overlapping grids, prioritizing the first grid's occupancy status in overlapping regions [S1, unofficial]. It differs from [Ray Marching Particle Grid Traversal](5182-ray-marching-particle-grid-traversal.md) by supporting arbitrary grid hierarchies with sorted intersection events rather than relying on density accumulation [S1, unofficial].

## How it works
**Inputs:**
*   `rays_o`: Ray origins, shape `[n_rays, 3]` [S2, unofficial].
*   `rays_d`: Ray directions, shape `[n_rays, 3]` [S2, unofficial].
*   `binaries`: Binary occupancy grids, shape `[n_grids, resx, resy, resz]` [S3, unofficial]. All grids share the same resolution [S2, unofficial].
*   `aabbs`: AABBs for the grids, shape `[n_grids, 6]` storing `{xmin, ymin, zmin, xmax, ymax, zmax}` [S1, unofficial].
*   `near_planes`: Per-ray near plane distances, shape `[n_rays]`. Default: zeros [S3, unofficial].
*   `far_planes`: Per-ray far plane distances, shape `[n_rays]`. Default: infinity [S3, unofficial].
*   `rays_mask`: Mask for valid rays, shape `[n_rays]`. Default: all-ones [S3, unofficial].
*   `t_sorted`: Pre-computed sorted intersection times, shape `[n_rays, n_grids * 2]`. If None, computed from `aabbs` [S3, unofficial].
*   `t_indices`: Pre-computed sorted t indices, shape `[n_rays, n_grids * 2]`. If None, computed from `aabbs` [S3, unofficial].
*   `hits`: Pre-computed hit flags, shape `[n_rays, n_grids]`. If None, computed from `aabbs` [S3, unofficial].
*   `step_size`: Fixed step size for sampling. Default: `1e-3` [S3, unofficial].
*   `cone_angle`: Cone angle for linearly-increased step size. `0.0` means constant step size. Default: `0.0` [S1, unofficial].
*   `traverse_steps_limit`: Maximum number of traversal steps per ray. `-1` means unlimited. Default: `-1` [S3, unofficial].
*   `over_allocate`: Whether to over-allocate memory for outputs. Requires `traverse_steps_limit > 0` if True [S1, unofficial].
*   `eps`: Epsilon for traversal setup. Default: `1e-6f` [S2, unofficial].

**Outputs:**
*   `intervals`: Ray segment intervals [S2, unofficial].
*   `samples`: Sample positions within intervals [S2, unofficial].
*   `terminate_planes`: Termination t values per ray, shape `[n_rays]` [S2, unofficial].

**Data Structures:**
*   `PackedRaySegmentsSpec`: Stores traversal intervals and sample positions per ray, supporting chunked memory layouts via `chunk_cnts` and `chunk_starts` [S2, unofficial].

**Steps:**
1.  **Initialization:**
    *   If `near_planes` is None, initialize to zeros with shape `[n_rays]` [S3, unofficial].
    *   If `far_planes` is None, initialize to infinity with shape `[n_rays]` [S3, unofficial].
    *   If `rays_mask` is None, initialize to all-ones boolean tensor with shape `[n_rays]` [S3, unofficial].
    *   If `traverse_steps_limit` is None, set to `-1` [S3, unofficial].
    *   If `t_sorted`, `t_indices`, or `hits` are None, compute ray-AABB intersections using `ray_aabb_intersect(rays_o, rays_d, aabbs)` to get `t_mins`, `t_maxs`, and `hits` [S3, unofficial].
    *   Concatenate `t_mins` and `t_maxs` along the last dimension and sort them to get `t_sorted` and `t_indices` [S2, unofficial].

2.  **Parallel Execution Setup:**
    *   Parallelize over rays using grid/block indices: `tid = blockIdx.x * blockDim.x + threadIdx.x` [S2, unofficial].
    *   Skip rays where `rays_mask` is false or `chunk_cnts[tid] == 0` on non-first passes [S2, unofficial].
    *   Initialize ray spec with origins, directions, near/far planes [S2, unofficial].
    *   Set base indices for intersections: `base_hits = tid * n_grids`, `base_t_sorted = tid * n_grids * 2` [S2, unofficial].

3.  **Interval Processing:**
    *   Loop over intersections `i` from `base_t_sorted` to `base_t_sorted + n_grids * 2 - 1` [S2, unofficial].
    *   Determine `is_entering = t_indices[i] < n_grids` and `level = t_indices[i] % n_grids` [S2, unofficial].
    *   Compute interval bounds: `this_tmin = fmaxf(t_sorted[i], near_plane)` and `this_tmax = fminf(t_sorted[i + 1], far_plane)` [S2, unofficial].
    *   Skip if `this_tmin >= this_tmax` (invalid interval) [S2, unofficial].

4.  **Step Size Adjustment (Discontinuous Traversal):**
    *   If `!continuous`, adjust `t_last`:
        *   If `step_size <= 0.0f`, set `t_last = this_tmin` [S2, unofficial].
        *   Else, march forward using `dt = _calc_dt(t_last, cone_angle, step_size, 1e10f)` until `t_last + dt * 0.5f >= this_tmin` [S2, unofficial].

5.  **Voxel Traversal:**
    *   Setup traversal for the current AABB using `setup_traversal(ray, this_tmin, this_tmax, eps, aabb, resolution, delta, tdist, step_index, current_index, final_index)` [S2, unofficial].
    *   Perform voxel traversal to generate samples and intervals [S3, unofficial].

6.  **Kernel Call:**
    *   Call the C++ kernel `traverse_grids` with rays, grids, intersections, and options to produce intervals, samples, and termination planes [S2, unofficial].
    *   Options: `compute_intervals`, `compute_samples`, `compute_terminate_planes` set to True [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_grids_kernel(rays_o, rays_d, binaries, aabbs, near_planes=None, far_planes=None, 
                          rays_mask=None, t_sorted=None, t_indices=None, hits=None, 
                          step_size=1e-3, cone_angle=0.0, traverse_steps_limit=-1, 
                          over_allocate=False, eps=1e-6):
    # 1. Initialization
    if near_planes is None:
        near_planes = torch.zeros(rays_o.shape[0], device=rays_o.device)
    if far_planes is None:
        far_planes = torch.full((rays_o.shape[0],), float('inf'), device=rays_o.device)
    if rays_mask is None:
        rays_mask = torch.ones(rays_o.shape[0], dtype=torch.bool, device=rays_o.device)
    if traverse_steps_limit is None:
        traverse_steps_limit = -1
        
    # Compute intersections if not provided
    if t_sorted is None or t_indices is None or hits is None:
        t_mins, t_maxs, hits = ray_aabb_intersect(rays_o, rays_d, aabbs)
        # Concatenate and sort
        t_all = torch.cat([t_mins, t_maxs], dim=-1)
        t_sorted, t_indices = torch.sort(t_all, dim=-1)
        # hits shape: [n_rays, n_grids]
        
    # 2. Parallel Execution (Conceptual CUDA Kernel Logic)
    tid = blockIdx.x * blockDim.x + threadIdx.x
    if tid >= rays_o.shape[0]:
        return
        
    if not rays_mask[tid]:
        return
        
    # Base indices
    base_hits = tid * aabbs.shape[0]
    base_t_sorted = tid * aabbs.shape[0] * 2
    
    n_grids = aabbs.shape[0]
    near_plane = near_planes[tid]
    far_plane = far_planes[tid]
    
    # 3. Interval Processing
    # Loop over sorted intersections
    for i in range(base_t_sorted, base_t_sorted + n_grids * 2):
        # Determine if entering or exiting
        # Note: t_indices[i] contains the grid index. 
        # In the source, t_indices[i] < n_grids implies entering? 
        # Actually, t_indices usually stores the grid ID. 
        # The source says: is_entering = t_indices[i] < n_grids. 
        # This implies t_indices stores 0..n_grids-1 for mins and n_grids..2n_grids-1 for maxs?
        # Or it stores the grid ID and we check against the sorted order?
        # Let's follow the source literally:
        is_entering = t_indices[i] < n_grids
        level = t_indices[i] % n_grids
        
        # Get bounds
        # t_sorted[i] is the current intersection time
        # t_sorted[i+1] is the next intersection time
        # We need to handle the loop carefully to get pairs
        pass # Simplified for pseudocode clarity; actual implementation handles pairs
        
    # 4. Step Size Adjustment
    # If discontinuous, align t_last
    if not continuous:
        if step_size <= 0.0:
            t_last = this_tmin
        else:
            while t_last + calc_dt(t_last, cone_angle, step_size, 1e10) * 0.5 < this_tmin:
                t_last += calc_dt(t_last, cone_angle, step_size, 1e10)
                
    # 5. Voxel Traversal
    setup_traversal(ray, this_tmin, this_tmax, eps, aabb, resolution, delta, tdist, step_index, current_index, final_index)
    
    # 6. Kernel Call
    # traverse_grids(rays, grids, intersections, options)
```

## Subtopics

### [Ray Marching Particle Grid Traversal](5182-ray-marching-particle-grid-traversal.md)
A hybrid technique using low-resolution grids for culling and high-resolution for hit testing, optimizing particle sphere tests. Choose when dealing with particle systems where density accumulation is preferred over explicit grid priority.

### [Multi-Grid Ray Traversal with Adaptive Step Size](14341-multi-grid-ray-traversal-with-adaptive-step-size.md)
A CUDA kernel handling overlapping grids with priority and adaptive step sizing based on cone angle. Choose when explicit grid-level priority and adaptive stepping are required.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays and the number of grid intersections per ray. Sorting intersections is $O(N \log N)$ where $N$ is the number of grids [S2, unofficial].
*   **Memory Complexity:** Proportional to $O(n\_rays \times n\_grids)$ for storing intersection data and output intervals/samples [S2, unofficial].
*   **Performance:** Accelerates NeRF training significantly (e.g., TensoRF on NeRF-Synthetic) by reducing redundant ray marching in empty space [S2, unofficial].
*   **Strengths:** Handles multiple independent grids; explicit overlap handling; adaptive step size; efficient empty space skipping [S1, unofficial].
*   **Limitations:** Not differentiable to any inputs [S3, unofficial]. Overlapping grids require careful ordering as the first grid's occupancy takes precedence [S2, unofficial].
*   **When to use:** When rendering scenes with multiple distinct occupancy grids or hierarchical grids where explicit interval management is needed [S1, unofficial].
*   **When not to use:** When differentiability is required for the traversal step [S3, unofficial].

## Background
Multi-Grid Ray Traversal is implemented in the `nerfacc` library, an efficient sampling acceleration toolbox for NeRFs [S2, unofficial]. It was introduced in the paper "NerfAcc: Efficient Sampling Accelerates NeRFs" by Li et al. (2023) [S2, unofficial]. The method is used in various NeRF implementations including TensoRF, K-Planes, and T-NeRF to accelerate training and rendering by efficiently culling empty space across multiple grid levels [S2, unofficial].

## Sources
[S1] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
[S2] nerfstudio-project/nerfacc, https://github.com/nerfstudio-project/nerfacc, fetched 2026-10-26 (unofficial)
[S3] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
