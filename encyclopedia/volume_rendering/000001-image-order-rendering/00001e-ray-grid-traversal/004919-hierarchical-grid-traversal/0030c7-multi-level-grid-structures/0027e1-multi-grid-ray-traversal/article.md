# Multi-Grid Ray Traversal

Also called: Grid Traversal (Multi-Grid), Ray traversal through multiple voxel grids

## Overview
Multi-Grid Ray Traversal traverses rays through multiple binary occupancy grids to generate ray intervals, sample positions, and termination planes [S1, S2, S3, unofficial]. It solves the problem of efficiently sampling volumetric data represented by hierarchical or multiple grids by combining pre-computed ray-AABB intersections with voxel-level traversal [S2, S3, unofficial]. Unlike single-grid traversal, it handles multiple grid levels simultaneously, sorting intersection events to determine traversal order and prioritizing the first grid's occupancy status in overlapping regions [S2, unofficial]. It builds on [Multi-level Grid Structures](6354-multi-level-grid-structures.md) by explicitly managing traversal logic across these levels [S2, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `rays_o`: Ray origins, shape `[n_rays, 3]` [S2, S3, unofficial].
    *   `rays_d`: Ray directions, shape `[n_rays, 3]` [S2, S3, unofficial].
    *   `binaries`: Binary occupancy grids, shape `[n_grids, resx, resy, resz]` [S2, S3, unofficial]. All grids share the same resolution [S2, S3, unofficial].
    *   `aabbs`: Axis-aligned bounding boxes for each grid, shape `[n_grids, 6]` (min/max x, y, z) [S1, S2, S3, unofficial].
    *   `t_sorted`: Optional pre-computed sorted intersection times, shape `[n_rays, n_grids * 2]` [S2, S3, unofficial].
    *   `t_indices`: Optional pre-computed sorted grid indices, shape `[n_rays, n_grids * 2]` [S2, S3, unofficial].
    *   `hits`: Optional pre-computed hit flags, shape `[n_rays, n_grids]` [S2, S3, unofficial].
    *   `near_planes`: Optional per-ray near plane distances, shape `[n_rays]` [S3, unofficial].
    *   `far_planes`: Optional per-ray far plane distances, shape `[n_rays]` [S3, unofficial].
    *   `rays_mask`: Optional boolean mask for valid rays, shape `[n_rays]` [S2, S3, unofficial].
    *   `step_size`: Fixed step size for marching. Default `1e-3` [S2, S3, unofficial].
    *   `cone_angle`: Cone angle for linearly-increased step size. `0.0` means constant step size. Default `0.0` [S1, S2, S3, unofficial].
    *   `traverse_steps_limit`: Maximum number of traversal steps per ray. `-1` means unlimited. Default `-1` [S2, S3, unofficial].
    *   `over_allocate`: Boolean flag to over-allocate memory for outputs. Requires `traverse_steps_limit > 0` if `True` [S1, S2, S3, unofficial].
    *   `eps`: Epsilon for traversal setup. Default `1e-6` [S2, unofficial].
    *   `compute_intervals`, `compute_samples`, `compute_terminate_planes`: Boolean flags to enable specific outputs [S3, unofficial].
*   **Outputs:**
    *   `intervals`: Traversal intervals per ray [S2, unofficial].
    *   `samples`: Sample positions within each interval [S2, unofficial].
    *   `terminated_t`: Termination planes (t values) for each ray, shape `[n_rays]` [S2, S3, unofficial].

**Data Structures:**
*   **RaySpec:** Contains `rays_o`, `rays_d`, `near_planes`, `far_planes` [S2, unofficial].
*   **PackedRaySegmentsSpec:** Stores `intervals` and `samples` with chunked memory layouts via `chunk_cnts` (counts per ray) and `chunk_starts` (offsets) [S2, unofficial].
*   **Binary Grid:** A 4D boolean tensor `[resx, resy, resz]` representing voxel occupancy [S2, S3, unofficial].

**Numbered Steps:**
1.  **Initialization:** Initialize `rays_mask` to all-ones boolean tensor `[n_rays]` if `None` [S3, unofficial]. Initialize `near_planes` to zeros `[n_rays]` if `None` [S3, unofficial]. Initialize `far_planes` to infinity `[n_rays]` if `None` [S3, unofficial] [G]. If `t_sorted`, `t_indices`, or `hits` are `None`, compute ray-AABB intersections using `ray_aabb_intersect(rays_o, rays_d, aabbs)` to get `t_mins`, `t_maxs`, and `hits` [S3, unofficial]. Concatenate `t_mins` and `t_maxs` along the last dimension and sort them to get `t_sorted` and `t_indices` [S2, S3, unofficial]. `t_sorted` has shape `[n_rays, n_grids * 2]` and `t_indices` has shape `[n_rays, n_grids * 2]` [S2, unofficial].
2.  **Parallel Setup:** Parallelize over rays using thread indices: `tid = blockIdx.x * blockDim.x + threadIdx.x` [S2, unofficial]. Skip rays where `rays_mask[tid]` is false or `chunk_cnts[tid] == 0` on non-first passes [S2, unofficial]. Set base indices for intersections: `base_hits = tid * n_grids`, `base_t_sorted = tid * n_grids * 2` [S2, unofficial].
3.  **Interval Processing Loop:** Loop over intersections `i` from `base_t_sorted` to `base_t_sorted + n_grids * 2 - 1` [S2, unofficial]. Compute interval bounds: `this_tmin = fmaxf(t_sorted[i], near_planes[tid])` and `this_tmax = fminf(t_sorted[i + 1], far_planes[tid])` [S2, unofficial]. Skip if `this_tmin >= this_tmax` (invalid/degenerate interval) [S2, unofficial].
4.  **Step Size Adjustment (Discontinuous Traversal):** If `!continuous` (or handling new grid entry), adjust `t_last` [S2, unofficial]. If `step_size <= 0.0f`, set `t_last = this_tmin` [S2, unofficial]. Else, march forward using `dt = _calc_dt(t_last, cone_angle, step_size, 1e10f)` until `t_last + dt * 0.5f >= this_tmin` [S2, unofficial].
5.  **Voxel Traversal Setup:** Setup traversal for the current AABB using `setup_traversal(ray, this_tmin, this_tmax, eps, aabb, resolution, delta, tdist, step_index, current_index, final_index)` [S2, unofficial]. `aabb` is the bounding box of the current grid level [S2, unofficial]. `resolution` is `[resx, resy, resz]` [S2, unofficial]. `delta` is the voxel size [G]. `tdist` is the distance along the ray [G]. `step_index`, `current_index`, `final_index` track traversal progress [G].
6.  **Traversal and Sampling:** Perform voxel traversal within the interval `[this_tmin, this_tmax]` using DDA or similar arithmetic traversal [G]. Record samples and intervals based on `compute_samples` and `compute_intervals` flags [S3, unofficial].
7.  **Termination:** If `traverse_steps_limit` is reached, terminate the ray [S2, S3, unofficial]. Record `terminated_t` for the ray [S2, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def ray_aabb_intersect(rays_o, rays_d, aabbs):
    """
    Compute ray-AABB intersections.
    rays_o: [n_rays, 3]
    rays_d: [n_rays, 3]
    aabbs: [n_grids, 6] (min_x, min_y, min_z, max_x, max_y, max_z)
    Returns:
        t_mins: [n_rays, n_grids]
        t_maxs: [n_rays, n_grids]
        hits: [n_rays, n_grids] (bool)
    """
    rays_o = torch.as_tensor(rays_o, dtype=torch.float32)
    rays_d = torch.as_tensor(rays_d, dtype=torch.float32)
    aabbs = torch.as_tensor(aabbs, dtype=torch.float32)
    
    n_rays = rays_o.shape[0]
    n_grids = aabbs.shape[0]
    t_mins = torch.full((n_rays, n_grids), float('inf'), device=rays_o.device)
    t_maxs = torch.full((n_rays, n_grids), float('-inf'), device=rays_o.device)
    hits = torch.zeros((n_rays, n_grids), dtype=torch.bool, device=rays_o.device)

    for g in range(n_grids):
        min_b = aabbs[g, :3]
        max_b = aabbs[g, 3:]
        
        # Ray-AABB intersection for each ray
        inv_d = torch.where(rays_d == 0, torch.full_like(rays_d, float('inf')), 1.0 / rays_d)
        t1 = (min_b - rays_o) * inv_d
        t2 = (max_b - rays_o) * inv_d
        t_min = torch.min(t1, t2)
        t_max = torch.max(t1, t2)
        
        # Global t_min is max of component mins
        t_min_g = torch.max(t_min, dim=1).values
        # Global t_max is min of component maxs
        t_max_g = torch.min(t_max, dim=1).values
        
        # Check for hit
        hit = (t_min_g <= t_max_g) & (t_max_g >= 0)
        hits[:, g] = hit
        t_mins[:, g] = torch.where(hit, t_min_g, float('inf'))
        t_maxs[:, g] = torch.where(hit, t_max_g, float('-inf'))
        
    return t_mins, t_maxs, hits

def setup_traversal(ray_o, ray_d, t_min, t_max, eps, aabb, resolution, delta):
    """
    Setup DDA traversal parameters.
    ray_o: [3]
    ray_d: [3]
    t_min, t_max: float
    aabb: [6]
    resolution: [3]
    delta: [3] (voxel size)
    Returns:
        step_index, current_index, final_index, tdist, delta_inv, etc.
    """
    # Calculate voxel size
    min_b = aabb[:3]
    max_b = aabb[3:]
    delta = (max_b - min_b) / torch.tensor(resolution, dtype=ray_o.dtype, device=ray_o.device)
    
    # Entry point in voxel coordinates
    # t_entry = t_min
    # p_entry = ray_o + ray_d * t_entry
    # voxel_entry = (p_entry - min_b) / delta
    
    # DDA initialization
    # step = sign(ray_d)
    # t_delta = delta / abs(ray_d)
    # t_max_step = t_delta / abs(ray_d) # Time to cross one voxel
    
    # This is a placeholder for the actual DDA setup logic
    # which involves calculating initial voxel, step direction, and t_max for each axis
    pass

def traverse_grids_kernel(rays_o, rays_d, binaries, aabbs, t_sorted, t_indices, hits, 
                          near_planes, far_planes, rays_mask, step_size, cone_angle, 
                          traverse_steps_limit, over_allocate, eps, compute_intervals, 
                          compute_samples, compute_terminate_planes):
    """
    CUDA kernel for multi-grid ray traversal.
    """
    n_rays = rays_o.shape[0]
    n_grids = binaries.shape[0]
    
    # Initialize outputs
    # ... (allocation logic based on over_allocate and traverse_steps_limit)
    
    for tid in range(n_rays):
        if not rays_mask[tid]:
            continue
            
        # Initialize near/far planes if not provided
        if near_planes is None:
            near_plane = 0.0
        else:
            near_plane = near_planes[tid]
            
        if far_planes is None:
            far_plane = float('inf')
        else:
            far_plane = far_planes[tid]
            
        # Get sorted intersections for this ray
        # t_sorted[tid] has shape [n_grids * 2]
        # t_indices[tid] has shape [n_grids * 2]
        
        # Iterate through sorted intersections to form intervals
        # Assuming t_sorted contains both entry and exit times, sorted
        # Intervals are formed by consecutive pairs
        for i in range(0, n_grids * 2, 2):
            if i + 1 >= n_grids * 2:
                break
                
            t_start = t_sorted[tid, i]
            t_end = t_sorted[tid, i + 1]
            
            # Clamp to near/far planes
            this_tmin = max(t_start, near_plane)
            this_tmax = min(t_end, far_plane)
            
            # Skip invalid intervals
            if this_tmin >= this_tmax:
                continue
                
            # Determine which grid this interval belongs to
            # The source uses t_indices to determine the grid level
            # Assuming t_indices[i] gives the grid ID for the interval starting at t_sorted[i]
            grid_id = t_indices[tid, i]
            
            # Get AABB for this grid
            aabb = aabbs[grid_id]
            
            # Setup traversal
            # ... (call setup_traversal)
            
            # Perform voxel traversal
            # ... (DDA loop)
            
            # Record samples and intervals
            # ... (update chunk_cnts, chunk_starts, samples, intervals)
            
            # Check step limit
            if traverse_steps_limit > 0 and steps_count >= traverse_steps_limit:
                break

def traverse_grids(rays_o, rays_d, binaries, aabbs, t_sorted=None, t_indices=None, hits=None,
                   near_planes=None, far_planes=None, rays_mask=None, step_size=1e-3, 
                   cone_angle=0.0, traverse_steps_limit=-1, over_allocate=False, eps=1e-6,
                   compute_intervals=True, compute_samples=True, compute_terminate_planes=True):
    """
    Python-bound function to call the CUDA kernel.
    """
    n_rays = rays_o.shape[0]
    n_grids = binaries.shape[0]
    
    # Initialize masks and planes
    if rays_mask is None:
        rays_mask = torch.ones(n_rays, dtype=torch.bool, device=rays_o.device)
    if near_planes is None:
        near_planes = torch.zeros(n_rays, device=rays_o.device)
    if far_planes is None:
        far_planes = torch.full((n_rays,), float('inf'), device=rays_o.device)
        
    # Compute intersections if not provided
    if t_sorted is None or t_indices is None or hits is None:
        t_mins, t_maxs, hits = ray_aabb_intersect(rays_o, rays_d, aabbs)
        
        # Concatenate and sort
        # t_vals: [n_rays, n_grids * 2]
        # t_indices: [n_rays, n_grids * 2]
        t_vals = torch.cat([t_mins, t_maxs], dim=1)
        t_idx = torch.cat([torch.arange(n_grids, device=rays_o.device).unsqueeze(0).expand(n_rays, -1),
                           torch.arange(n_grids, device=rays_o.device).unsqueeze(0).expand(n_rays, -1)], dim=1)
        
        # Sort along the last dimension
        t_sorted, sorted_indices = torch.sort(t_vals, dim=1)
        t_indices = torch.gather(t_idx, 1, sorted_indices)
        
    # Call CUDA kernel
    # ... (implementation details omitted, calling _C.traverse_grids)
    
    return intervals, samples, terminated_t
```

**Parameters with Typical Values:**
*   `step_size`: `1e-3` [S2, S3, unofficial].
*   `cone_angle`: `0.0` [S1, S2, S3, unofficial].
*   `traverse_steps_limit`: `-1` (unlimited) [S2, S3, unofficial].
*   `eps`: `1e-6` [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Over-allocation:** If `over_allocate` is `True`, `traverse_steps_limit` must be set and greater than `0` [S1, S3, unofficial].
*   **Invalid Intervals:** If `this_tmin >= this_tmax`, the interval is skipped to prevent degenerate marching [S2, unofficial].
*   **Discontinuous Traversal:** When entering a new grid interval, `t_last` must be advanced to align with `this_tmin` before starting voxel traversal, otherwise samples will be misaligned [S2, unofficial].
*   **Overlapping Grids:** The ordering of grids matters. The first grid's occupancy status overwrites the second grid's if they overlap [S2, unofficial].
*   **Non-differentiable:** The function is not differentiable to any inputs [S1, S3, unofficial].

## Subtopics

### [Ray Marching Particle Grid Traversal](5182-ray-marching-particle-grid-traversal.md)
A hybrid technique using low-resolution grids for culling and high-resolution for hit testing, optimizing particle sphere tests. Choose when dealing with particle systems.

### [Multi-Grid Ray Traversal with Adaptive Step Size](14341-multi-grid-ray-traversal-with-adaptive-step-size.md)
A CUDA kernel handling overlapping grids with priority and adaptive step sizing based on cone angle. Choose when explicit grid-level priority and adaptive stepping are required.

## Operating characteristics
*   **Time Complexity:** Sorting intersections is $O(N \log N)$ where $N$ is the number of grid intersections per ray [S2, unofficial]. Voxel traversal is proportional to the number of occupied voxels along the ray.
*   **Memory Complexity:** $O(N \cdot M)$ for storing sorted intersections and hit flags, where $N$ is the number of rays and $M$ is the number of grids [S2, unofficial]. Output storage depends on the number of samples, which can be bounded by `traverse_steps_limit` if `over_allocate` is used [S3, unofficial].
*   **Measured Performance:** Used in NeRF acceleration libraries like NerfAcc [S2, unofficial]. Benchmarks show significant speedups on NeRF-Synthetic and Tanks&Temple datasets compared to unaccelerated rendering [S2, unofficial].
*   **Strengths:** Efficiently handles multiple grid levels, skips empty space, and supports adaptive step sizes.
*   **Limitations:** Not differentiable. Requires pre-computation of ray-AABB intersections [S3, unofficial]. Overlapping grids require careful ordering [S2, unofficial].
*   **When to Use:** When rendering volumetric data represented by hierarchical or multiple binary grids, especially in NeRF training/inference.
*   **When Not to Use:** When differentiability is required [S1, S3, unofficial]. When grids are not axis-aligned or uniform.

## Background
Multi-Grid Ray Traversal is a technique used in efficient NeRF rendering, particularly in libraries like NerfAcc [S2, unofficial]. It was developed to accelerate the sampling process in Neural Radiance Fields by leveraging occupancy grids to skip empty space and handle multiple resolution levels [S2, unofficial]. The method is implemented in C++/CUDA and exposed via Python bindings [S2, S3, unofficial]. It is used in various NeRF training pipelines, including TensoRF, K-Planes, and TiNeuVox [S2, unofficial].

## Sources
[S1] taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
[S2] nerfacc, https://github.com/nerfstudio-project/nerfacc, fetched 2026-10-26 (unofficial)
[S3] CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
