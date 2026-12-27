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
*   **Binary Grid:** A 4D boolean tensor `[n_grids, resx, resy, resz]` representing voxel occupancy across multiple levels [S2, S3, unofficial].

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
    """Compute ray-AABB intersections.
    rays_o: [n_rays, 3]
    rays_d: [n_rays, 3]
    aabbs: [n_grids, 6] (min_x, min_y, min_z, max_x, max_y, max_z)
    Returns: t_mins [n_rays, n_grids], t_maxs [n_rays, n_grids], hits [n_rays, n_grids]
    """
    rays_o = torch.as_tensor(rays_o, dtype=torch.float32)
    rays_d = torch.as_tensor(rays_d, dtype=torch.float32)
    aabbs = torch.as_tensor(aabbs, dtype=torch.float32)
    n_rays = rays_o.shape[0]
    n_grids = aabbs.shape[0]
    t_mins = torch.full((n_rays, n_grids), float('inf'), device=rays_o.device)
    t_maxs = torch.full((n_rays, n_grids), float('-inf'), device=rays_o.device)
    hits = torch.zeros((n_rays, n_grids), dtype=torch.bool, device=rays_o.device)
    
    inv_d = torch.where(rays_d.abs() > 1e-8, 1.0 / rays_d, torch.full_like(rays_d, float('inf')))
    min_b = aabbs[:, :3].unsqueeze(0)
    max_b = aabbs[:, 3:].unsqueeze(0)
    rays_o_exp = rays_o.unsqueeze(1)
    
    t1 = (min_b - rays_o_exp) * inv_d.unsqueeze(1)
    t2 = (max_b - rays_o_exp) * inv_d.unsqueeze(1)
    t_min = torch.min(t1, t2, dim=2).values
    t_max = torch.max(t1, t2, dim=2).values
    
    t_min_g = torch.max(t_min, dim=2).values
    t_max_g = torch.min(t_max, dim=2).values
    hit = (t_min_g <= t_max_g) & (t_max_g >= 0)
    hits = hit
    t_mins = torch.where(hit, t_min_g, float('inf'))
    t_maxs = torch.where(hit, t_max_g, float('-inf'))
    return t_mins, t_maxs, hits

def _calc_dt(t_last, cone_angle, step_size, max_dt):
    dt = step_size * (1.0 + cone_angle * t_last)
    return min(dt, max_dt)

def setup_traversal(ray_o, ray_d, t_min, t_max, eps, aabb, resolution):
    min_b = aabb[:3]
    max_b = aabb[3:]
    delta = (max_b - min_b) / torch.tensor(resolution, dtype=ray_o.dtype, device=ray_o.device)
    delta_inv = 1.0 / delta
    step = torch.sign(ray_d)
    t_delta = delta / torch.abs(ray_d)
    
    p_entry = ray_o + ray_d * t_min
    voxel_entry = (p_entry - min_b) / delta
    current_index = torch.floor(voxel_entry).long()
    current_index = torch.clamp(current_index, 0, torch.tensor(resolution) - 1)
    
    tdist = t_min
    final_index = torch.tensor(resolution) - 1
    return current_index, step, t_delta, tdist, final_index, delta

def traverse_grids(rays_o, rays_d, binaries, aabbs, t_sorted=None, t_indices=None, hits=None,
                   near_planes=None, far_planes=None, rays_mask=None, step_size=1e-3, 
                   cone_angle=0.0, traverse_steps_limit=-1, over_allocate=False, eps=1e-6,
                   compute_intervals=True, compute_samples=True, compute_terminate_planes=True):
    n_rays = rays_o.shape[0]
    n_grids = binaries.shape[0]
    
    if rays_mask is None:
        rays_mask = torch.ones(n_rays, dtype=torch.bool, device=rays_o.device)
    if near_planes is None:
        near_planes = torch.zeros(n_rays, device=rays_o.device)
    if far_planes is None:
        far_planes = torch.full((n_rays,), float('inf'), device=rays_o.device)
        
    if t_sorted is None or t_indices is None or hits is None:
        t_mins, t_maxs, hits = ray_aabb_intersect(rays_o, rays_d, aabbs)
        t_vals = torch.cat([t_mins, t_maxs], dim=1)
        t_idx = torch.cat([torch.arange(n_grids, device=rays_o.device).unsqueeze(0).expand(n_rays, -1),
                           torch.arange(n_grids, device=rays_o.device).unsqueeze(0).expand(n_rays, -1)], dim=1)
        t_sorted, sorted_indices = torch.sort(t_vals, dim=1)
        t_indices = torch.gather(t_idx, 1, sorted_indices)
        
    intervals = []
    samples = []
    terminated_t = torch.full((n_rays,), float('inf'), device=rays_o.device)
    
    for tid in range(n_rays):
        if not rays_mask[tid]:
            continue
            
        near_plane = near_planes[tid]
        far_plane = far_planes[tid]
        base_t_sorted = tid * n_grids * 2
        
        t_last = 0.0
        continuous = True
        steps_count = 0
        ray_intervals = []
        ray_samples = []
        
        for i in range(base_t_sorted, base_t_sorted + n_grids * 2 - 1, 2):
            this_tmin = max(t_sorted[tid, i], near_plane)
            this_tmax = min(t_sorted[tid, i + 1], far_plane)
            
            if this_tmin >= this_tmax:
                continue
                
            grid_id = t_indices[tid, i]
            aabb = aabbs[grid_id]
            resolution = binaries.shape[1:]
            
            if not continuous:
                if step_size <= 0.0:
                    t_last = this_tmin
                else:
                    while t_last + _calc_dt(t_last, cone_angle, step_size, 1e10) * 0.5 < this_tmin:
                        t_last += _calc_dt(t_last, cone_angle, step_size, 1e10)
            
            current_index, step, t_delta, tdist, final_index, delta = setup_traversal(
                rays_o[tid], rays_d[tid], this_tmin, this_tmax, eps, aabb, resolution
            )
            
            while tdist < this_tmax and steps_count < (traverse_steps_limit if traverse_steps_limit > 0 else float('inf')):
                voxel = binaries[grid_id][
                    torch.clamp(current_index[0], 0, resolution[0]-1),
                    torch.clamp(current_index[1], 0, resolution[1]-1),
                    torch.clamp(current_index[2], 0, resolution[2]-1)
                ]
                if voxel:
                    sample_t = tdist
                    if compute_intervals:
                        ray_intervals.append((tdist, tdist + step_size))
                    if compute_samples:
                        ray_samples.append(rays_o[tid] + rays_d[tid] * sample_t)
                    steps_count += 1
                    if traverse_steps_limit > 0 and steps_count >= traverse_steps_limit:
                        break
                        
                tdist += _calc_dt(t_last, cone_angle, step_size, 1e10)
                t_last = tdist
                
                t_next = torch.where(t_delta[0] < t_delta[1], t_delta[0], t_delta[1])
                t_next = torch.where(t_next < t_delta[2], t_next, t_delta[2])
                tdist += t_next
                current_index += step * (t_delta == t_next).long()
                continuous = True
                
            if steps_count > 0:
                terminated_t[tid] = tdist
                intervals.append(ray_intervals)
                samples.append(ray_samples)
                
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
*   **Measured Performance:** Used in NeRF acceleration libraries like NerfAcc [S2, unofficial].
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
