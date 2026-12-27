# Mask Cache Lookup with Ray Bounding Box Check

Also called: DVGO Hit Coarse Geometry, DVGO Hit Coarse Geometry Check

## Overview
This method checks whether rays intersect with the currently solved coarse geometry mask by combining ray sampling with a 3D boolean grid lookup [S1, unofficial]. It identifies valid sampling points before subsequent volume rendering computations [S1, unofficial].

## How it works
**Inputs:**
- `rays_o`, `rays_d`: Ray origins and directions, reshaped to `[-1, 3]` [S1, unofficial].
- `xyz_min`, `xyz_max`: Bounding box corners [S1, unofficial].
- `near`, `far`: Clipping distances [S1, unofficial].
- `stepsize`, `voxel_size`: Sampling parameters [S1, unofficial].
- `mask_cache`: Occupancy grid lookup function [S1, unofficial].

**Outputs:**
- `hit`: Boolean tensor of length equal to the number of rays, where `True` indicates the ray intersects the coarse geometry mask [S1, unofficial].

**Steps:**
1. Reshape `rays_o` and `rays_d` to `[-1, 3]` and ensure contiguous memory layout [S1, unofficial].
2. Set `far` to $10^9$ to prevent early stopping at the scene bounding box [S1, unofficial].
3. Calculate the effective step distance: $stepdist = stepsize \times voxel\_size$ [S1, unofficial].
4. Sample points along each ray within the bounding box at intervals of $stepdist$, yielding `ray_pts`, `mask_outbbox`, and `ray_id` [S1, unofficial]. (Standard ray-box intersection and sampling logic is implemented in the pseudocode) [G].
5. Compute the inside-box mask: $mask\_inbbox = \neg mask\_outbbox$ [S1, unofficial].
6. Initialize a boolean `hit` tensor of zeros with length equal to the number of rays [S1, unofficial].
7. Query `mask_cache` at `ray_pts` filtered by `mask_inbbox` to obtain occupancy flags [S1, unofficial].
8. Mark rays as hit if any sampled point on the ray is inside the bounding box and occupied: `hit[ray_id[mask_inbbox & occupied]] = 1` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def hit_coarse_geo(rays_o, rays_d, xyz_min, xyz_max, near, far, stepsize, voxel_size, mask_cache):
    # 1. Reshape to [-1, 3] and ensure contiguous
    rays_o = rays_o.reshape(-1, 3).contiguous()
    rays_d = rays_d.reshape(-1, 3).contiguous()
    
    # 2. Set far distance
    far_val = 1e9
    
    # 3. Calculate step distance
    stepdist = stepsize * voxel_size
    
    # 4. Sample points along rays within bounding box [G]
    inv_d = 1.0 / rays_d
    t1 = (xyz_min - rays_o) * inv_d
    t2 = (xyz_max - rays_o) * inv_d
    tmin = torch.max(torch.min(t1, t2), dim=1).values
    tmax = torch.min(torch.max(t1, t2), dim=1).values
    
    valid_mask = tmax >= near
    t_start = torch.where(valid_mask, torch.max(tmin, torch.tensor(near, device=rays_o.device)), torch.tensor(0.0, device=rays_o.device))
    t_end = torch.where(valid_mask, tmax, torch.tensor(0.0, device=rays_o.device))
    num_samples = torch.ceil((t_end - t_start) / stepdist).long() + 1
    max_samples = num_samples.max().item()
    
    ray_pts = torch.zeros((rays_o.size(0), max_samples, 3), device=rays_o.device)
    mask_outbbox = torch.ones((rays_o.size(0), max_samples), dtype=torch.bool, device=rays_o.device)
    ray_id = torch.zeros((rays_o.size(0), max_samples), dtype=torch.long, device=rays_o.device)
    
    for i in range(rays_o.size(0)):
        if not valid_mask[i]:
            continue
        t = t_start[i]
        idx = 0
        while t <= t_end[i] and idx < max_samples:
            ray_pts[i, idx] = rays_o[i] + rays_d[i] * t
            mask_outbbox[i, idx] = False
            ray_id[i, idx] = i
            t += stepdist
            idx += 1
            
    # 5. Identify points inside bounding box
    mask_inbbox = ~mask_outbbox
    
    # 6. Initialize hit tensor
    hit = torch.zeros(rays_o.size(0), dtype=torch.bool, device=rays_o.device)
    
    # 7 & 8. Query mask cache and mark hits
    pts_in = ray_pts[mask_inbbox]
    ids_in = ray_id[mask_inbbox]
    occupied = mask_cache(pts_in)
    
    hit[ids_in[occupied]] = True
    
    return hit
```

**Edge Cases and Pitfalls:**
- **Precision/Contiguity:** `rays_o` and `rays_d` must be contiguous to avoid CUDA kernel errors [S1, unofficial].
- **Empty Rays:** If no points fall inside the bounding box or no points are occupied, the `hit` tensor remains all zeros [G].
- **Multiple Hits:** If multiple points on a single ray are occupied, the ray is marked as hit once due to tensor indexing semantics [G].

## Operating characteristics
Time and memory complexity, measured performance, scaling, strengths, limitations, and usage conditions are Not given in the sources.

## Background
Documented in the UnboundedNeRFPytorch codebase [S1, unofficial].

## Sources
[S1] sjtuytc/UnboundedNeRFPytorch, https://github.com/sjtuytc/UnboundedNeRFPytorch, fetched 2026-10-26 (unofficial)
