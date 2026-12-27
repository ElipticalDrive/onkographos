# TensorBase Ray Filtering
Also called: Ray Filtering for Training Data Selection
## Overview
TensorBase Ray Filtering is a method for selecting valid training rays by determining whether they intersect with the scene's alpha mask or bounding box [S1, unofficial]. It serves as a pre-processing step in training data selection to ensure that only rays contributing to the visible scene are processed, thereby reducing computational waste during the forward pass of training [S1, unofficial]. It differs from sibling methods like [NeuralPointsRayMarching](6818-neuralpointsraymarching.md) by focusing on binary validity filtering rather than adaptive point sampling for density estimation [G].
## How it works
### Inputs and Outputs
**Inputs:**
- `rays`: A tensor of shape `(N, 6)` containing ray origins `(N, 3)` and directions `(N, 3)` [S1, unofficial].
- `bbox_only`: A boolean flag. If `True`, filtering is based solely on the axis-aligned bounding box (AABB) [S1, unofficial]. If `False`, filtering is based on the alpha mask [S1, unofficial].
- `N_samples`: The number of samples to take along each ray for mask evaluation. Default: 256 [S1, unofficial].
- `chunk`: The batch size for processing rays to manage memory. Default: 51200 [S1, unofficial].
- `aabb`: The axis-aligned bounding box of the scene [S1, unofficial].
- `sample_ray`: A helper function that samples points along a ray [S1, unofficial].
- `alpha_mask_sample_alpha`: A helper function that samples alpha values from the volume mask at given coordinates [S1, unofficial].

**Outputs:**
- `filtered_rays`: The subset of input rays that pass the filtering criteria [S1, unofficial].
- `filtered_rgbs`: The corresponding RGB values for the filtered rays [S1, unofficial].

### Data Structures
- `rays`: Float tensor `(N, 6)` [S1, unofficial].
- `mask_filtered`: A list of boolean tensors, one per chunk, tracking validity [S1, unofficial].
- `all_rgbs`: A tensor of shape `(N, 3)` containing the rendered RGB values for all rays, used for masking output [S1, unofficial].

### Steps
1. Calculate the total number of rays $N$ [S1, unofficial].
2. Split ray indices into chunks of size `chunk` using `torch.split` [S1, unofficial].
3. For each chunk:
    a. Extract ray origins and directions: `rays_o, rays_d = rays_chunk[..., :3], rays_chunk[..., 3:6]` [S1, unofficial].
    b. If `bbox_only` is `True`:
        i. Calculate intersection rates: `rate_a = (aabb[1] - rays_o) / vec` and `rate_b = (aabb[0] - rays_o) / vec`, where `vec` handles zero directions [S1, unofficial].
        ii. Determine $t_{min}$ and $t_{max}$ for each ray as the maximum of the minimums and minimum of the maximums of the rates, respectively [G].
        iii. Create a mask `mask_inbbox` where `t_max > t_min` [S1, unofficial].
    c. If `bbox_only` is `False`:
        i. Sample points: `xyz_sampled, _, _ = sample_ray(rays_o, rays_d, N_samples=N_samples, is_train=False)` [S1, unofficial].
        ii. Sample alpha from mask: `alpha_sampled = alpha_mask_sample_alpha(xyz_sampled)` [S1, unofficial].
        iii. Create a mask `mask_inbbox` where any sample along the ray has `alpha_sampled > 0`. Specifically, `mask_inbbox = (alpha_sampled > 0).any(-1)` [S1, unofficial].
    d. Append `mask_inbbox.cpu()` to `mask_filtered` [S1, unofficial].
4. Concatenate masks: `mask_filtered = torch.cat(mask_filtered).view(all_rgbs.shape[:-1])` [S1, unofficial].
5. Return filtered rays and RGBs: `all_rays[mask_filtered], all_rgbs[mask_filtered]` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def filter_rays(rays, all_rgbs, bbox_only, aabb, sample_ray, alpha_mask_sample_alpha, N_samples=256, chunk=51200):
    N = rays.shape[0]
    mask_filtered = []
    
    # Split indices into chunks
    idx_chunks = torch.split(torch.arange(N), chunk)
    
    for idx_chunk in idx_chunks:
        rays_chunk = rays[idx_chunk]
        rays_o = rays_chunk[..., :3]
        rays_d = rays_chunk[..., 3:6]
        
        # Handle zero directions to avoid division by zero
        eps = 1e-8
        vec = torch.where(torch.abs(rays_d) < eps, torch.ones_like(rays_d) * eps, rays_d)
        
        if bbox_only:
            # Calculate intersection rates with AABB
            rate_a = (aabb[1] - rays_o) / vec
            rate_b = (aabb[0] - rays_o) / vec
            
            # t_min is max of min rates, t_max is min of max rates
            t_min = torch.max(torch.min(rate_a, dim=-1)[0], torch.min(rate_b, dim=-1)[0])
            t_max = torch.min(torch.max(rate_a, dim=-1)[0], torch.max(rate_b, dim=-1)[0])
            
            mask_inbbox = t_max > t_min
        else:
            # Sample points along the ray
            xyz_sampled, _, _ = sample_ray(rays_o, rays_d, N_samples=N_samples, is_train=False)
            
            # Sample alpha from mask
            alpha_sampled = alpha_mask_sample_alpha(xyz_sampled)
            
            # Check if any sample has alpha > 0
            mask_inbbox = (alpha_sampled > 0).any(dim=-1)
            
        mask_filtered.append(mask_inbbox.cpu())
        
    mask_filtered = torch.cat(mask_filtered).view(all_rgbs.shape[:-1])
    
    filtered_rays = rays[mask_filtered]
    filtered_rgbs = all_rgbs[mask_filtered]
    
    return filtered_rays, filtered_rgbs
```

### Parameters
- `N_samples`: Number of samples per ray for mask evaluation. Default: 256 [S1, unofficial].
- `chunk`: Batch size for processing. Default: 51200 [S1, unofficial].

### Edge Cases and Pitfalls
- **Zero Direction:** Rays with zero direction components must be handled to prevent division by zero in bounding box intersection tests [G].
- **Precision:** Floating-point comparisons for `t_max > t_min` may require epsilon tolerance in degenerate cases [G].
- **Memory:** Chunking is used to process rays in batches to avoid out-of-memory errors [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Efficiently discards rays that do not intersect the scene, reducing the load on subsequent rendering steps [G].
- **Limitations:** Requires access to the alpha mask or bounding box [G].
- **When to Use:** During training data preparation to filter out invalid rays [S1, unofficial].
- **When Not to Use:** When precise visibility is required and the alpha mask is not available or too expensive to query [G].

## Background
TensorBase Ray Filtering is part of the TensoIR framework, which focuses on efficient neural rendering and relighting [S1, unofficial]. It was introduced to optimize the training process by ensuring that only relevant rays are processed, thereby improving training efficiency [S1, unofficial].

## Sources
[S1] Haian-Jin/TensoIR, https://github.com/Haian-Jin/TensoIR, fetched 2026-12-26 (unofficial)
