# Coarse/Fine Sample Merging

Also called: Coarse and Fine Sample Merging, NeRF.coarseFineMerge, gather-based sample merge, multi-resolution sample interleaving

## Overview
Coarse/Fine Sample Merging combines two distinct sets of ray samples into a single, spatially sorted sequence per ray [S1, unofficial]. It merges coarse and fine depth samples, sorts them, and computes the corresponding 3D points and ray directions for all samples [S2, unofficial]. The method differs from simple concatenation by enforcing a global sort and reconstructing 3D positions and ray directions for the merged set [S2, unofficial].

## How it works
**Inputs:**
1. `x`: Coarse samples tensor of shape $(N_{rays}, N_{coarse}, D_{feat})$ [S1, unofficial].
2. `x_is`: Fine samples tensor of shape $(N_{rays}, N_{fine}, D_{feat})$ [S1, unofficial].
3. `rays`: Ray parameters tensor of shape $(N_{rays}, 6)$, where the first 3 components are the ray origin and the next 3 are the ray direction [S2, unofficial].
4. `gather_idxs`: A 2D tensor of shape $(N_{rays}, N_{total})$ defining the sorted interleaving order of coarse and fine samples [S1, unofficial].
5. `f_inds`: Optional indices for fine samples [S2, unofficial].

**Outputs:**
1. `result_samples`: Merged samples tensor of shape $(N_{rays}, N_{total}, 6)$, containing concatenated 3D points and ray directions [S2, unofficial].
2. `zvals`: Sorted depth values of shape $(N_{rays}, N_{total} - 1)$, excluding the far plane [S2, unofficial].

**Data Structures:**
* **Samples Tensor:** The last dimension holds features. For the final output, this dimension is explicitly 6 (3 for point coordinates, 3 for direction components) [S2, unofficial].
* **Indices:** `gather_idxs` maps each sorted position to its original index in the concatenated coarse/fine tensor [S1, unofficial].

**Steps:**
1. **Null Check:** If the coarse input `x` is `None`, return `None` [S1, unofficial].
2. **Concatenate Depths:** Concatenate fine and coarse depth values ($z$) along the last dimension: $z_{vals} = \text{concat}(f\_zvals, c\_zvals, \text{dim}=-1)$ [S2, unofficial].
3. **Concatenate Features:** Concatenate coarse `x` and fine `x_is` along the sample dimension (dim=1) [S1, unofficial].
4. **Sort Depths:** Sort the concatenated $z_{vals}$ along the last dimension to obtain sorted values and sort indices: $z_{vals}, sort\_inds = \text{sort}(z_{vals}, \text{dim}=-1)$ [S2, unofficial].
5. **Compute Feature Size:** Multiply all dimensions after the sample dimension: $feat\_size = \prod_{i=2}^{\text{ndim}} \text{shape}[i]$ [S1, unofficial].
6. **Index Reconstruction:** If `f_inds` is provided, create coarse indices, concatenate them with `f_inds`, and reorder according to `sort_inds` to produce the final interleaving indices `all_inds` [S2, unofficial].
7. **Reshape Features:** Reshape the concatenated feature tensor to 2D: $(N_{rays} \times N_{total\_samples}, feat\_size)$ [S1, unofficial].
8. **Reorder Elements:** Reorder the elements using `gather_idxs` (or `all_inds`) to interleave coarse and fine samples correctly [S1, unofficial].
9. **Remove Far Plane:** Remove the last $z$-value (representing the far plane) from $z_{vals}$: $z_{vals} = z_{vals}[..., :-1]$ [S2, unofficial].
10. **Compute 3D Points:** Compute the 3D point for each sample using the ray origin, direction, and sorted depth: $pts = rays[..., \text{None}, :3] + rays[..., \text{None}, 3:] \times z_{vals}[..., :, \text{None}]$ [S2, unofficial].
11. **Assemble Output:** Concatenate the computed points `pts` and the ray directions (repeated for each sample) along the last dimension: $result\_samples = \text{concat}(pts, \text{expand}(rays[:, 3:], \text{dim}=-2, \text{count}=sample\_pnum), \text{dim}=-1)$ [S2, unofficial].
12. **Final Reshape:** Reshape `result_samples` back to $(N_{rays}, N_{total\_samples}, *original\_feature\_shape)$ and return [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def coarse_fine_sample_merge(x, x_is, rays, gather_idxs, f_inds=None):
    """
    Merges coarse and fine ray samples into a single sorted set.
    
    Args:
        x: Coarse samples tensor of shape (N_rays, N_coarse, D_feat)
        x_is: Fine samples tensor of shape (N_rays, N_fine, D_feat)
        rays: Ray parameters tensor of shape (N_rays, 6) [origin:3, direction:3]
        gather_idxs: 2D tensor defining the sorted interleaving order
        f_inds: Optional indices for fine samples
        
    Returns:
        result_samples: Tensor of shape (N_rays, N_total, 6)
        zvals: Tensor of shape (N_rays, N_total - 1)
    """
    # 1. Null check
    if x is None:
        return None, None

    # Extract depth values (assumed to be the last channel)
    c_zvals = x[..., -1]
    f_zvals = x_is[..., -1]

    # 2. Concatenate depths
    zvals = torch.cat((f_zvals, c_zvals), dim=-1)

    # 3. Concatenate features
    feats = torch.cat((x, x_is), dim=1)

    # 4. Sort depths
    zvals, sort_inds = torch.sort(zvals, dim=-1)

    # 5. Compute feature size
    feat_size = 1
    for i in range(2, feats.dim()):
        feat_size *= feats.shape[i]

    # 6. Index reconstruction (if f_inds provided)
    N_coarse = x.shape[1]
    N_fine = x_is.shape[1]
    N_total = N_coarse + N_fine
    N_rays = x.shape[0]
    
    if f_inds is not None:
        # Create coarse indices relative to the pre-sort concatenation
        coarse_indices = torch.arange(N_fine, N_fine + N_coarse, device=x.device).unsqueeze(0).expand(N_rays, -1)
        # Concatenate with fine indices and reorder by sort_inds
        all_inds = torch.cat((coarse_indices, f_inds), dim=1)
        batch_idx = torch.arange(N_rays).unsqueeze(1).expand_as(all_inds)
        gather_idxs = all_inds[batch_idx, sort_inds]

    # 7. Reshape features to 2D
    feats_2d = feats.view(N_rays * N_total, feat_size)

    # 8. Reorder using gather_idxs
    batch_idx = torch.arange(N_rays).unsqueeze(1).expand_as(gather_idxs)
    reordered_feats = feats_2d[batch_idx, gather_idxs.flatten()]
    reordered_feats = reordered_feats.view(N_rays, N_total, -1)

    # 9. Remove far plane from zvals
    zvals = zvals[..., :-1]

    # 10. Compute 3D points
    origins = rays[:, None, :3]
    directions = rays[:, None, 3:]
    pts = origins + directions * zvals[..., None]

    # 11. Assemble output
    dirs_expanded = directions.expand(-1, zvals.shape[1], -1)
    result_samples = torch.cat((pts, dirs_expanded), dim=-1)

    # 12. Final reshape (result_samples already matches target shape)
    return result_samples, zvals
```

**Parameters:**
* `N_total_samples`: Total number of samples per ray after merging, calculated as $N_{coarse} + N_{fine}$ [S1, unofficial].
* `gather_idxs`: A 2D tensor of shape $(N_{rays}, N_{total})$ defining the sorted interleaving order [S1, unofficial].

**Edge Cases:**
* If `x` is `None`, the function returns `None` immediately [S1, unofficial].
* Precision issues may arise if depth values are very close; standard sort stability should be considered [G].
* The far plane is explicitly removed from `zvals` [S2, unofficial].

## Operating characteristics
* **Time Complexity:** Dominated by the sorting step, $O(N \log N)$ per ray, where $N = N_{coarse} + N_{fine}$ [S2, unofficial].
* **Memory Complexity:** $O(N)$ per ray for storing concatenated and sorted tensors [S1, S2, unofficial].
* **Performance:** Efficient for batched ray processing on GPUs due to vectorized tensor operations [S1, S2, unofficial].
* **Strengths:** Ensures monotonic depth ordering and integrates heterogeneous sampling strategies [S1, S2, unofficial].
* **Limitations:** Requires careful index management to map features back to sorted positions [S1, unofficial].

## Background
Coarse/Fine Sample Merging is a technique used in Neural Radiance Fields (NeRF) and related volume rendering methods to combine proposal samples with refinement samples [S1, S2, unofficial].

## Sources
[S1] LemonATsu/A-NeRF, https://github.com/LemonATsu/A-NeRF, fetched 2026-11-03 (unofficial)
[S2] Enigmatisms/NeRF, https://github.com/Enigmatisms/NeRF, fetched 2026-11-05 (unofficial)
