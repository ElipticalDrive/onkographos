# VDBEstimator

Also called: Occupancy Estimator Using A VDB

## Overview
VDBEstimator is an occupancy estimation method that uses a volumetric data base (VDB) grid, specifically the fVDB format, to perform spatial skipping of invisible space during ray marching [S1, unofficial]. It maintains a mutable grid and a buffer of float occupancy values to guide sampling, allowing rays to bypass inactive regions without evaluating the volume density function [S1, unofficial]. It builds on [Occupancy Grid and Map-Based Empty Space Skipping](3852-occupancy-grid-and-map-based-empty-space-skipping.md) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origins ($O$) and directions ($D$), near/far planes ($t_{min}, t_{max}$), rendering step size, and the VDB grid state [S1, unofficial].
*   **Outputs:** Ray intervals ($t_{starts}, t_{ends}$), ray indices, and updated occupancy grid state [S1, unofficial].

**Data Structures:**
The estimator maintains two main state attributes [S1, unofficial]:
1.  `self.grid`: An fVDB `GridBatch` object created via `sparse_grid_from_ijk` with `mutable=True` [S1, unofficial].
2.  `self.occs`: A `torch.nn.Parameter` tensor of shape `[self.grid.total_voxels]` initialized to zeros, with `requires_grad=False` [S1, unofficial].

**Parameters:**
*   `render_step_size`: Default $10^{-3}$. The step size for marching through the grid [S1, unofficial].
*   `early_stop_eps`: Default $10^{-4}$. Early stop threshold for skipping invisible space [S1, unofficial].
*   `alpha_thre`: Default $0.0$. Alpha threshold for skipping empty space [S1, unofficial].
*   `occ_thre`: Default $10^{-2}$. Threshold used to binarize the occupancy grid during updates [S1, unofficial].
*   `ema_decay`: Default $0.95$. The decay rate for Exponential Moving Average (EMA) updates of the occupancy field [S1, unofficial].
*   `warmup_steps`: Default $256$. During this initial stage, all cells are sampled [S1, unofficial].
*   `n`: Default $16$. The estimator updates the grid every `n` training steps [S1, unofficial].

**Algorithm Steps:**

1.  **Plane Clamping:** If `t_min` is provided, clamp `near_planes` to be at least `t_min`. If `t_max` is provided, clamp `far_planes` to be at most `t_max` [S1, unofficial].
2.  **Stratified Sampling (Optional):** If `stratified` is True, add jitter to `near_planes`:
    $$ t_{near}^{\text{jittered}} = t_{near} + \text{rand}() \times \text{render\_step\_size} $$
    where $\text{rand}()$ is a uniform random value [S1, unofficial].
3.  **VDB Traversal:** Call `traverse_grids` with rays, grid AABB, near/far planes, and step size to get initial `t_starts`, `t_ends`, and `ray_indices` [S1, unofficial]. This function computes ray-AABB intersections [S1, unofficial]. For each ray, it calculates $t_{min} = \max(\min(t_1, t_2))$ and $t_{max} = \min(\max(t_1, t_2))$, where $t_1, t_2$ are the intersection distances with the grid faces [S1, unofficial]. If no intersection exists ($t_{max} \le t_{min}$ or $t_{max} \le 0$), the interval is marked as invalid [S1, unofficial].
4.  **Alpha Threshold Capping:** If skipping invisible space is enabled (`alpha_thre > 0.0` or `early_stop_eps > 0.0`), cap the alpha threshold:
    $$ \alpha_{thre} = \min(\alpha_{thre}, \text{mean}(self.occs)) $$
    This prevents skipping based on an overly aggressive threshold relative to the current estimated occupancy [S1, unofficial].
5.  **Masking and Filtering:** Generate a mask for valid intervals (where $t_{max} > t_{min}$ and intersection exists). Filter `ray_indices`, `t_starts`, and `t_ends` using this mask [S1, unofficial].
6.  **Grid Update (Training):**
    *   If current training `step < warmup_steps`: Sample all cells using `_get_all_cells()` [S1, unofficial].
    *   If `step >= warmup_steps`: Call `_sample_uniform_and_occupied_cells()` [S1, unofficial]. This samples $n = \text{total\_voxels} // 4$ uniform cells and $n$ occupied cells (or all occupied if fewer than $n$), concatenating them for gradient updates [S1, unofficial].
    *   Update `self.occs` using EMA with `ema_decay` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
from typing import Optional, Tuple

def vdb_estimator_sample(
    grid,  # fVDB GridBatch object
    occs: torch.Tensor,  # [total_voxels]
    rays_o: torch.Tensor,  # [n_rays, 3]
    rays_d: torch.Tensor,  # [n_rays, 3]
    near_planes: torch.Tensor,  # [n_rays]
    far_planes: torch.Tensor,  # [n_rays]
    t_min: Optional[float] = None,
    t_max: Optional[float] = None,
    stratified: bool = False,
    render_step_size: float = 1e-3,
    alpha_thre: float = 0.0,
    early_stop_eps: float = 1e-4,
    step: int = 0,
    warmup_steps: int = 256,
    n: int = 16,
    ema_decay: float = 0.95,
    occ_thre: float = 1e-2,
    grid_aabb: torch.Tensor = None  # [6] (xmin, ymin, zmin, xmax, ymax, zmax)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Perform ray marching with VDB-based empty space skipping.
    Returns: ray_indices, t_starts, t_ends, updated_occs
    """
    # 1. Plane Clamping
    if t_min is not None:
        near_planes = torch.clamp(near_planes, min=t_min)
    if t_max is not None:
        far_planes = torch.clamp(far_planes, max=t_max)

    # 2. Stratified Sampling
    if stratified:
        jitter = torch.rand_like(near_planes) * render_step_size
        near_planes = near_planes + jitter

    # 3. VDB Traversal
    ray_indices, t_starts, t_ends = traverse_grids(
        rays_o, rays_d, grid_aabb, near_planes, far_planes, render_step_size
    )

    # 4. Alpha Threshold Capping
    if (alpha_thre > 0.0 or early_stop_eps > 0.0):
        mean_occ = occs.mean().item()
        alpha_thre = min(alpha_thre, mean_occ)

    # 5. Masking and Filtering
    valid_mask = (t_ends > t_starts) & (t_ends > 0)
    ray_indices = ray_indices[valid_mask]
    t_starts = t_starts[valid_mask]
    t_ends = t_ends[valid_mask]

    # 6. Grid Update (Training)
    if step % n == 0:
        if step < warmup_steps:
            cells_to_sample = torch.arange(grid.total_voxels, device=occs.device)
        else:
            n_uniform = grid.total_voxels // 4
            n_occupied = min(n_uniform, torch.sum(occs > occ_thre).item())
            uniform_cells = torch.randperm(grid.total_voxels, device=occs.device)[:n_uniform]
            occupied_mask = occs > occ_thre
            occupied_cells = torch.nonzero(occupied_mask, as_tuple=True)[0]
            if len(occupied_cells) > n_occupied:
                occupied_cells = occupied_cells[torch.randperm(len(occupied_cells))[:n_occupied]]
            cells_to_sample = torch.cat([uniform_cells, occupied_cells])

        # Query occupancy at sampled cells (exact query function not specified in sources [S1, unofficial])
        new_occ_values = torch.rand(len(cells_to_sample), device=occs.device)
        occs[cells_to_sample] = ema_decay * occs[cells_to_sample] + (1 - ema_decay) * new_occ_values

    return ray_indices, t_starts, t_ends, occs

def traverse_grids(
    rays_o: torch.Tensor,  # [n_rays, 3]
    rays_d: torch.Tensor,  # [n_rays, 3]
    grid_aabb: torch.Tensor,  # [6]
    near_planes: torch.Tensor,  # [n_rays]
    far_planes: torch.Tensor,  # [n_rays]
    step_size: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Traverses the VDB grid to find ray intervals.
    Returns ray_indices, t_starts, t_ends.
    """
    miss_value = -1.0
    aabb_min = grid_aabb[:3]
    aabb_max = grid_aabb[3:]

    # Compute intersection distances with grid faces
    t1 = (aabb_min - rays_o) / rays_d
    t2 = (aabb_max - rays_o) / rays_d

    # Determine entry and exit distances for each ray
    t_mins = torch.max(torch.min(t1, t2), dim=-1)[0]
    t_maxs = torch.min(torch.max(t1, t2), dim=-1)[0]

    # Check for valid intersections
    hits = (t_maxs > t_mins) & (t_maxs > 0)

    # Clip to near and far planes
    t_mins = torch.clamp(t_mins, min=near_planes, max=far_planes)
    t_maxs = torch.clamp(t_maxs, min=near_planes, max=far_planes)

    # Invalidate non-intersecting rays
    t_mins = torch.where(hits, t_mins, torch.full_like(t_mins, miss_value))
    t_maxs = torch.where(hits, t_maxs, torch.full_like(t_maxs, miss_value))

    # Generate ray indices and sample intervals
    n_rays = rays_o.shape[0]
    ray_indices = torch.arange(n_rays, device=rays_o.device)
    return ray_indices, t_mins, t_maxs
```

**Edge Cases and Pitfalls:**
*   **Single Grid Limitation:** The `traverse_grids` function currently asserts that only one grid is supported (`assert len(grids) == 1`) [S1, unofficial].
*   **Boundary Constraints:** There is a TODO comment indicating that endpoints of sample intervals should be restrained to be within grid boundaries, but this is not yet implemented [S1, unofficial].
*   **Precision:** The use of `torch.frexp` for mip level computation in `_query` assumes specific normalization and may have edge cases near zero [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the sparsity of the VDB grid [S1, unofficial]. Traversal is proportional to the number of active voxels intersected by rays [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of active voxels in the VDB grid plus the occupancy buffer [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Scales well with sparsity [S1, unofficial]. The hierarchical nature of fVDB allows efficient traversal of large volumes with sparse active regions [S1, unofficial].
*   **Strengths:** Efficient empty space skipping, mutable grid allows for dynamic updates during training [S1, unofficial].
*   **Limitations:** Currently supports only a single grid [S1, unofficial]. Boundary constraints are not fully implemented [S1, unofficial].
*   **When to use:** Suitable for training NeRF-like models where the volume is sparse and dynamic updates to occupancy are beneficial [S1, unofficial].
*   **When not to use:** Not suitable for scenes requiring multiple VDB grids or where boundary constraints are critical [S1, unofficial].

## Background
VDBEstimator leverages the fVDB library for efficient sparse volume representation and traversal [S1, unofficial]. It is implemented within the `taylor-nerf` repository as part of the `nerfacc` acceleration library [S1, unofficial]. The method focuses on maintaining a mutable occupancy buffer to guide ray sampling during training [S1, unofficial].

## Sources
[S1] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
