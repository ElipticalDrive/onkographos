# Voxel Prior Loss
## Overview
Voxel Prior Loss is a regularization term for 3D Gaussian Splatting that aligns learned Gaussian primitives with a precomputed voxel occupancy grid [S1, unofficial]. It enforces empty voxel suppression and occupied voxel geometric fitting [S1, unofficial]. It differs from sibling methods like [Occupancy Grid Update with EMA](4650-occupancy-grid-update-with-ema.md) by applying a loss to Gaussian attributes rather than updating the grid structure [S1, unofficial].
## How it works
**Inputs:**
- `gaussians`: Object/dict containing:
  - `position`: Tensor of shape $(N, 3)$, Gaussian centers [S1, unofficial].
  - `opacity`: Tensor of shape $(N,)$, Gaussian opacities [S1, unofficial].
  - `scale`: Tensor of shape $(N, 3)$, Gaussian scales [S1, unofficial].
  - `voxel_indices`: Tensor of shape $(N, 3)$, pre-computed voxel grid indices for each Gaussian [S1, unofficial].
- `flat_voxel_grid`: 1D Tensor of shape $(V)$, occupancy status (1 if occupied, 0 if empty) [S1, unofficial].
- `voxel_centers`: Tensor of shape $(V, 3)$, center coordinates of all voxels [S1, unofficial].
- `grid_size`: Tuple $(D, H, W)$, dimensions of the 3D voxel grid [S1, unofficial].
- `voxel_size`: Scalar, edge length of a voxel [S1, unofficial].
- `penalty_weight`: Float, weight for empty voxel opacity suppression. Default: 1.0 [S1, unofficial].
- `pos_weight`: Float, weight for empty voxel position penalty. Default: 0.2 [S1, unofficial].
- `scale_weight`: Float, weight for occupied voxel scale constraint. Default: 0.3 [S1, unofficial].
- `encourage_weight`: Float, weight for occupied voxel opacity encouragement. Default: 0.5 [S1, unofficial].

**Outputs:**
- `total_loss`: Scalar, the computed regularization loss [S1, unofficial].

**Steps:**
1. **Map Gaussians to Voxels:** Convert 3D Gaussian voxel indices to linear indices in the flattened voxel grid [S1, unofficial].
   $$flat\_indices = indices[:,0] \times (grid\_size[1] \times grid\_size[2]) + indices[:,1] \times grid\_size[2] + indices[:,2]$$
2. **Retrieve Voxel Properties:** Get occupancy status `is_occupied = flat_voxel_grid[flat_indices]` and voxel centers `voxel_center = voxel_centers.view(-1, 3)[flat_indices]` [S1, unofficial].
3. **Extract Gaussian Attributes:** Retrieve `opacity` $(N,)$, `position` $(N, 3)$, and `scale` $(N, 3)$ from the gaussians object [S1, unofficial].
4. **Compute Empty Voxel Opacity Penalty:** Identify empty voxels via `empty_mask = ~is_occupied` and calculate `penalty_opacity = penalty_weight * sum(opacity[empty_mask])` [S1, unofficial].
5. **Compute Empty Voxel Position Penalty:** Calculate exponential distance penalty for empty Gaussians using their position norm: `penalty_position = pos_weight * sum(exp(-5 * norm(position[empty_mask], dim=1)))` [S1, unofficial].
6. **Compute Occupied Voxel Scale Loss:** Identify occupied voxels via `occupied_mask = is_occupied`, clamp the difference between Gaussian scale and voxel size to be non-negative, and sum: `scale_loss = scale_weight * sum(clamp(scale[occupied_mask] - voxel_size, min=0))` [S1, unofficial]. The operation uses standard broadcasting where `voxel_size` is a scalar and `scale` is $(N, 3)$ [S1, unofficial].
7. **Compute Occupied Voxel Opacity Encouragement:** Calculate loss for Gaussians in occupied voxels having opacity $< 0.1$ using ReLU: `opacity_loss = encourage_weight * sum(relu(0.1 - opacity[occupied_mask]))` [S1, unofficial].
8. **Normalize Total Loss:** Divide the sum of all components by the number of Gaussians plus a small epsilon: `total_loss = (penalty_opacity + penalty_position + scale_loss + opacity_loss) / (opacity.shape[0] + eps)` [S1, unofficial].

**Formulas:**
- Linear index calculation: $flat\_indices = indices[:,0] \times (grid\_size[1] \times grid\_size[2]) + indices[:,1] \times grid\_size[2] + indices[:,2]$ [S1, unofficial].
- Empty voxel position penalty: $penalty\_position = pos\_weight \times \sum \exp(-5 \times \|position[empty\_mask]\|)$ [S1, unofficial].
- Occupied voxel scale loss: $scale\_loss = scale\_weight \times \sum \max(0, scale[occupied\_mask] - voxel\_size)$ [S1, unofficial].
- Occupied voxel opacity encouragement: $opacity\_loss = encourage\_weight \times \sum \max(0, 0.1 - opacity[occupied\_mask])$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_voxel_prior_loss(gaussians, flat_voxel_grid, voxel_centers, grid_size, voxel_size,
                             penalty_weight=1.0, pos_weight=0.2, scale_weight=0.3, encourage_weight=0.5):
    """
    gaussians: dict with 'position' (N,3), 'opacity' (N,), 'scale' (N,3), 'voxel_indices' (N,3)
    flat_voxel_grid: (V,) tensor, 1 if occupied, 0 if empty
    voxel_centers: (V, 3) tensor
    grid_size: tuple (D, H, W)
    voxel_size: scalar float
    """
    indices = gaussians['voxel_indices']
    h, w = grid_size[1], grid_size[2]
    flat_indices = indices[:, 0] * (h * w) + indices[:, 1] * w + indices[:, 2]

    is_occupied = flat_voxel_grid[flat_indices]
    voxel_center = voxel_centers.view(-1, 3)[flat_indices]

    opacity = gaussians['opacity']
    position = gaussians['position']
    scale = gaussians['scale']

    empty_mask = ~is_occupied.bool()
    penalty_opacity = penalty_weight * opacity[empty_mask].sum()

    dist_empty = torch.norm(position[empty_mask], dim=1)
    penalty_position = pos_weight * torch.exp(-5.0 * dist_empty).sum()

    occupied_mask = is_occupied.bool()
    scale_diff = torch.clamp(scale[occupied_mask] - voxel_size, min=0.0)
    scale_loss = scale_weight * scale_diff.sum()

    opacity_loss = encourage_weight * torch.relu(0.1 - opacity[occupied_mask]).sum()

    eps = 1e-8
    total_loss = (penalty_opacity + penalty_position + scale_loss + opacity_loss) / (opacity.shape[0] + eps)
    return total_loss
```
## Subtopics

### Voxel-Based Planar Distance Loss
Regularizes visible 3D Gaussians by computing their perpendicular distance to voxel plane boundaries, weighted by voxel complexity [S1, unofficial]. It filters visible Gaussians using a visibility filter, maps Gaussian positions to voxel grid coordinates via floor division by 2.0, and computes the distance to the voxel plane defined by normal $\mathbf{n}_v$ and offset $d_v$ [S1, unofficial]. The loss is averaged over all voxels [S1, unofficial]. Formula: $L_{voxel} = \frac{1}{V} \sum_{v \in V} \frac{1}{M_v} \sum_{i=1}^{M_v} c_{v, i} \cdot \min_{j} \frac{|\mathbf{p}_i \cdot \mathbf{n}_v + d_v|}{\|\mathbf{n}_v\|}$ [S1, unofficial]. It uses a `VOXEL_LOC` function to map voxel grid keys to spatial position identifiers [S1, unofficial].

### Occupied Voxel Guidance
Converts LiDAR occupancy into a termination target for camera rays intersecting occupied voxels, suppressing floaters in front of the LiDAR-observed surface [S2, unofficial]. It encourages ray termination in the first occupied voxel $\mathbf{v}_r^*$ along the ray [S2, unofficial]. Formula: $\mathcal{L}_{\text{occ}} = -\frac{1}{|\mathcal{R}_{\text{occ}}|} \sum_{r \in \mathcal{R}_{\text{occ}}} \log \left( \sum_{i \in \mathbf{v}_r^*} w_i + \epsilon \right)$ [S2, unofficial]. Pitfall: The guidance applies only to occupied voxels that a camera ray actually reaches; if photometric supervision recovers an opaque surface in front, the ray terminates before that voxel and the guidance lapses [S2, unofficial]. It is also applied only in the early stage of training [S2, unofficial]. Selecting only the first occupied voxel focuses guidance on the foreground surface [S2, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Strengths:** Effectively suppresses floaters in empty space and encourages geometric consistency in occupied regions [S1, unofficial].
**Limitations:** Relies on the accuracy of the precomputed occupancy grid [S1, unofficial]. The Occupied Voxel Guidance variant lapses if photometric supervision recovers a foreground surface before the LiDAR-observed voxel [S2, unofficial].
## Background
Voxel Prior Loss originates from efforts to improve the geometric consistency of 3D Gaussian Splatting by incorporating explicit voxel-based constraints [S1, unofficial]. The Occupied Voxel Guidance variant was introduced in the context of LiDAR-Visual mapping (SpaRV) to leverage sparse LiDAR point clouds for guiding camera ray termination [S2, unofficial].
## Sources
[S1] Yang-SyZng/AVM-GS, https://github.com/Yang-SyZng/AVM-GS, fetched 2026-10-27 (unofficial)
[S2] SpaRV: Sparse Radiance Voxels for Scalable Geometrically Consistent LiDAR-Visual Mapping and Rendering, https://doi.org/10.48550/arxiv.2610.25665, fetched 2026-10-26 (unofficial)
