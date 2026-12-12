# Occupancy Grid Sampling

Also called: Grid-based Neural Radiance Field rendering, INGP-NeRF Volume Rendering, Occupancy-based Ray Sampling, Sphere Sampling, VolumetricSampler

## Overview
Occupancy Grid Sampling is a strategy for selecting sample points along rays in neural volume rendering by utilizing an occupancy grid to skip empty space [S1][S2, unofficial][S3, unofficial]. Unlike uniform sampling, it dynamically identifies non-empty voxels to reduce computational load, a technique pioneered in Instant-NGP and adapted in various NeRF implementations [S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origins, directions, and times (optional); an `OccupancyGrid` data structure; a density function `sigma_fn` (optional); rendering parameters (`render_step_size`, `near_plane`, `far_plane`, `alpha_thre`, `cone_angle`) [S2, unofficial].
*   **Outputs:** A set of `RaySamples` containing origins, directions, start/end distances (`starts`, `ends`), and associated pixel indices [S2, unofficial].

**Data Structures:**
*   **OccupancyGrid:** A multiscale grid structure where space is divided into cells. Feature vectors are assigned to voxel corners and stored in a hash table. Each cell is dynamically labeled as "nonempty" during training [S3, unofficial].
*   **RaySamples:** A container holding `origins`, `dirs`, `starts`, `ends`, `ray_indices`, and optional `times` [S2, unofficial].

**Parameters:**
*   `sphere_radius` ($r$): Defines the bounding sphere for the scene. Default: 1.5 for nerf-synthetic datasets [S1].
*   `occupancy_threshold`: Threshold for determining if a cell is occupied. Default: 0.005 [S1].
*   `render_step_size`: Minimum step size for rendering [S2, unofficial].
*   `near_plane`: Near plane for raymarching. Default: 0.0 [S2, unofficial].
*   `far_plane`: Far plane for raymarching. Default: 1e10 if None [S2, unofficial].
*   `alpha_thre`: Opacity threshold for skipping samples. Default: 0.01 [S2, unofficial].
*   `cone_angle`: Cone angle for adaptive raymarching. Set to 0 for uniform marching. Default: 0.0 [S2, unofficial].
*   `stratified`: Boolean indicating if stratified sampling is used (typically `self.training`) [S2, unofficial].

**Algorithm Steps:**
1.  **Initialize Ray Parameters:** Extract ray origins, directions, and times from the `ray_bundle` [S2, unofficial]. Set `t_min` and `t_max` from `ray_bundle.nears` and `ray_bundle.fars` if available; otherwise, set to `None` [S2, unofficial]. Set `far_plane` to 1e10 if it is `None` [S2, unofficial].
2.  **Query Occupancy Grid:** Call `occupancy_grid.sampling` with the rays, `t_min`, `t_max`, `sigma_fn`, `render_step_size`, `near_plane`, `far_plane`, `stratified`, `cone_angle`, and `alpha_thre` [S2, unofficial]. This function queries the occupancy grid to identify non-empty cells and generates sample points only within those regions [S3, unofficial]. Points outside the bounding sphere of radius $r$ are treated as having zero density [S1].
3.  **Handle Empty Rays:** If the number of generated samples is zero (`num_samples == 0`), create a single fake sample to maintain tensor shapes: `ray_indices = torch.zeros(1)`, `starts = torch.ones(1)`, `ends = torch.ones(1)` [S2, unofficial].
4.  **Gather Ray Data:** Use `ray_indices` to gather the corresponding origins, directions, and camera indices from the input ray bundle [S2, unofficial].
5.  **Construct RaySamples:** Create `RaySamples` objects using the gathered origins, directions, `starts`, `ends`, and `pixel_area` [S2, unofficial].
6.  **Assign Times:** If `ray_bundle.times` is not `None`, assign these times to the `ray_samples` [S2, unofficial].

**Formulas:**
The opacity $\alpha_i$ for a sample $i$ is calculated as [S3, unofficial]:
$$ \alpha_i = 1 - \exp(-\sigma_i \delta_i) $$
where $\sigma_i$ is the predicted density and $\delta_i = t_{i+1} - t_i$ is the distance between adjacent sampled points [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

class RaySamples:
    def __init__(self, origins, directions, starts, ends, ray_indices, pixel_area=None, times=None):
        self.origins = origins
        self.directions = directions
        self.starts = starts
        self.ends = ends
        self.ray_indices = ray_indices
        self.pixel_area = pixel_area
        self.times = times

def occupancy_grid_sampling(ray_bundle, occupancy_grid, sigma_fn, render_step_size, 
                            near_plane=0.0, far_plane=None, alpha_thre=0.01, 
                            cone_angle=0.0, training=True):
    if far_plane is None:
        far_plane = 1e10

    origins = ray_bundle.origins
    dirs = ray_bundle.directions
    times = ray_bundle.times if hasattr(ray_bundle, 'times') else None
    nears = ray_bundle.nears if hasattr(ray_bundle, 'nears') else None
    fars = ray_bundle.fars if hasattr(ray_bundle, 'fars') else None

    t_min = nears if nears is not None else None
    t_max = fars if fars is not None else None

    ray_indices, starts, ends = occupancy_grid.sampling(
        rays=(origins, dirs),
        t_min=t_min,
        t_max=t_max,
        sigma_fn=sigma_fn,
        render_step_size=render_step_size,
        near_plane=near_plane,
        far_plane=far_plane,
        stratified=training,
        cone_angle=cone_angle,
        alpha_thre=alpha_thre
    )

    if len(ray_indices) == 0:
        ray_indices = torch.zeros(1, dtype=torch.long)
        starts = torch.ones(1)
        ends = torch.ones(1)

    gathered_origins = origins[ray_indices]
    gathered_dirs = dirs[ray_indices]
    gathered_camera_indices = ray_bundle.camera_indices[ray_indices] if hasattr(ray_bundle, 'camera_indices') else None

    ray_samples = RaySamples(
        origins=gathered_origins,
        directions=gathered_dirs,
        starts=starts,
        ends=ends,
        ray_indices=ray_indices,
        pixel_area=ray_bundle.pixel_area if hasattr(ray_bundle, 'pixel_area') else None
    )

    if times is not None:
        ray_samples.times = times[ray_indices]

    return ray_samples
```

## Subtopics

### Instructive Sampling
A sampling strategy that reduces the number of sample points during rendering by modeling occupancy information explicitly [S4]. It achieves a rendering speed that is 10 times faster than NGP by saving time on MLP inference [S4].

## Operating characteristics
Not given in the sources.

## Background
Occupancy Grid Sampling was inspired by Instant-NGP, which introduced the use of multiscale occupancy grids to expedite the sampling process in Neural Radiance Fields [S2, unofficial][S3, unofficial]. The technique involves dividing space into grids of different resolutions, assigning feature vectors to voxel corners, and storing them in a hash table [S3, unofficial]. During sampling, only non-empty grid cells are queried, markedly enhancing efficiency [S3, unofficial]. This approach has been adopted in various frameworks, including NerfAcc and Rip-NeRF, to accelerate neural volume rendering [S1][S2, unofficial].

## Sources
[S1] Rip-NeRF: Anti-aliasing Radiance Fields with Ripmap-Encoded Platonic Solids, https://arxiv.org/abs/2405.02386v1, fetched 2026-10-26
[S2] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S3] Adaptive Time-step Training for Enhancing Spike-Based Neural Radiance Fields, https://arxiv.org/abs/2507.23033v2, fetched 2026-10-27 (unofficial)
[S4] Lightning NeRF: Efficient Hybrid Scene Representation for Autonomous Driving, https://doi.org/10.1109/icra57147.2024.10611130, fetched 2026-10-27
