# Dynamic Occupancy Grid Sampling

Also called: occupancy-guided sampling

## Overview
Dynamic Occupancy Grid Sampling is a ray-marching acceleration technique that partitions the 3D scene space into a fixed-resolution grid of occupancy voxels to skip empty space during differentiable volume rendering [S1]. It improves training efficiency by adaptively guiding point sampling along rays, skipping voxels deemed empty based on an Exponential Moving Average (EMA) of density estimates, whereas ordinary sampling processes all points along the ray regardless of occupancy [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A set of camera rays $R \cup \tilde{R}$ passing through texture-rich and textureless areas [S1]; an inducing Signed Distance Function (SDF) $f$ [S1]; a pre-set occupancy threshold $\tau_{Occu}$ [S1]; a decaying factor $\alpha$ [S1].
*   **Output:** A set of sampled points along the rays located only within occupied voxels [S1].

**Data Structures**
*   **GOccu:** A set of occupancy grids with a fixed size of $64^3$ voxels [S1].
*   **Voxel Indexing:** Each voxel is indexed by $g \subset GOccu$ [S1].
*   **Voxel State:** The occupancy state of voxel $g$ is stored as $o_g$, with the EMA version denoted as $o_g^{EMA}$ [S1].

**Parameters**
*   **$\alpha$:** The decaying factor for the EMA update [S1]. Typical value: $0.05$ [S1].
*   **$\tau_{Occu}$:** The pre-set threshold for determining if a voxel is occupied [S1]. If $o_g^{EMA} > \tau_{Occu}$, the voxel is considered occupied [S1]. The exact numerical value is not given in the sources [S1].
*   **Grid Size:** $64^3$ voxels [S1].

**Algorithm Steps**
1.  **Initialization:** Initialize the occupancy grid $GOccu$ with size $64^3$ [S1]. Initialize $o_g^{EMA}$ for all voxels $g$ (typically to $0.0$, exact initialization is not specified) [G].
2.  **Ray Sampling:** During training, randomly sample pixels and define the set of camera rays $R \cup \tilde{R}$ [S1].
3.  **Voxel Iteration:** For each ray, iterate through voxels along the ray path [S1].
4.  **Density Estimation:** Compute the density $\sigma_g$ at voxel $g$ using the inducing SDF function $f$ [S1].
5.  **EMA Update:** Update the occupancy value $o_g^{EMA}$ using the exponential moving average formula:
    $$ o_g^{EMA} \leftarrow \max(\sigma_g, \alpha(\sigma_g - o_g^{EMA}) + o_g^{EMA}) $$
    where $\sigma_g$ is the density at voxel $g$ [S1].
6.  **Occupancy Check:** Compare $o_g^{EMA}$ against $\tau_{Occu}$ [S1].
7.  **Sampling or Skipping:** If $o_g^{EMA} > \tau_{Occu}$, perform point sampling within that voxel [S1]. If $o_g^{EMA} \le \tau_{Occu}$, skip the voxel entirely [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dynamic_occupancy_grid_sampling(rays, sdf_function, alpha=0.05, tau_occu=0.0, grid_size=64, bounds_min=(-1.0, -1.0, -1.0), bounds_max=(1.0, 1.0, 1.0)):
    """
    Performs occupancy-guided sampling along rays using a dynamic occupancy grid.
    Args:
        rays: List of ray objects with .origin and .direction attributes.
        sdf_function: Function f that returns density sigma_g at a 3D point.
        alpha: Decaying factor for EMA (default 0.05) [S1].
        tau_occu: Threshold for occupancy [S1].
        grid_size: Fixed grid dimension (default 64) [S1].
        bounds_min, bounds_max: World-space bounds for coordinate mapping [G].
    Returns:
        List of sampled points for each ray.
    """
    # Initialize occupancy grid with zeros [G]
    occupancy_grid = [[[0.0 for _ in range(grid_size)] for _ in range(grid_size)] for _ in range(grid_size)]

    def world_to_grid_index(point):
        # Map world coordinate to grid index [G]
        idx_x = int((point[0] - bounds_min[0]) / (bounds_max[0] - bounds_min[0]) * (grid_size - 1))
        idx_y = int((point[1] - bounds_min[1]) / (bounds_max[1] - bounds_min[1]) * (grid_size - 1))
        idx_z = int((point[2] - bounds_min[2]) / (bounds_max[2] - bounds_min[2]) * (grid_size - 1))
        idx_x = max(0, min(grid_size - 1, idx_x))
        idx_y = max(0, min(grid_size - 1, idx_y))
        idx_z = max(0, min(grid_size - 1, idx_z))
        return (idx_x, idx_y, idx_z)

    all_samples = []
    for ray in rays:
        ray_samples = []
        t = 0.0
        t_max = 10.0  # Near/far plane bounds not given in sources [G]
        step = 0.01    # Voxel traversal step not given in sources [G]
        while t <= t_max:
            pos = (ray.origin[0] + t * ray.direction[0],
                   ray.origin[1] + t * ray.direction[1],
                   ray.origin[2] + t * ray.direction[2])
            idx = world_to_grid_index(pos)

            # Compute density from SDF [S1]
            sigma_g = sdf_function(pos)

            # Update EMA occupancy [S1]
            old_ema = occupancy_grid[idx[0]][idx[1]][idx[2]]
            new_ema = max(sigma_g, alpha * (sigma_g - old_ema) + old_ema)
            occupancy_grid[idx[0]][idx[1]][idx[2]] = new_ema

            # Check occupancy threshold and sample or skip [S1]
            if new_ema > tau_occu:
                # Perform point sampling within that voxel [S1]
                ray_samples.append(pos)
            # Else: skip the voxel entirely [S1]
            t += step
        all_samples.append(ray_samples)
    return all_samples
```

**Edge Cases and Pitfalls**
*   **Initialization:** The exact initialization value for $o_g^{EMA}$ is not specified in the sources [G].
*   **Threshold Selection:** The exact numerical value for $\tau_{Occu}$ is not given in the sources [S1].
*   **Sampling Strategy:** The exact method for point sampling within an occupied voxel is not specified [G].
*   **Traversal Bounds:** The near/far plane distances and voxel step size for ray traversal are not given in the sources [G].

## Operating characteristics
*   **Time Complexity:** Significantly reduces training time by skipping empty space [S1]. HelixSurf with dynamic occupancy grids takes 33.2 minutes total, compared to 393.4 minutes without the sampling strategy, representing an approximate 10x speedup [S1].
*   **Memory Complexity:** Requires storage for a fixed $64^3$ occupancy grid [S1].
*   **Strengths:** Provides substantial speedup in training by adaptively guiding point sampling along rays [S1].
*   **Limitations:** Uses a fixed grid resolution of $64^3$ [S1]. Requires careful tuning of $\tau_{Occu}$ [S1].
*   **When to Use:** When training differentiable volume rendering methods and empty space constitutes a significant portion of the scene [S1].

## Background
Dynamic Occupancy Grid Sampling was proposed in the HelixSurf paper [S1] to improve the efficiency of neural implicit surface learning from Multi-View Stereo (MVS) predictions [S1]. It builds on the idea of using occupancy grids to skip empty space, a common technique in volume rendering, but adapts it dynamically using EMA during training [S1]. The method is part of a pipeline that includes regularized MVS and textureless area handling [S1].

## Sources
[S1] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
