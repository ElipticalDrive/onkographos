# Recursive Ray Marching with Early Stopping

Also called: Dynamic Synchronized Inference

## Overview
Recursive Ray Marching with Early Stopping is a parallelization technique for differentiable sphere tracing that maintains a dynamic mask of unfinished rays to prevent wasted computation on rays that have already converged or exited the scene [S1][S2, unofficial]. It differs from its siblings, such as [Beam Optimization](932-beam-optimization.md) which prunes low-probability paths, and [Performance Optimizations for SDF Ray Marching](1629-performance-optimizations-for-sdf-ray-marching.md) which may use static acceleration structures, by explicitly managing the active set of rays at every iteration to handle heterogeneous convergence rates across the image plane [G].

## How it works
**Inputs:**
- Camera rays: origin $\mathbf{o}_i$ and direction $\mathbf{d}_i$ for each pixel $i \in [0, H \times W - 1]$ [S1].
- SDF function $f(\mathbf{p})$: returns signed distance value for a query point [S1].

**Outputs:**
- Rendered depth, normal, or silhouette for each pixel [S1].

**Data Structures:**
- `marching_zdepth`: Array of size $N$, storing accumulated distance along each ray, updated only for active rays [S2, unofficial].
- `unfinished_mask`: Boolean array of size $N$, initially `True` for all rays within the valid viewing frustum or unit sphere bounds [S2, unofficial].
- `ray_positions`: Array of size $N \times 3$, storing current 3D position of each ray [S1].
- `query_history`: List of arrays storing query positions for backpropagation [S1].

**Numbered Steps:**
1. **Initialization:** Set `marching_zdepth` to zeros [S2, unofficial]. Set `ray_positions` to ray origins $\mathbf{o}_i$ [S1]. Set `unfinished_mask` to `True` for all rays within the valid viewing frustum or unit sphere bounds [S2, unofficial].
2. **Iteration Loop:** For step $k$ from 1 to `max_steps`:
   a. **Select Active Rays:** Identify indices where `unfinished_mask` is `True` [S2, unofficial]. Concatenate these rays into a single batch tensor [S1].
   b. **Query SDF:** Evaluate $d_j = f(\mathbf{p}_j)$ for each active ray $j$ in the batch [S1][S2, unofficial].
   c. **Update Positions:** Compute step size using the SDF value and a multiplier [S2, unofficial]. Update position and accumulated depth [S2, unofficial].
   d. **Check Convergence:** If the ray meets convergence criteria, set its mask entry to `False` [S1].
   e. **Gradient Handling:** Save query locations globally [S1]. Perform minimization of absolute SDF over a detached tensor graph to find the minimum $K$ queries per ray [S1]. Re-evaluate these specific queries with gradients attached [S1].
3. **Final Compositing:** Map results back to original image resolution [S1].

**Formulas:**
- Step size: $\text{step\_size}_j = \max(d_j, \text{min\_step}) \times \alpha$ [S1][S2, unofficial].
- Position update: $\mathbf{p}_j \leftarrow \mathbf{p}_j + \mathbf{d}_j \times \text{step\_size}_j$ [S1][S2, unofficial].
- Depth update: $\text{marching\_zdepth}_j \leftarrow \text{marching\_zdepth}_j + \text{step\_size}_j$ [S2, unofficial].
- Convergence: $|d_j| < \text{threshold}$ or ray exits bounding volume [S1][S2, unofficial].
- Symbols: $d_j$ is signed distance at $\mathbf{p}_j$, $\alpha$ is step multiplier, $\text{min\_step}$ prevents backward movement when inside the object, $\text{threshold}$ is convergence tolerance, $\mathbf{d}_j$ is ray direction, $\mathbf{p}_j$ is current position [S1][S2, unofficial].

**Parameters:**
- `max_steps`: Maximum marching iterations. Default is 100 [S1].
- `alpha` ($\alpha$): Step multiplier scaling the SDF value. Typical range is 1.2–1.8 [S1].
- `threshold`: Convergence stop threshold. Default is $5 \times 10^{-5}$ [S2, unofficial].
- `K`: Number of queries to keep for backpropagation. $K=1$ for depth rendering, $K=3$ for shape completion, $K=1$ for multi-view reconstruction [S1].

**Edge Cases and Pitfalls:**
- **Precision:** When close to the surface, SDF values are small, leading to slow convergence [S1]. The `threshold` must be chosen relative to the rendering resolution and object scale [S1].
- **Thin Structures:** Large `alpha` values can cause rays to overshoot thin surfaces, creating holes [S1]. Empirical values range from 1.2 to 1.8 [S1].
- **Memory:** Storing all query positions for backpropagation is memory-intensive [S1]. The detached tensor minimization trick is essential for high-resolution rendering (e.g., 2048x2048) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def recursive_ray_marching_with_early_stopping(rays, sdf_func, max_steps=100, alpha=1.5, threshold=5e-5, K=1):
    """
    rays: list of (origin, direction) tuples, each 3D vector
    sdf_func: callable returning distance (float)
    """
    N = len(rays)
    positions = [list(ray[0]) for ray in rays]
    directions = [list(ray[1]) for ray in rays]
    z_depth = [0.0] * N
    unfinished_mask = [True] * N
    query_history = []
    min_step = 1e-4  # Guard against backward movement inside object [G]

    for step in range(max_steps):
        active_indices = [i for i in range(N) if unfinished_mask[i]]
        if not active_indices:
            break

        active_positions = [positions[i] for i in active_indices]
        distances = [sdf_func(p) for p in active_positions]

        query_history.append(active_positions)

        for idx, i in enumerate(active_indices):
            d = distances[idx]
            step_size = max(d, min_step) * alpha
            positions[i] = [positions[i][j] + directions[i][j] * step_size for j in range(3)]
            z_depth[i] += step_size

            if abs(d) < threshold:
                unfinished_mask[i] = False

    # Sources do not specify the exact autograd hook implementation for the detached minimization trick [G].
    return z_depth, positions
```

## Subtopics

### [Adaptive Ray Marching with Dynamic Step Count](3888-adaptive-ray-marching-with-dynamic-step-count.md)
Dynamically adjusts the number of steps per ray based on the count of currently active rays, differing from this method which uses a fixed step count per iteration but variable active set size.

### [Adaptive Ray Marching (Test)](15779-adaptive-ray-marching-test.md)
Processes rays in explicit batches with a fixed step count per batch, differing from this method which updates a single active set with variable steps per iteration.

## Operating characteristics
- **Time Complexity:** $O(N \cdot S_{active})$, where $N$ is the number of rays and $S_{active}$ is the average number of steps per active ray [G]. Early stopping reduces $S_{active}$ for converged rays, improving performance over fixed-step marching [S1].
- **Memory Complexity:** $O(N \cdot K)$ for storing query history for backpropagation, where $K$ is the number of queries kept per ray [S1].
- **Performance:** Enables high-resolution rendering (2048x2048) on single GPUs (e.g., GTX-1080Ti) by avoiding wasted computation on converged rays [S1].
- **Strengths:** Efficient for scenes with varying depth complexity; reduces compute for background and converged foreground pixels [S1].
- **Limitations:** Requires tuning of the step multiplier $\alpha$ (typically 1.2–1.8) to balance convergence speed and hole formation in thin areas [S1].

## Background
The method was introduced as "Dynamic Synchronized Inference" in the DIST framework [S1]. It addresses the inefficiency of naive parallel sphere tracing where all rays are updated synchronously, leading to wasted computation when some rays converge earlier than others [S1]. The implementation details were further explored in unofficial repositories such as B1ueber2y/DIST-Renderer [S2, unofficial].

## Sources
[S1] DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing, https://doi.org/10.1109/cvpr42600.2020.00209, fetched 2026-10-26
[S2] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
