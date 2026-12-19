# Expected Term Rendering

Also called: Expected Termination (Depth) Rendering, depth rendering via expected termination

## Overview
Expected Term Rendering computes the expected termination distance (mean depth) for each ray by integrating the density field along the ray path [S1, unofficial]. It outputs a 1D tensor of size $Q$ (number of rays) containing the expected distance for each ray [S3, unofficial]. It differs from standard volume rendering, which integrates color and density, by outputting a scalar metric representing the mean distance to the first significant density threshold [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A density grid (volume), ray origins ($Q \times 3$), ray directions ($Q \times 3$), near and far clipping planes, and sampling parameters [S1, unofficial][G].
- **Output:** A 1D tensor of size $Q$ with dtype and device matching `rays.origins`, layout `kStrided`, and `requires_grad=false` [S1, unofficial].

**Data Structures:**
- **Rays:** Defined by origins and directions, packaged into a `SingleRaySpec` structure [S2, unofficial].
- **Grid:** Sparse or dense voxel grid storing density values [S1, unofficial].
- **Options:** Includes `near`, `far`, and sampling parameters passed as `opt` [S3, unofficial].

**Algorithm Steps:**
1. **Initialization:** Create an output tensor `results` of shape $\{Q\}$ with dtype matching `rays.origins.dtype()`, layout `kStrided`, device matching `rays.origins.device()`, and `requires_grad=false` [S1, unofficial].
2. **Ray Specification:** For each ray, determine the valid interval $[t_{min}, t_{max}]$ within the volume bounds and near/far planes, and create a `SingleRaySpec` [S2, unofficial].
3. **Kernel Launch:** Launch a CUDA kernel `device::render_ray_expected_term_kernel` [S1, unofficial].
   - Number of blocks: `CUDA_N_BLOCKS_NEEDED(Q, TRACE_RAY_CUDA_THREADS)` [S2, unofficial].
   - Threads per block: `TRACE_RAY_CUDA_THREADS` [S1, unofficial].
   - Arguments: `grid`, `rays`, `opt`, and `results.data_ptr<float>()` [S2, unofficial].
4. **Kernel Execution (Per Ray):**
   - Sample points along the ray within $[t_{min}, t_{max}]$ [S1, unofficial].
   - For each sample point $i$ at distance $t_i$:
     - Query density $\sigma_i$ from the grid.
     - Compute transmittance $T_i = \exp(-\sum_{j=0}^{i-1} \sigma_j \Delta t_j)$ [G].
     - Compute weight $w_i = T_i (1 - \exp(-\sigma_i \Delta t_i))$ [G].
     - Accumulate expected distance: $E[t] += w_i \cdot t_i$ [G].
   - The result for the ray is the accumulated $E[t]$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_ray_expected_term(grid, rays_origins, rays_directions, near, far, num_samples):
    """
    Computes expected termination distance for a batch of rays.
    
    Args:
        grid: Density volume accessor with query(point) -> float.
        rays_origins: List of (x, y, z) tuples, length Q.
        rays_directions: List of (x, y, z) tuples, length Q.
        near: Float, near plane distance.
        far: Float, far plane distance.
        num_samples: Integer, number of samples per ray.
        
    Returns:
        results: List of floats, length Q, with expected distances.
    """
    Q = len(rays_origins)
    results = [0.0] * Q
    
    for r in range(Q):
        o = rays_origins[r]
        d = rays_directions[r]
        
        # Normalize direction
        d_len = math.sqrt(d[0]**2 + d[1]**2 + d[2]**2)
        if d_len == 0.0:
            results[r] = far
            continue
        d = (d[0]/d_len, d[1]/d_len, d[2]/d_len)
        
        # Compute ray bounds (simplified AABB intersection)
        t_min = max(near, 0.0)
        t_max = far
        # In a full implementation, t_min and t_max would be clamped to the volume's bounding box.
        if t_min >= t_max:
            results[r] = far
            continue
            
        dt = (t_max - t_min) / num_samples
        transmittance = 1.0
        expected_dist = 0.0
        
        for i in range(num_samples):
            t_i = t_min + (i + 0.5) * dt
            p = (o[0] + t_i * d[0], o[1] + t_i * d[1], o[2] + t_i * d[2])
            sigma = grid.query(p)
            
            alpha = 1.0 - math.exp(-sigma * dt)
            weight = transmittance * alpha
            expected_dist += weight * t_i
            transmittance *= (1.0 - alpha)
            
        results[r] = expected_dist
        
    return results
```

**Parameters:**
- `TRACE_RAY_CUDA_THREADS`: Number of CUDA threads per block for the expected term rendering kernel [S1, unofficial].
- `near`, `far`: Near and far clipping planes [S3, unofficial].
- `num_samples`: Number of samples per ray. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** Accumulation of transmittance can suffer from underflow for long rays with high density. Use log-space accumulation if necessary [G].
- **Boundaries:** Rays that do not intersect the volume should return a default value (e.g., `far` or `NaN`) [G].
- **Degenerate Input:** Zero-length rays or zero-length intervals should be handled to avoid division by zero [G].

## Subtopics

### [Expected Term Ray Tracing](14910-expected-term-ray-tracing.md)
Expected Term Ray Tracing computes the expected distance to the first opaque surface along a ray traversing a sparse voxel grid. It differs from standard volume rendering, which integrates color and density, by outputting a scalar metric representing the mean distance to the first significant density threshold. It differs from its sibling [Plenoxel Sigma Threshold Ray Tracing](14911-plenoxel-sigma-threshold-ray-tracing.md) by integrating the weighted distance contribution across samples rather than returning a hard binary threshold distance.

## Operating characteristics
- **Time Complexity:** $O(Q \cdot N)$, where $Q$ is the number of rays and $N$ is the number of samples per ray [G].
- **Memory Complexity:** $O(Q)$ for storing the output tensor, plus $O(1)$ per ray for intermediate transmittance and expected distance accumulators [G].
- **Performance:** Performance depends on the density grid access pattern and sampling strategy [G].
- **Strengths:** Provides a smooth, differentiable depth estimate. Useful for inverse rendering and depth supervision [S1, unofficial][S2, unofficial][S3, unofficial].
- **Limitations:** Sensitive to noise in the density field. May produce biased estimates if the density distribution is not well-behaved [G].
- **When to use:** When a differentiable depth map is needed for training or optimization [G].
- **When not to use:** When a hard depth boundary is required (use [Sigma-Threshold Depth Rendering](5955-sigma-threshold-depth-rendering.md) instead) [G].

## Background
Expected Term Rendering is used in differentiable volume rendering pipelines, particularly in the context of neural radiance fields (NeRF) and inverse rendering [S1, unofficial][S2, unofficial][S3, unofficial]. The method is closely related to the concept of expected depth in volume rendering literature [G]. Origin and specific historical development are not given in the sources.

## Sources
[S1] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S2] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
[S3] OSHMOS/IPRF, https://github.com/OSHMOS/IPRF, fetched 2026-10-27 (unofficial)
