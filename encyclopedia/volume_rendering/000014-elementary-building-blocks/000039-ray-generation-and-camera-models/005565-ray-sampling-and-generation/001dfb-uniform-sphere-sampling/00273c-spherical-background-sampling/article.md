# Spherical Background Sampling

Also called: Spherical Map Sampling

## Overview
Spherical Background Sampling converts 3D ray directions into 2D UV coordinates to sample a background environment map, assuming camera ray origins lie inside a background sphere [S1, unofficial][S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
* `rays_o`: Ray origins, shape $[N, 3]$ [S1, unofficial][S3, unofficial].
* `rays_d`: Ray directions, shape $[N, 3]$ [S1, unofficial][S3, unofficial].
* `radius`: Scalar float defining the background sphere radius [S1, unofficial][S3, unofficial].
* Output: Coordinates tensor of shape $[N, 2]$ [S1, unofficial][S3, unofficial].

**Data Structures:**
* Input tensors are processed as contiguous batches [S1, unofficial].
* Output is a float tensor of shape $[N, 2]$ [S1, unofficial][S3, unofficial].

**Steps:**
1. Extract direction components $v_x, v_y, v_z$ from `rays_d` [S2, unofficial].
2. Compute raw spherical angles using the direction components:
   $$
   \begin{aligned}
   u &= \operatorname{atan2}(v_z, -v_x) \\
   v &= \operatorname{asin}(v_y)
   \end{aligned}
   $$
   [S2, unofficial]
3. Scale the coordinates to map the angular range:
   $$
   \begin{aligned}
   u &\leftarrow u \times 0.1591 \\
   v &\leftarrow v \times 0.3183
   \end{aligned}
   $$
   [S2, unofficial]
4. Offset the coordinates:
   $$
   \begin{aligned}
   u &\leftarrow u + 0.5 \\
   v &\leftarrow v + 0.5
   \end{aligned}
   $$
   [S2, unofficial]
5. Flip the coordinates to match standard image coordinate systems (top-left origin):
   $$
   \begin{aligned}
   u &\leftarrow 1 - u \\
   v &\leftarrow 1 - v
   \end{aligned}
   $$
   [S2, unofficial]
6. Return the stacked result as a tensor of shape $[N, 2]$ [S1, unofficial][S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def sph_from_ray(rays_o: torch.Tensor, rays_d: torch.Tensor, radius: float) -> torch.Tensor:
    """
    Converts ray directions to UV coordinates for environment map sampling.
    
    Args:
        rays_o: Tensor of shape [N, 3] containing ray origins.
        rays_d: Tensor of shape [N, 3] containing ray directions.
        radius: Scalar float defining the background sphere radius.
        
    Returns:
        Tensor of shape [N, 2] with UV coordinates.
    """
    vx = rays_d[:, 0]
    vy = rays_d[:, 1]
    vz = rays_d[:, 2]
    
    u_raw = torch.atan2(vz, -vx)
    v_raw = torch.asin(vy)
    
    u_scaled = u_raw * 0.1591
    v_scaled = v_raw * 0.3183
    
    u_offset = u_scaled + 0.5
    v_offset = v_scaled + 0.5
    
    u_final = 1.0 - u_offset
    v_final = 1.0 - v_offset
    
    return torch.stack([u_final, v_final], dim=-1)
```

**Parameters and Edge Cases:**
* `radius`: Passed to the backend function but not used in the UV mapping formula itself [S1, unofficial][S2, unofficial].
* Precision: `asin` is undefined for $|v_y| > 1$; directions should be normalized to unit length before sampling [G].
* Range: Sources state the output range is $[-1, 1]$ [S1, unofficial][S3, unofficial], but the explicit scaling and offsetting steps mathematically produce values in $[0, 1]$ [S2, unofficial].

## Subtopics

### [Spherical Shell Initialization](18811-spherical-shell-initialization.md)
Represents the scene background as a volumetric shell between two concentric spheres, addressing the unreliability of sparse point clouds in distant regions.

### Whole-Space Spherical Sampling
Sampling occurs along each input camera ray between its intersections with the near and far bounding spheres [S4]. Since all cameras are located inside the near-bound sphere, rays uniquely intersect with both spheres [S4]. Sample points are distributed along each ray and retained throughout training and subsequent sphoxel-based samplings to prevent the optimization from failing to escape local minima [S4].

## Operating characteristics
Time and memory complexity are not given in the sources. The method efficiently maps 3D directions to 2D coordinates for background sampling [S2, unofficial]. It assumes ray origins are inside the sphere [S1, unofficial].

## Background
Originated in implementations for neural rendering and 3D reconstruction, specifically in the `torch-ngp` library and related projects like Stable-Dreamfusion and RealFusion [S1, unofficial][S3, unofficial]. The function is implemented as a custom PyTorch autograd function in some codebases [S3, unofficial].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] HectorArellanoDev/WebGPUVoxelConeTracing, https://github.com/HectorArellanoDev/WebGPUVoxelConeTracing, fetched 2026-10-26 (unofficial)
[S3] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S4] OmniSDF: Scene Reconstruction Using Omnidirectional Signed Distance Functions and Adaptive Binoctrees, https://doi.org/10.1109/cvpr52733.2024.01912, fetched 2026-10-26
