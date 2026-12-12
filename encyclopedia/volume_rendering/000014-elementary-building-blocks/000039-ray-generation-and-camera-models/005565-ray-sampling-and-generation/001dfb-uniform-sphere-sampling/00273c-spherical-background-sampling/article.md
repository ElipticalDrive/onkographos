# Spherical Background Sampling

Also called: Spherical Map Sampling

## Overview
Spherical Background Sampling converts 3D ray directions into 2D UV coordinates to sample a background environment map, assuming the camera ray origins lie inside a background sphere [S2, S3, unofficial]. It differs from its parent [Uniform Sphere Sampling](1669-uniform-sphere-sampling.md) by mapping the direction vector directly to a texture coordinate space rather than generating random points, and from [Random Hemisphere Sampling](2034-random-hemisphere-sampling.md) by covering the full sphere [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   `rays_o`: Ray origins, shape $[N, 3]$ [S1, S3, unofficial].
*   `rays_d`: Ray directions, shape $[N, 3]$ [S1, S3, unofficial].
*   `radius`: Scalar float defining the background sphere radius [S1, S3, unofficial].
*   Output: Coordinates tensor of shape $[N, 2]$, containing UV values in range $[-1, 1]$ or $[0, 1]$ depending on the specific implementation variant [S1, S2, unofficial].

**Data Structures:**
*   Input tensors must be contiguous and located on the target device (e.g., CUDA) [S1, unofficial].
*   Output is a float tensor of shape $[N, 2]$ [S1, unofficial].

**Steps:**
1.  Extract the direction vector $v$ from `rays_d` [S2, unofficial].
2.  Calculate intermediate spherical angles using the direction components $v.x, v.y, v.z$ [S2, unofficial]:
    $$
    \begin{aligned}
    u_{raw} &= \text{atan2}(v.z, -v.x) \\
    v_{raw} &= \text{asin}(v.y)
    \end{aligned}
    $$
    Where $\text{atan2}$ returns values in $(-\pi, \pi]$ and $\text{asin}$ returns values in $[-\pi/2, \pi/2]$ [S2, unofficial].
3.  Scale the coordinates to map the angular range to $[0, 1]$ [S2, unofficial]:
    $$
    \begin{aligned}
    u_{scaled} &= u_{raw} \times 0.1591 \\
    v_{scaled} &= v_{raw} \times 0.3183
    \end{aligned}
    $$
    Note: $0.1591 \approx 1/(2\pi)$ and $0.3183 \approx 1/\pi$ [S2, unofficial].
4.  Offset the coordinates to center them [S2, unofficial]:
    $$
    \begin{aligned}
    u_{offset} &= u_{scaled} + 0.5 \\
    v_{offset} &= v_{scaled} + 0.5
    \end{aligned}
    $$
5.  Flip the coordinates to match standard image coordinate systems (top-left origin) [S2, unofficial]:
    $$
    \begin{aligned}
    u_{final} &= 1 - u_{offset} \\
    v_{final} &= 1 - v_{offset}
    \end{aligned}
    $$
    The result is returned as $\text{vec2}(u_{final}, v_{final})$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def spherical_background_sampling(rays_d: torch.Tensor) -> torch.Tensor:
    """
    Converts ray directions to UV coordinates for environment map sampling.
    
    Args:
        rays_d: Tensor of shape [N, 3] containing ray direction vectors.
        
    Returns:
        Tensor of shape [N, 2] with UV coordinates in [0, 1].
    """
    # Extract components
    vx = rays_d[:, 0]
    vy = rays_d[:, 1]
    vz = rays_d[:, 2]
    
    # Step 2: Calculate raw angles
    # atan2(y, x) in standard math is atan2(vz, -vx) here
    u_raw = torch.atan2(vz, -vx)
    v_raw = torch.asin(vy)
    
    # Step 3: Scale
    # 0.1591 approx 1/(2*pi), 0.3183 approx 1/pi
    u_scaled = u_raw * 0.1591
    v_scaled = v_raw * 0.3183
    
    # Step 4: Offset
    u_offset = u_scaled + 0.5
    v_offset = v_scaled + 0.5
    
    # Step 5: Flip
    u_final = 1.0 - u_offset
    v_final = 1.0 - v_offset
    
    return torch.stack([u_final, v_final], dim=-1)
```

**Parameters and Edge Cases:**
*   `radius`: While defined in some implementations [S1, S3, unofficial], the core UV mapping logic in [S2, unofficial] does not use the radius. The radius is likely used for ray-sphere intersection checks or normalization in broader contexts [S1, unofficial].
*   Precision: `asin` is undefined for $|v.y| > 1$. Directions should be normalized before sampling [G].
*   Boundaries: The mapping assumes a full sphere. If the environment map has a specific projection (e.g., equirectangular), this mapping aligns with it [S2, unofficial].

## Subtopics

### [Spherical Shell Initialization](18811-spherical-shell-initialization.md)
Represents the scene background as a volumetric shell between two concentric spheres, addressing the unreliability of sparse point clouds in distant regions. It ensures that the background is treated as a volumetric entity rather than a distant surface, improving stability in reconstruction tasks.

### Whole-Space Spherical Sampling
Sampling occurs along each input camera ray between its intersections with the near and far bounding spheres [S4]. Since all cameras are located inside the near-bound sphere, rays uniquely intersect with both spheres [S4]. Sample points are distributed along each ray and retained throughout training and subsequent sphoxel-based samplings to prevent the optimization from failing to escape local minima [S4].

## Operating characteristics
*   **Time Complexity:** $O(N)$ for $N$ rays, involving constant-time trigonometric operations per ray [S2, unofficial].
*   **Memory Complexity:** $O(N)$ to store the output coordinates [S1, unofficial].
*   **Strengths:** Efficiently maps 3D directions to 2D texture coordinates for environment lighting [S2, unofficial].
*   **Limitations:** Assumes ray origins are inside the sphere [S1, unofficial]. Does not account for occlusion or depth within the background [S2, unofficial].

## Background
Originated in implementations for neural rendering and 3D reconstruction, specifically in the `torch-ngp` library and related projects like Stable-Dreamfusion and RealFusion [S1, S3, unofficial]. It is used to sample environment maps for lighting and background in 3D Gaussian Splatting and NeRF-based methods [S1, S3, unofficial].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] HectorArellanoDev/WebGPUVoxelConeTracing, https://github.com/HectorArellanoDev/WebGPUVoxelConeTracing, fetched 2026-10-26 (unofficial)
[S3] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S4] OmniSDF: Scene Reconstruction Using Omnidirectional Signed Distance Functions and Adaptive Binoctrees, https://doi.org/10.1109/cvpr52733.2024.01912, fetched 2026-10-26
