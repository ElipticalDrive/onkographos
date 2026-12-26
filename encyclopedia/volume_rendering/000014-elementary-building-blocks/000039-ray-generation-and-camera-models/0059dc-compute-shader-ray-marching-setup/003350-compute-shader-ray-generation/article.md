# Compute Shader Ray Generation
Also called: Basic GPU Ray Generation via Compute Shader, CUDA Ray Generation, Kamera-Strahl-Erzeugung im Compute-Shader, Ray Generation Program

## Overview
This method generates initial camera rays (origin and direction) for every pixel in a framebuffer using a GPU compute shader, serving as the entry point for ray marching or ray casting [S2][S3, unofficial]. It differs from standard CPU-based ray generation by mapping one thread per pixel to a tiled block structure, computing normalized UV coordinates, and applying a pinhole camera model with explicit focal length and rotation matrices to orient the rays [S2][S3, unofficial]. Unlike [Compute Shader Voxel Raycasting with Corner Ray Interpolation](4215-compute-shader-voxel-raycasting-with-corner-ray-interpolatio.md), which interpolates pre-computed corner rays to avoid per-pixel matrix multiplication, this method computes the ray direction directly from UV coordinates and focal length for each thread [S1, unofficial].

## How it works
**Inputs:**
- `w`: Framebuffer width in pixels [S1, unofficial][S2].
- `h`: Framebuffer height in pixels [S1, unofficial][S2].
- `fov`: Field of view angle $\alpha$ in radians [S1, unofficial].
- `ro`: Camera position vector in world space [S3, unofficial].
- `theta` ($\theta$): Camera rotation angle around the Y-axis [S2][S3, unofficial].
- `phi` ($\phi$): Camera rotation angle around the X-axis [S2][S3, unofficial].

**Outputs:**
- `ray_origin`: The camera position $\vec{ro}$, which is constant for all rays [S3, unofficial].
- `ray_direction`: The normalized direction vector $\vec{rd}$ for the specific pixel [S2][S3, unofficial].

**Data Structures:**
- Thread ID: Derived from `DispatchThreadID` (or equivalent), providing a unique index for each thread in the dispatch grid [S1, unofficial].
- Block ID: The index of the thread block within the dispatch grid [S2].
- UV Coordinates: Floating-point 2D vector $[u, v]$ representing the normalized screen position [S2].

**Parameters:**
- `numthreads`: 64 threads per group, arranged in an $8 \times 8$ tile [S1, unofficial][S2].
- `focalLength` ($f$): Calculated as $f = 1 / \tan(\alpha/2)$, assuming a near plane width of 1 [S1, unofficial].
- Typical Dispatch: For a $1088 \times 720$ resolution, the dispatch arguments are $(136, 90, 1)$ [S1, unofficial].

**Steps:**

1.  **Determine Thread and Pixel Coordinates:**
    Calculate the global thread ID from the compute shader's built-in variables (e.g., `DispatchThreadID`) [S1, unofficial]. Determine the integer screen coordinates $(x, y)$ based on the thread ID within the block and the block ID within the grid [S2][S3, unofficial].

2.  **Normalize to UV Space:**
    Scale the integer coordinates to the range $[0, 1]$ by dividing by the framebuffer dimensions [S1, unofficial]. Center the coordinates around the origin to map the top-left pixel to $[-1, 1]$ and the bottom-right to $[1, -1]$ [S2][S3, unofficial]:
    $$ \vec{uv} = \left[ \frac{x}{w} \cdot 2 - 1, \frac{y}{h} \cdot 2 - 1 \right] $$
    Let $u$ be the x-component and $v$ be the y-component of $\vec{uv}$ [S1, unofficial][S2].

3.  **Calculate Initial Ray Direction ($\vec{rd}^0$):**
    Compute the unoriented ray direction vector using the UV coordinates and the focal length $f$ [S2][S3, unofficial]:
    $$ \vec{rd}^0 = \frac{[u, v, f]^T}{\sqrt{u^2 + v^2 + f^2}} $$
    This creates a virtual pinhole camera oriented towards $[0, 0, 1]$ [S2][S3, unofficial].

4.  **Orient Ray Direction:**
    Apply rotation matrices to orient the ray according to the camera angles $\theta$ (Y-axis) and $\phi$ (X-axis) [S2][S3, unofficial]. The final direction $\vec{rd}$ is:
    $$ \vec{rd} = R_y(\theta) \cdot R_x(\phi) \cdot \vec{rd}^0 $$
    Where:
    $$ R_y(\theta) = \begin{bmatrix} \cos\theta & 0 & \sin\theta \\ 0 & 1 & 0 \\ -\sin\theta & 0 & \cos\theta \end{bmatrix} $$
    $$ R_x(\phi) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\phi & -\sin\phi \\ 0 & \sin\phi & \cos\phi \end{bmatrix} $$
    [S2][S3, unofficial].

5.  **Set Ray Origin:**
    The ray origin $\vec{ro}$ is set to the camera position [S3, unofficial]. Any point $\vec{p}$ along the ray is computed as $\vec{p} = \vec{ro} + \vec{rd} \cdot t$ [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Compute Shader Entry Point
# Inputs: w (int), h (int), fov (float), ro (vec3), theta (float), phi (float)
# Outputs: ray_origin (out vec3), ray_direction (out vec3)

def compute_ray_generation(dispatch_thread_id, dispatch_block_id, w, h, fov, ro, theta, phi):
    # 1. Determine integer screen coordinates (x, y)
    # dispatch_thread_id.x/y are thread indices within the block
    # dispatch_block_id.x/y are block indices within the grid
    x = dispatch_block_id.x * 8 + dispatch_thread_id.x
    y = dispatch_block_id.y * 8 + dispatch_thread_id.y
    
    # 2. Normalize to UV space [-1, 1]
    u = (x / w) * 2.0 - 1.0
    v = (y / h) * 2.0 - 1.0
    
    # 3. Calculate focal length
    f = 1.0 / tan(fov / 2.0)
    
    # 4. Calculate initial unoriented direction
    len_rd0 = sqrt(u*u + v*v + f*f)
    rd0_x = u / len_rd0
    rd0_y = v / len_rd0
    rd0_z = f / len_rd0
    
    # 5. Apply rotations: R_x(phi) first, then R_y(theta)
    cos_theta = cos(theta)
    sin_theta = sin(theta)
    cos_phi = cos(phi)
    sin_phi = sin(phi)
    
    # R_x(phi) * rd0
    rx_rd0_x = rd0_x
    rx_rd0_y = rd0_y * cos_phi - rd0_z * sin_phi
    rx_rd0_z = rd0_y * sin_phi + rd0_z * cos_phi
    
    # R_y(theta) * (R_x(phi) * rd0)
    rd_x = rx_rd0_x * cos_theta + rx_rd0_z * sin_theta
    rd_y = rx_rd0_y
    rd_z = -rx_rd0_x * sin_theta + rx_rd0_z * cos_theta
    
    # 6. Output
    ray_origin = ro
    ray_direction = vec3(rd_x, rd_y, rd_z)
```

**Edge Cases and Pitfalls:**
- The sources do not specify handling for degenerate inputs such as $\text{fov} = 0$ or coordinate system inversions [S1, unofficial][S2][S3, unofficial]. Not given in the sources.

## Subtopics

### [Compute Shader Voxel Raycasting with Corner Ray Interpolation](4215-compute-shader-voxel-raycasting-with-corner-ray-interpolatio.md)
Generates view rays by bilinearly interpolating four pre-computed world-space corner rays of the camera's view frustum. It differs by avoiding per-pixel matrix-vector multiplication for ray direction generation, relying instead on spatial interpolation of boundary vectors. Choose this when performance is critical and the camera is static or moves slowly, allowing pre-computation of corner rays.

### [Cubemap Ray Marching (Combined)](16522-cubemap-ray-marching-combined.md)
A compute shader dispatch setup for rendering volumetric effects across a cube map environment. It configures shader resources and dispatches kernels to process multiple cube map faces in parallel. Choose this for environment mapping or 360-degree volumetric rendering.

## Operating characteristics
The sources do not provide measured performance, scaling behavior, or explicit complexity analysis beyond the per-pixel thread mapping [S2][S3, unofficial]. Not given in the sources.

## Background
This method originates from standard GPU ray tracing and ray marching implementations, particularly those using CUDA or DirectCompute [S2][S3, unofficial]. It is described in the context of raymarching distance fields and voxel rendering, where a compute shader is used to generate camera rays for each pixel [S2][S3, unofficial]. The specific formulation with UV normalization and rotation matrices is detailed in works on CUDA-based raymarching [S2][S3, unofficial] and voxel raycasting theses [S1, unofficial].

## Sources
[S1] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S2] Raymarching Distance Fields with CUDA, https://doi.org/10.3390/electronics10222730, fetched 2026-10-26
[S3] (PDF) Raymarching Distance Fields with CUDA - ResearchGate, https://www.researchgate.net/publication/356081826_Raymarching_Distance_Fields_with_CUDA, fetched 2026-10-27 (unofficial)
