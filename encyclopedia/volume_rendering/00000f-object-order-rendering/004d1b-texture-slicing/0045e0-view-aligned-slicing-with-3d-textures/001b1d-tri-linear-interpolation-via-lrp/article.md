# Tri-linear Interpolation via LRP


## Overview
Tri-linear interpolation via LRP is a GPU-accelerated method for sampling volumetric data stored in 3D textures, estimating the scalar value at arbitrary floating-point coordinates by linearly interpolating the eight surrounding voxel values [S2, S3, unofficial]. It solves the problem of resampling discrete voxel grids into continuous space for volume rendering, providing smoother structural details than direct voxel rendering [S2, unofficial]. It sets itself apart from higher-order methods by using only linear blending factors and from CPU-based raycasting by leveraging hardware rasterization to interpolate texture coordinates "for free" between vertices [S3, unofficial].

## How it works
**Inputs:**
- A 3D texture containing volumetric data with dimensions $W \times H \times D$ [S3, unofficial].
- A 3D texture coordinate $(u, v, w)$ for the resampling point, where $u, v, w \in [0, 1]$ [S3, unofficial].

**Outputs:**
- The interpolated scalar value $S_X$ at arbitrary floating-point coordinates $(x, y, z)$ [S2, unofficial].

**Data Structures:**
- **3D Texture:** Stores the volume data and is accessed via hardware texture units [S3, unofficial].
- **Vertex Attributes:** Eight texture-coordinate attributes per vertex, storing the pre-computed texture coordinates for the eight nearest neighbors of the vertex [S3, unofficial].
- **Interpolated Coordinates:** During rasterization, the GPU interpolates the eight vertex attributes across the primitive, providing eight distinct texture coordinates for each fragment [S3, unofficial].

**Steps:**
1. **Pre-computation (Per-Vertex Stage):** For each vertex of the proxy geometry, calculate the texture coordinates of its eight nearest neighbors in the 3D texture grid and store them in eight separate texture-coordinate vertex attributes [S3, unofficial].
2. **Rasterization:** The GPU interpolates these eight sets of texture coordinates across the rendered primitive, so the addresses between the vertices are interpolated "for free" during the rasterization process [S3, unofficial].
3. **Blending Factor Calculation (Per-Fragment Stage):** For each of the eight interpolated texture coordinates $(u, v, w)$, calculate the blending factors by multiplying the texture coordinate by the original texture resolution $(W, H, D)$ to get absolute texel coordinates, then taking the fractional part of these coordinates [S3, unofficial].
   $$ \alpha = \text{frac}(u \cdot W) $$
   $$ \beta = \text{frac}(v \cdot H) $$
   $$ \gamma = \text{frac}(w \cdot D) $$
   Where $\text{frac}(x) = x - \lfloor x \rfloor$ [S2, S3, unofficial].
4. **Voxel Fetching:** Retrieve the eight corner voxel values using the integer floor and ceiling coordinates of the absolute texel positions [S2, unofficial].
   $$ S_{000} = \text{tex3D}(u, v, w) \text{ at } (\lfloor uW \rfloor, \lfloor vH \rfloor, \lfloor wD \rfloor) $$
   $$ S_{001} = \text{tex3D}(u, v, w) \text{ at } (\lfloor uW \rfloor, \lfloor vH \rfloor, \lceil wD \rceil) $$
   $$ S_{010} = \text{tex3D}(u, v, w) \text{ at } (\lfloor uW \rfloor, \lceil vH \rceil, \lfloor wD \rfloor) $$
   $$ S_{011} = \text{tex3D}(u, v, w) \text{ at } (\lfloor uW \rfloor, \lceil vH \rceil, \lceil wD \rceil) $$
   $$ S_{100} = \text{tex3D}(u, v, w) \text{ at } (\lceil uW \rceil, \lfloor vH \rfloor, \lfloor wD \rfloor) $$
   $$ S_{101} = \text{tex3D}(u, v, w) \text{ at } (\lceil uW \rceil, \lfloor vH \rfloor, \lceil wD \rceil) $$
   $$ S_{110} = \text{tex3D}(u, v, w) \text{ at } (\lceil uW \rceil, \lceil vH \rceil, \lfloor wD \rfloor) $$
   $$ S_{111} = \text{tex3D}(u, v, w) \text{ at } (\lceil uW \rceil, \lceil vH \rceil, \lceil wD \rceil) $$
5. **Interpolation:** Compute the final value $S_X$ using the trilinear formula [S2, unofficial]:
   $$ S_X = (1-\alpha)(1-\beta)(1-\gamma)S_{000} + \alpha(1-\beta)(1-\gamma)S_{100} + (1-\alpha)\beta(1-\gamma)S_{010} + \alpha\beta(1-\gamma)S_{110} + (1-\alpha)(1-\beta)\gamma S_{001} + \alpha(1-\beta)\gamma S_{101} + (1-\alpha)\beta\gamma S_{011} + \alpha\beta\gamma S_{111} $$

**Parameters:**
- $u, v, w$: 3D texture coordinates of the resampling point, range $[0, 1]$ [S3, unofficial].
- $W, H, D$: Original dimensions (width, height, depth) of the 3D texture [S3, unofficial].

**Pitfalls:**
- **Memory Bandwidth:** Trilinear interpolation requires eight memory reads per sample point, creating a high demand for memory bandwidth that can severely slow down rendering speed if memory latency is high [S1, unofficial].
- **Boundary Handling:** If the ceiling coordinate exceeds the volume dimension (e.g., $\lceil uW \rceil \ge W$), it must be clamped to the maximum index ($W-1$) to prevent out-of-bounds array access [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def tri_linear_interpolation_via_lrp(tex_coord, resolution, texture_fetch):
    """
    Performs tri-linear interpolation using the LRP method.
    
    Args:
        tex_coord (tuple): (u, v, w) texture coordinates in [0, 1].
        resolution (tuple): (W, H, D) dimensions of the 3D texture.
        texture_fetch (function): Function to fetch voxel value given integer indices (x, y, z).
        
    Returns:
        float: Interpolated scalar value.
    """
    u, v, w = tex_coord
    W, H, D = resolution
    
    # Multiply texture coordinates by resolution to get absolute coordinates
    abs_u = u * W
    abs_v = v * H
    abs_w = w * D
    
    # Compute integer floor and ceiling coordinates
    xf = math.floor(abs_u)
    xc = math.ceil(abs_u)
    yf = math.floor(abs_v)
    yc = math.ceil(abs_v)
    zf = math.floor(abs_w)
    zc = math.ceil(abs_w)
    
    # Boundary handling: clamp ceiling coordinates to maximum index per [S2, unofficial]
    xc = min(xc, W - 1)
    yc = min(yc, H - 1)
    zc = min(zc, D - 1)
    # Clamp floor coordinates to minimum index (0) to prevent negative indices [G]
    xf = max(xf, 0)
    yf = max(yf, 0)
    zf = max(zf, 0)
    
    # Calculate blending factors (fractional parts)
    alpha = abs_u - xf
    beta = abs_v - yf
    gamma = abs_w - zf
    
    # Retrieve the eight corner voxel values
    S000 = texture_fetch(xf, yf, zf)
    S001 = texture_fetch(xf, yf, zc)
    S010 = texture_fetch(xf, yc, zf)
    S011 = texture_fetch(xf, yc, zc)
    S100 = texture_fetch(xc, yf, zf)
    S101 = texture_fetch(xc, yf, zc)
    S110 = texture_fetch(xc, yc, zf)
    S111 = texture_fetch(xc, yc, zc)
    
    # Compute interpolated value
    S_X = (1 - alpha) * (1 - beta) * (1 - gamma) * S000 + \
          alpha * (1 - beta) * (1 - gamma) * S100 + \
          (1 - alpha) * beta * (1 - gamma) * S010 + \
          alpha * beta * (1 - gamma) * S110 + \
          (1 - alpha) * (1 - beta) * gamma * S001 + \
          alpha * (1 - beta) * gamma * S101 + \
          (1 - alpha) * beta * gamma * S011 + \
          alpha * beta * gamma * S111
          
    return S_X
```

## Subtopics

### [Coarsest-Level Lerp](2770-coarsest-level-lerp.md)
Coarsest-Level Lerp is a method for computing the value of a coarser-side octant vertex in Adaptive Mesh Refinement (AMR) volume rendering by performing trilinear interpolation on the coarsest level involved for any of the inputs. It solves the problem of generating consistent, continuous interpolants at level boundaries where a coarse octant meets finer children. It sets itself apart from Finest Level Lerp by utilizing the coarsest available resolution rather than the finest, and from Blending Between Levels (Fast) by being a deterministic, non-blending average that avoids the computational overhead of transparency-based blending.

### Index of Refraction Update via Trilinear Interpolation
A method to update a 3D volume texture of index of refraction (IOR) values based on particle positions, using trilinear interpolation to distribute a constant IOR increment (0.1) to the 8 surrounding grid cells [S4, unofficial]. It involves resetting the IOR volume, calculating floating-point cell coordinates for each particle, and updating the 8 neighboring cells using trilinear weights based on the fractional part of the cell coordinates [S4, unofficial].

### Tensor Core Accelerated Texture Interpolation
An attempt to use GPU matrix-multiplication units (Tensor Cores) to perform texture interpolation, outside of artificial neural networks [S5, unofficial]. This approach was found to be not very performant compared to standard methods, as matrix-multiplication units only work with predefined matrix sizes, achieve peak efficiency only with heavily reduced precision number formats, and are complicated to feed, making them difficult to use for applications that do not fit within those narrow constraints [S5, unofficial].

### Manual 3D Texture Interpolation
A custom interpolation method for 3D textures because hardware filtering cannot be used to avoid interpolating across block edges [S6, unofficial]. For a 2px width texture, sample locations are interpreted as 0 and 2 (edges) rather than 0.5 and 1.5 [S6, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample point, as it involves a fixed number of arithmetic operations and memory fetches [S2, S3, unofficial].
- **Memory Complexity:** $O(1)$ per sample point, requiring storage for 8 voxel values and blending factors [S1, unofficial].
- **Measured Performance:** Requires at least eight memory reads per sample point, resulting in millions or billions of memory reads per frame for real-time rendering [S1, unofficial].
- **Scaling:** Performance is heavily dependent on memory bandwidth and latency [S1, unofficial].
- **Strengths:** Provides smooth rendering of volumetric data, avoiding the blocky appearance of direct voxel rendering [S2, unofficial]. Hardware-accelerated via LRP instruction and texture units [S3, unofficial].
- **Limitations:** High memory bandwidth requirement and less structural detail compared to higher-order interpolation methods [S2, S3, unofficial].
- **When to use:** Real-time volume rendering where smoothness is prioritized over extreme detail, and hardware supports efficient 3D texture sampling [S1, S3, unofficial].
- **When not to use:** When memory bandwidth is severely constrained and higher-order interpolation is required for visual fidelity [S2, S3, unofficial].

## Background
Tri-linear interpolation is the primary interpolation method for volume rendering, providing smooth rendering of volumetric data [S1, unofficial]. It is a method of multivariate interpolation on a 3-D regular grid that approximates the value of a function at an intermediate point linearly, using function data on the lattice points [S2, unofficial]. The GPU-based implementation using the LRP instruction was described by Viola et al. [2004] in the context of hardware-accelerated frequency domain volume rendering [S3, unofficial]. It has been widely adopted in real-time volume rendering systems due to its balance of quality and performance [S1, unofficial].

## Sources
[S1] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S2] rhnfzl/raycasting-volume-rendering, https://github.com/rhnfzl/raycasting-volume-rendering, fetched 2026-10-26 (unofficial)
[S3] PDF Hardware-Accelerated Frequency Domain Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2004/viola-2004-har2/viola-2004-har2-Paper.pdf, fetched 2026-10-27 (unofficial)
[S4] ShengzhiWu/taichi-volume-renderer, https://github.com/ShengzhiWu/taichi-volume-renderer, fetched 2026-10-26 (unofficial)
[S5] Real-Time Rendering of Ultra-Large and Ultra-Detailed Virtual World using Voxels, https://hal.science/tel-05803730v1, fetched 2026-10-26 (unofficial)
[S6] Signed Distance Field Rendering Journey pt.1 – kosmonaut's blog, https://kosmonautblog.wordpress.com/2017/05/01/signed-distance-field-rendering-journey-pt-1/, fetched 2026-10-29 (unofficial)
