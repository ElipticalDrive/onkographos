# Bilinear Interpolation

Also called: 2D Linear Interpolation, Bi-interpolation linéaire, Bilinear Lerp, Bilinear Sampling, Bilinear Surface Construction, Linear Bi-interpolation

## Overview
Bilinear interpolation is a method for estimating the value of a function at a point within a two-dimensional rectangular grid by using the known values at the four surrounding corner points [S7]. It extends linear interpolation from one dimension to two by applying the process sequentially along each axis, resulting in a surface that is linear along any line parallel to the coordinate axes [S7]. In volume rendering, it is primarily used to sample 2D texture maps (e.g., for surface coloring or transfer functions) or to interpolate height fields for ray-surface intersection [S1, S17]. It provides $C^0$ continuity but first derivatives (gradients) are discontinuous at the boundaries [S7][S14, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 2D grid of values $V$ with dimensions $W \times H$ (width $W$, height $H$), and a query point $(x, y)$ where $x \in [0, W-1]$ and $y \in [0, H-1]$ [S7].
- Output: The interpolated scalar value $f(x, y)$.

**Data Structures:**
The grid is typically stored as a 1D contiguous array of size $W \times H$ [S10, unofficial]. For the layout where element at $(x, y)$ is stored at index $x \cdot H + y$ [S10, unofficial], or row-major $y \cdot W + x$ in image processing frameworks [S3, unofficial].

**Steps:**
1. **Boundary Clipping:** Clip $x$ and $y$ to the valid range $[0, W-1-\epsilon]$ and $[0, H-1-\epsilon]$ respectively, where $\epsilon$ is a small value (e.g., 0.001) to avoid accessing out-of-bounds neighbors when $x$ or $y$ is exactly an integer boundary [S3, unofficial].
2. **Grid Cell Identification:** Compute the integer coordinates of the bottom-left corner of the cell containing $(x, y)$:
   $$ x_0 = \lfloor x \rfloor, \quad y_0 = \lfloor y \rfloor $$
   The grid cell is bounded by corners at $(x_0, y_0)$, $(x_0+1, y_0)$, $(x_0, y_0+1)$, and $(x_0+1, y_0+1)$ [S7].
3. **Fractional Parts:** Compute the fractional offsets within the cell:
   $$ f_x = x - x_0, \quad f_y = y - y_0 $$
   where $f_x, f_y \in [0, 1)$ [S3, unofficial].
4. **Sample Corners:** Retrieve the values at the four corners:
   $$ v_{00} = V(x_0, y_0), \quad v_{10} = V(x_0+1, y_0) $$
   $$ v_{01} = V(x_0, y_0+1), \quad v_{11} = V(x_0+1, y_0+1) $$
5. **Interpolation:** Perform linear interpolation along the x-axis for both y-rows, then along the y-axis:
   $$ \text{top} = v_{00} \cdot (1 - f_x) + v_{10} \cdot f_x $$
   $$ \text{bot} = v_{01} \cdot (1 - f_x) + v_{11} \cdot f_x $$
   $$ f(x, y) = \text{top} \cdot (1 - f_y) + \text{bot} \cdot f_y $$
   Alternatively, using the direct tensor product formula [S7]:
   $$ f(x, y) = (1-f_x)(1-f_y)v_{00} + f_x(1-f_y)v_{10} + (1-f_x)f_y v_{01} + f_x f_y v_{11} $$

**Parameters:**
- **Coordinate Alignment:** In some frameworks (e.g., PyTorch), `align_corners=True` maps the extreme values of the input and output tensors to -1 and 1, affecting the exact coordinate mapping [S6, S12, unofficial].
- **Padding Mode:** Boundary handling for coordinates outside the grid. "Zeros" pads with 0, "border" repeats edge values [S12, unofficial].

**Edge Cases and Pitfalls:**
- **Discontinuity:** Bilinear interpolation provides $C^0$ continuity; gradients are discontinuous at cell boundaries, which can cause visible artifacts in smooth shading [S7][S14, unofficial].
- **Negative Indices:** If negative coordinates are passed, wrapping logic must be applied carefully. A common bug in implementations is using the wrong dimension for modulo operations (e.g., using height for width wrapping) [S10, unofficial].
- **Extrapolation:** If query points fall outside the grid boundaries, standard bilinear interpolation does not define behavior unless boundary conditions (clamping, wrapping, or zero-padding) are explicitly set [S12, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bilinear_interpolate(grid, x, y, width, height):
    # 1. Clip coordinates to valid range, leaving a small margin for neighbor access
    x = max(0.0, min(x, width - 1.001))
    y = max(0.0, min(y, height - 1.001))
    
    # 2. Compute integer and fractional parts
    x0 = int(x)
    y0 = int(y)
    fx = x - x0
    fy = y - y0
    
    # 3. Access corner values (row-major layout: index = y * width + x)
    v00 = grid[y0 * width + x0]
    v10 = grid[y0 * width + (x0 + 1)]
    v01 = grid[(y0 + 1) * width + x0]
    v11 = grid[(y0 + 1) * width + (x0 + 1)]
    
    # 4. Interpolate
    top = v00 * (1.0 - fx) + v10 * fx
    bot = v01 * (1.0 - fx) + v11 * fx
    result = top * (1.0 - fy) + bot * fy
    
    return result
```

## Subtopics

### [Optimized Trilinear Reconstruction](2437-optimized-trilinear-reconstruction.md)
Optimized Trilinear Reconstruction accelerates trilinear interpolation (the 3D extension of bilinear) using SIMD extensions like MMX, SSE, or 3DNow!. It improves memory copying and interpolation speed compared to scalar implementations.

### [Multi-Dimensional Interpolation Extension](2784-multi-dimensional-interpolation-extension.md)
This method extends one-dimensional reconstruction kernels to higher dimensions for volume rendering. It constructs a three-dimensional filter from a one-dimensional base kernel to correctly reconstruct signals on a regular mesh, distinguishing itself from radial extension methods by avoiding sample frequency ripple artifacts on structured grids.

### [POCS Interpolation Hardware Implementation](6377-pocs-interpolation-hardware-implementation.md)
A hardware architecture for implementing POCS interpolation filters in volume rendering, designed to overcome the quality limitations of standard tri-linear interpolation while remaining feasible within VLSI constraints. It distinguishes itself from Bilinear Interpolation by supporting larger kernel sizes ($3 \times 3 \times 3$ and $5 \times 5 \times 5$) using lookup tables and specialized memory banking to handle the high data throughput required for multi-voxel sampling.

### [Seamless Interpolation](17470-seamless-interpolation.md)
Seamless Interpolation is a method for rendering smooth surfaces stored in hierarchical tile-based structures (TileTrees) that eliminates pixelated appearance and interpolation seams at tile boundaries. It solves the problem of discontinuous color transitions when sampling from partially covered faces or n-leaves by computing a weighted sum of contributions from up to three adjacent face tiles ($T_x, T_y, T_z$) based on the surface normal. It differs from standard bilinear interpolation by explicitly handling multi-face visibility via binary alpha flags and normal-based dampening to ensure continuity across adaptive resolution boundaries and partial coverage areas.

### [Distance-driven Interpolation](23765-distance-driven-interpolation.md)
Distance-driven (DD) interpolation is a geometrical discretization model for volume rendering that computes interpolation weights based on the overlap length between voxel and detector bin footprints. Unlike destination-driven models that use $\beta^1$ for both projection and backprojection, DD is neither source nor destination driven, resulting in a matched pair (up to normalization) for projection and backprojection.

### Linear Interpolation on Polyhedra
Uses linear interpolation to scan-convert the front and back faces of each polyhedron [S14, unofficial]. Used for unstructured meshes. Exhibits $C^1$ discontinuities common to linear interpolation [S14, unofficial]. Linear interpolation is used because reconstruction for non-uniform sampling on unstructured meshes is not well understood and is significantly more complex than uniform sampling [S14, unofficial].

### Temporal Interpolation
Linear interpolation between two sampled flow vectors of different time steps to handle dynamic vector fields [S15, unofficial]. Interpolated Vector: $M_R(v, t) = (1 - t)S_i(v) + tS_j(v)$ where $S_i(v), S_j(v)$ are vector field slices [S15, unofficial]. If $k$ is not in $[i, j]$, the equation yields extrapolation instead of interpolation [S15, unofficial].

### SVGS Bilinear Interpolation
A spatially varying function that divides each Gaussian surfel into four quadrants using bilinear interpolation, assigning a learnable color and opacity value to each quadrant [S16]. Formula: $F_c(p) = (1-u')(1-v')c_0 + (1-u')v'c_1 + u'(1-v')c_2 + u'v'c_3$, where $c_0..c_3$ are learnable colors. Coordinates are rescaled via sigmoid: $u' = 1 / (1 + e^{-\lambda_s u})$ [S16]. Parameter $\lambda_s = 5.0$ [S16]. This design may cause gradient vanishing issues [S16].

### Bilinear Interpolation with Sigmoid Scaling
A spatial color variation function that uses bilinear interpolation to model intra-primitive color changes, scaled by a sigmoid function to handle coordinates outside the standard (0,1) range [S16]. Sigmoid scaling causes pixel gradients to approach zero near the center of a quadrant, leading to gradient vanishing during sharp color transitions and preventing perfect scene fitting [S16]. Bilinear interpolation is only effective when the spatial color pattern conforms to a four-quadrant distribution [S16].

### Ray-Texture UV Mapping and Interpolation
Computes UV coordinates for ray-Gaussian intersections to sample spatially varying colors from texture maps using bilinear interpolation [S17]. UV coordinates are computed as $u_i(p_i) = ((t_u)_i \cdot p_i) / T_{size} + (U_i - 1)/2$ [S17]. The texture map is sampled at $(u_i, v_i)$ using bilinear interpolation to obtain color $c_{tex}$ [S17].

### Pixel Level Data Dependent Interpolation
Scans low-resolution source image to initialize edge direction arrays, then uses barycentric interpolation on high-resolution target images [S18, unofficial]. Detects outliers by comparing pixel value differences [S18, unofficial]. Preserves details better than bilinear interpolation in experiments with stamens (75x75 to 2048x2048), keeping edges sharp while bilinear blurs them [S18, unofficial].

### ASTC Weight Grid Interpolation
ASTC stores weight grids at a lower resolution than the texel grid for larger block sizes due to insufficient bits [S19]. Per-texel weights are interpolated from the stored weight grid during decompression using bilinear interpolation [S19]. The number of texel weights and weight value BISE quantization level can be chosen on a per-block basis [S19].

## Operating characteristics
- **Time Complexity:** $O(1)$ per query point, as it always accesses exactly four neighbors regardless of grid size [S7].
- **Memory Complexity:** $O(W \cdot H)$ to store the grid [S10, unofficial].
- **Accuracy:** The approximation error is of order $O(h^2)$, where $h$ is the grid spacing [S7]. It is suitable for smooth functions but less accurate for those with higher curvature [S7].
- **Continuity:** Provides $C^0$ continuity (continuous values) but discontinuous first derivatives (gradients) at cell boundaries [S7][S14, unofficial].
- **Strengths:** Computationally efficient, simple to implement, and widely supported by hardware texture units [S11, unofficial].
- **Limitations:** Introduces blurring compared to higher-order methods; suffers from gradient discontinuities which can be visible in shading; not suitable for non-uniform meshes without significant modification [S14, unofficial].

## Background
Bilinear interpolation is a standard technique in computer graphics and image processing for resampling data on a 2D grid [S7]. It was used in height field ray tracing systems [S1] and for determining colors within triangles in smoke rendering [S4, unofficial]. The method is foundational for many higher-order schemes and remains a default in many graphics APIs due to its efficiency [S11, unofficial].

## Sources
[S1] Accelerating the ray tracing of height fields, https://doi.org/10.1145/988834.988878, fetched 2026-10-30
[S2] K-Planes: Explicit Radiance Fields in Space, Time, and Appearance, https://doi.org/10.1109/cvpr52729.2023.01201, fetched 2026-10-26
[S3] devarshh/volumetric-video-4dgs, https://github.com/devarshh/volumetric-video-4dgs, fetched 2026-10-26 (unofficial)
[S4] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)
[S5] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S6] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S7] trilinear interpolation, https://grokipedia.com/page/Trilinear_interpolation, fetched 2026-10-26
[S8] [PDF] Volume Rendering for Computational Fluid Dynamics: Initial Results, https://www.nas.nasa.gov/assets/nas/pdf/techreports/1991/rnr-91-026.pdf, fetched 2026-10-26 (unofficial)
[S9] DiffBMP: Differentiable Rendering with Bitmap Primitives, https://doi.org/10.48550/arXiv.2602.22625, fetched 2026-10-27 (unofficial)
[S10] mkazhdan/IsoSurfaceExtraction, https://github.com/mkazhdan/IsoSurfaceExtraction, fetched 2026-10-27 (unofficial)
[S11] PDF GPU-based Frequency Domain Volume Rendering - TU Wien, https://www.cg.tuwien.ac.at/research/publications/2004/Viola-2004-GPU/Viola-2004-GPU-Paper.pdf, fetched 2026-10-27 (unofficial)
[S12] itu-biai/torchtomo, https://github.com/itu-biai/torchtomo, fetched 2026-10-27 (unofficial)
[S13] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
[S14] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S15] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
[S16] SVGS: Enhancing Gaussian Splatting Using Primitives With Spatially Varying Colors., https://doi.org/10.1109/tvcg.2026.3690745, fetched 2026-10-26
[S17] TexGS-VolVis: Expressive Scene Editing for Volume Visualization via Textured Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3634643, fetched 2026-10-30
[S18] Texture Mapping Volume Objects, https://doi.org/10.2312/vvg.20051006, fetched 2026-10-30 (unofficial)
[S19] astc-encoder/Docs/FormatOverview.md at main · ARM-software ... - GitHub, https://github.com/ARM-software/astc-encoder/blob/main/Docs/FormatOverview.md, fetched 2026-10-30
