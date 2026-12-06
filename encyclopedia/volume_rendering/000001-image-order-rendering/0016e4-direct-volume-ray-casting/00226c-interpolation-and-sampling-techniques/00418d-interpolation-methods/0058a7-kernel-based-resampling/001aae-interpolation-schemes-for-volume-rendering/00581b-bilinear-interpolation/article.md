# Bilinear Interpolation

Also called: 2D Linear Interpolation, Bi-interpolation linéaire, Bilinear Lerp, Bilinear Sampling, Bilinear Surface Construction, Linear Bi-interpolation

## Overview
Bilinear interpolation is a method for estimating the value of a function at a point within a two-dimensional rectangular grid by using the known values at the four surrounding corner points [S7]. It extends linear interpolation from one dimension to two by applying the process sequentially along each axis, resulting in a surface that is linear along any line parallel to the coordinate axes [S7]. In volume rendering, it is primarily used to sample scalar or vector fields from 2D slices, texture maps, or height fields, serving as the foundational 2D case for trilinear interpolation in 3D volumes [S7]. It provides C⁰ continuity across adjacent grid cells, meaning the function values are continuous but the first derivatives (gradients) are discontinuous at the boundaries [S7].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D grid of values $V$ with dimensions $W \times H$ (width $W$, height $H$), and a query coordinate $(x, y)$ in the continuous domain of the grid [S7].
*   **Output:** The interpolated scalar value $f(x, y)$.

**Data Structures:**
The grid is typically stored as a 1D contiguous array of size $W \times H$ [S10, unofficial]. The element at integer coordinates $(x, y)$ is stored at index $x \cdot H + y$ [S10, unofficial].

**Steps:**
1.  **Coordinate Clipping:** Clip the query coordinates $x$ and $y$ to the valid range $[0, W-1.001]$ and $[0, H-1.001]$ respectively to prevent out-of-bounds access during integer conversion [S3, unofficial].
2.  **Integer and Fractional Parts:** Compute the integer coordinates of the bottom-left corner of the grid cell:
    $$ x_0 = \lfloor x \rfloor, \quad y_0 = \lfloor y \rfloor $$
    Compute the fractional offsets:
    $$ f_x = x - x_0, \quad f_y = y - y_0 $$
    where $f_x, f_y \in [0, 1)$ [S3, unofficial].
3.  **Corner Sampling:** Retrieve the values at the four surrounding corners:
    $$ p_{00} = V(x_0, y_0) $$
    $$ p_{01} = V(x_0, y_0 + 1) $$
    $$ p_{10} = V(x_0 + 1, y_0) $$
    $$ p_{11} = V(x_0 + 1, y_0 + 1) $$
    [S3, unofficial].
4.  **Interpolation along X:** Perform linear interpolation along the x-axis for the top and bottom edges:
    $$ \text{top} = p_{00} \cdot (1 - f_x) + p_{01} \cdot f_x $$
    $$ \text{bot} = p_{10} \cdot (1 - f_x) + p_{11} \cdot f_x $$
    [S3, unofficial].
5.  **Interpolation along Y:** Perform linear interpolation along the y-axis between the results of step 4:
    $$ f(x, y) = \text{top} \cdot (1 - f_y) + \text{bot} \cdot f_y $$
    [S3, unofficial].

**Formula:**
The process is equivalent to the direct tensor product formula:
$$ f(x,y) = (1-f_x)(1-f_y)p_{00} + f_x(1-f_y)p_{10} + (1-f_x)f_y p_{01} + f_x f_y p_{11} $$
[S7].

**Parameters:**
*   **Grid Dimensions:** $W, H$.
*   **Coordinate System:** Typically normalized $[0, 1]$ or pixel indices $[0, W-1]$. If using normalized coordinates, they must be scaled by resolution before interpolation [S11, unofficial].
*   **Boundary Conditions:** Coordinates at the exact edge (e.g., $x = W-1$) require careful handling to avoid accessing $x_0+1$ out of bounds [S3, unofficial].
*   **Negative Indices:** If negative coordinates are possible, wrapping or clamping must be defined [S10, unofficial].

**Edge Cases and Pitfalls:**
*   **Continuity:** The method provides C⁰ continuity but first derivatives are discontinuous at grid boundaries [S7].
*   **Negative Indices:** If negative coordinates are possible, wrapping or clamping must be defined. Note that naive wrapping implementations may contain bugs if dimensions are mixed (e.g., using $H$ instead of $W$ for x-axis modulo) [S10, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bilinear_interpolate(grid, x, y, width, height):
    # 1. Clip coordinates to valid range [0, width-1.001] and [0, height-1.001]
    x = max(0.0, min(x, width - 1.001))
    y = max(0.0, min(y, height - 1.001))
    
    # 2. Compute integer parts and fractional parts
    x0 = int(x)
    y0 = int(y)
    fx = x - x0
    fy = y - y0
    
    # 3. Sample four corners using 1D layout: index = y * width + x
    p00 = grid[y0 * width + x0]
    p01 = grid[y0 * width + x0 + 1]
    p10 = grid[(y0 + 1) * width + x0]
    p11 = grid[(y0 + 1) * width + x0 + 1]
    
    # 4. Interpolate along x
    top = p00 * (1.0 - fx) + p01 * fx
    bot = p10 * (1.0 - fx) + p11 * fx
    
    # 5. Interpolate along y
    result = top * (1.0 - fy) + bot * fy
    
    return result
```

## Subtopics

### [Optimized Trilinear Reconstruction](2437-optimized-trilinear-reconstruction.md)
Optimized Trilinear Reconstruction is a method for accelerating the trilinear interpolation of volume data during direct volume ray casting by leveraging SIMD (Single Instruction, Multiple Data) processor extensions such as MMX, SSE, or 3DNow!. It improves memory copying and interpolation speed compared to scalar implementations.

### [Multi-Dimensional Interpolation Extension](2784-multi-dimensional-interpolation-extension.md)
This method extends one-dimensional reconstruction kernels to higher dimensions for volume rendering. It constructs a three-dimensional filter from a one-dimensional base kernel to correctly reconstruct signals on a regular mesh, distinguishing itself from radial extension methods by avoiding sample frequency ripple artifacts on structured grids.

### [POCS Interpolation Hardware Implementation](6377-pocs-interpolation-hardware-implementation.md)
A hardware architecture for implementing POCS interpolation filters in volume rendering, designed to overcome the quality limitations of standard tri-linear interpolation while remaining feasible within VLSI constraints. It distinguishes itself from [Bilinear Interpolation](858-bilinear-interpolation.md) by supporting larger kernel sizes ($3 \times 3 \times 3$ and $5 \times 5 \times 5$) using lookup tables and specialized memory banking to handle the high data throughput required for multi-voxel sampling.

### [Seamless Interpolation](17470-seamless-interpolation.md)
Seamless Interpolation is a method for rendering smooth surfaces stored in hierarchical tile-based structures (TileTrees) that eliminates pixelated appearance and interpolation seams at tile boundaries. It solves the problem of discontinuous color transitions when sampling from partially covered faces or n-leaves by computing a weighted sum of contributions from up to three adjacent face tiles ($T_x, T_y, T_z$) based on the surface normal. It differs from standard bilinear interpolation by explicitly handling multi-face visibility via binary alpha flags and normal-based dampening to ensure continuity across adaptive resolution boundaries and partial coverage areas.

### [Distance-driven Interpolation](23765-distance-driven-interpolation.md)
Distance-driven (DD) interpolation is a geometrical discretization model for volume rendering that computes interpolation weights based on the overlap length between voxel and detector bin footprints. Unlike destination-driven models that use $\beta^1$ for both projection and backprojection, DD is neither source nor destination driven, resulting in a matched pair (up to normalization) for projection and backprojection.

### Linear Interpolation on Polyhedra
Uses linear interpolation to scan-convert the front and back faces of each polyhedron [S14, unofficial]. Used for unstructured meshes. Exhibits C1 discontinuities common to linear interpolation [S14, unofficial]. Linear interpolation is used because reconstruction for non-uniform sampling on unstructured meshes is not well understood and is significantly more complex than uniform sampling [S14, unofficial].

### Temporal Interpolation
Linear interpolation between two sampled flow vectors of different time steps to handle dynamic vector fields [S15, unofficial]. Interpolated Vector: $M_R(v, t) = (1 - t)S_i(v) + tS_j(v)$ where $S_i(v), S_j(v)$ are vector field slices [S15, unofficial]. If $k$ is not in $[i, j]$, the equation yields extrapolation instead of interpolation [S15, unofficial].

### SVGS Bilinear Interpolation
A spatially varying function that divides each Gaussian surfel into four quadrants using bilinear interpolation, assigning a learnable color and opacity value to each quadrant [S16]. $F_c(p) = (1-u')(1-v')c_0 + (1-u')v'c_1 + u'(1-v')c_2 + u'v'c_3$, where $c_0..c_3$ are learnable colors for the four quadrants, and $u', v'$ are normalized coordinates [S16]. $u' = 1 / (1 + e^{-\lambda_s u})$, $v' = 1 / (1 + e^{-\lambda_s v})$, where $u,v$ are local coordinates and $\lambda_s$ controls the sigmoid changing rate [S16]. $\lambda_s = 5.0$ [S16]. Each Gaussian primitive stores 4 learnable colors ($c_0-c_3$) and 4 learnable opacities ($\alpha_0-\alpha_3$) for the four quadrants [S16]. This design may cause gradient vanishing issues [S16].

### Bilinear Interpolation with Sigmoid Scaling
A spatial color variation function that uses bilinear interpolation to model intra-primitive color changes, scaled by a sigmoid function to handle coordinates outside the standard (0,1) range [S16]. Coordinates $(u, v)$ are passed through a sigmoid function before bilinear sampling: $u' = \sigma(u)$, $v' = \sigma(v)$ [S16]. This maps arbitrary coordinates to (0,1) but compresses gradients near quadrant centers [S16]. Sigmoid scaling causes pixel gradients to approach zero near the center of a quadrant, leading to gradient vanishing during sharp color transitions and preventing perfect scene fitting [S16]. Bilinear interpolation is only effective when the spatial color pattern conforms to a four-quadrant distribution [S16]. Captures abrupt color transitions more effectively than tiny neural networks or movable kernels, but suffers from vanishing gradients in other regions, reducing overall expressiveness when multiple Gaussians are superimposed [S16].

### Ray-Texture UV Mapping and Interpolation
Computes UV coordinates for ray-Gaussian intersections to sample spatially varying colors from texture maps using bilinear interpolation [S17]. Cast a ray from the camera origin to find intersection point $p_i$ with the $i$-th Gaussian [S17]. Compute UV coordinates $u_i$ and $v_i$ using the tangent/bitangent vectors, intersection point, texel size, and texture dimensions [S17]. Sample the texture map $T_i$ at $(u_i, v_i)$ using bilinear interpolation to obtain color $c_{tex}$ [S17]. $u_i(p_i) = ((t_u)_i \cdot p_i) / T_{size} + (U_i - 1)/2$, where $(t_u)_i$ is the tangent vector of the $i$-th Gaussian, $p_i$ is the intersection point, $T_{size}$ is the texel size, and $U_i$ is the texture width [S17]. $v_i(p_i) = ((t_v)_i \cdot p_i) / T_{size} + (V_i - 1)/2$, where $(t_v)_i$ is the bitangent vector of the $i$-th Gaussian and $V_i$ is the texture height [S17].

### Pixel Level Data Dependent Interpolation
Scan the low-resolution source image X to initialize a 2D array $x_{mn}$, which records the edge direction of all four-pixel squares [S18, unofficial]. Scan the high-resolution target image Y to initialize a 2D array $y_{ij}$ [S18, unofficial]. Each $y_{ij}$ is inversely mapped to the sample image X. Use the array $x_{mn}$ to identify the triangle in which the inversely mapped point falls in the source image X. Calculate the value of $y_{ij}$ using barycentric interpolation. Detect outliers by comparing the difference $|a - c|$ and $|b - d|$ of four pixel values (represented as heights). The pair with the smaller difference is treated as an edge. In experiments with stamens (original photo 75x75 pixels, morphed texture 2048x2048 pixels), pixel level data dependent interpolation preserved details better than bilinear interpolation [S18, unofficial]. Compared to bilinear interpolation, pixel level data dependent interpolation keeps edges sharp and smooth areas smooth, whereas bilinear interpolation may blur edges [S18, unofficial].

### ASTC Weight Grid Interpolation
ASTC stores weight grids at a lower resolution than the texel grid for larger block sizes due to insufficient bits. Per-texel weights are interpolated from the stored weight grid during decompression using bilinear interpolation. The number of texel weights and the weight value BISE quantization level can be chosen on a per-block basis [S19].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample, as it involves a fixed number of arithmetic operations (8 multiplications, 4 additions/subtractions) and memory accesses (4 samples) regardless of grid size [S7].
*   **Memory Complexity:** $O(1)$ auxiliary memory per query, assuming the grid is accessible in random access time.
*   **Accuracy:** The approximation error is of order $O(h^2)$, where $h$ is the grid spacing, making it suitable for smooth functions but less accurate for those with higher curvature [S7].
*   **Strengths:** Computationally efficient, simple to implement, and provides smoother results than nearest-neighbor interpolation [S7]. It is widely used for image resizing and texture sampling [S7].
*   **Limitations:** Exhibits C⁰ continuity but first derivatives (gradients) are discontinuous at the boundaries [S7]. It may blur edges in images with sharp transitions compared to edge-aware methods [S18, unofficial].
*   **When to use:** When computational efficiency is critical and the underlying function is relatively smooth. Suitable for texture mapping, height field intersection, and 2D slice sampling in volume rendering [S1, S7].
*   **When not to use:** When high-frequency details or sharp edges must be preserved without blurring [S18, unofficial], or when C¹ continuity is required [S7].

## Background
Bilinear interpolation is a standard technique in computer graphics and image processing. It was used in early volume rendering systems for height field ray tracing, where a bilinear surface was interpolated from four height samples to determine intersection points [S1]. It is also fundamental in texture mapping and differentiable rendering pipelines, where it serves as the basis for sampling operations in frameworks like PyTorch (`grid_sample`) [S6, S12, unofficial]. The method is often contrasted with radial/angular interpolation in Fourier space reconstruction, where bilinear interpolation uses Euclidean distance for weights instead of polar distance [S13, unofficial].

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
