# Trilinear Interpolation

Also called: 3D Linear Interpolation, First-Order Interpolation, Interpolação trilinear, Linear Interpolation (Trilinear), Trilinear Interpolant, Trilinear Sampling, Voxel Trilinear Interpolation

## Overview
Trilinear interpolation estimates the value of a scalar field at an arbitrary 3D coordinate by computing a weighted average of the eight surrounding voxel values in a regular grid [S1, S2, unofficial]. It solves the problem of discretization artifacts (such as the "staircase" effect) inherent in nearest-neighbor sampling by providing a continuous, first-order approximation of the underlying signal [S9, unofficial][S21, book]. It is distinguished from its siblings by its separability into seven linear operations and its balance between computational efficiency and visual smoothness, though it introduces bias and discontinuous derivatives at cell boundaries compared to higher-order methods like cubic interpolation [S8, S9, S10, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{p} = (x, y, z)$ in voxel space, and a 3D volume data structure $V$ defined on a regular grid with dimensions $D_x \times D_y \times D_z$ [S24, unofficial]. The grid is assumed to have unit cell size or normalized coordinates $[0, 1]$ per dimension [S2, S9, unofficial].
*   **Output:** A single scalar value $V(\mathbf{p})$ representing the interpolated density or intensity at $\mathbf{p}$ [S1, unofficial][S11].

**Data Structures:**
The volume data is typically stored in a 1D array or 3D array with row-major ordering [S14, unofficial]. For a query, the eight corner values are accessed [S14, unofficial]. Let the integer indices of the lower corner be $i_0, j_0, k_0$ [S16, unofficial]. The eight values are:
$$
\begin{aligned}
v_{000} &= V(i_0, j_0, k_0) & v_{100} &= V(i_0+1, j_0, k_0) \\
v_{010} &= V(i_0, j_0+1, k_0) & v_{110} &= V(i_0+1, j_0+1, k_0) \\
v_{001} &= V(i_0, j_0, k_0+1) & v_{101} &= V(i_0+1, j_0, k_0+1) \\
v_{011} &= V(i_0, j_0+1, k_0+1) & v_{111} &= V(i_0+1, j_0+1, k_0+1)
\end{aligned}
$$
[S11][S16, unofficial]

**Numbered Steps:**
1.  **Coordinate Normalization and Offset:** Convert the query point to voxel coordinates [S15, unofficial]. If the volume data represents values at voxel *centers*, shift the coordinate by $-0.5$ along each axis to align the grid with voxel corners. This ensures that a sample point at the center of a voxel returns that voxel's value exactly [S1, S13, unofficial].
    $$ \mathbf{p}_{\text{lattice}} = \mathbf{p}_{\text{voxel}} - 0.5 $$
    [S1, unofficial]
2.  **Index Calculation:** Compute the integer indices of the lower corner of the containing voxel using the floor function [S13, unofficial].
    $$ i_0 = \lfloor p_x \rfloor, \quad j_0 = \lfloor p_y \rfloor, \quad k_0 = \lfloor p_z \rfloor $$
    [S16, unofficial]
3.  **Boundary Clamping:** Clamp the indices to prevent out-of-bounds access [S16, unofficial]. The upper indices $i_1 = i_0 + 1$, etc., must not exceed the grid dimensions minus one [S22, unofficial]. If the query point is exactly on the upper boundary, the index is clamped to the last valid voxel [S14, S16, S22, unofficial].
    $$ i_1 = \min(i_0 + 1, D_x - 1), \quad \text{etc.} $$
    [S14, unofficial]
4.  **Fractional Weights:** Calculate the fractional distances (weights) within the voxel [S16, unofficial].
    $$ w_x = p_x - i_0, \quad w_y = p_y - j_0, \quad w_z = p_z - k_0 $$
    [S14, S16, unofficial]
    Note: If the grid spacing is non-uniform, weights are calculated as $w_x = \frac{x - x_{i_0}}{x_{i_1} - x_{i_0}}$ [S17, unofficial].
5.  **Interpolation:** Perform three stages of linear interpolation [S9, unofficial].
    *   **Stage 1 (X-axis):** Interpolate along the x-axis for the four y-z pairs [S24, unofficial].
        $$
        \begin{aligned}
        c_{00} &= v_{000}(1-w_x) + v_{100}w_x \\
        c_{10} &= v_{010}(1-w_x) + v_{110}w_x \\
        c_{01} &= v_{001}(1-w_x) + v_{101}w_x \\
        c_{11} &= v_{011}(1-w_x) + v_{111}w_x
        \end{aligned}
        $$
        [S14, S24, unofficial]
    *   **Stage 2 (Y-axis):** Interpolate the results from Stage 1 along the y-axis [S21, book].
        $$
        \begin{aligned}
        c_0 &= c_{00}(1-w_y) + c_{10}w_y \\
        c_1 &= c_{01}(1-w_y) + c_{11}w_y
        \end{aligned}
        $$
        [S14, S24, unofficial]
    *   **Stage 3 (Z-axis):** Interpolate the results from Stage 2 along the z-axis to get the final value [S21, book].
        $$ V(\mathbf{p}) = c_0(1-w_z) + c_1w_z $$
        [S14, S24, unofficial]

**Formula:**
The expanded form of the trilinear interpolant is a weighted sum of the eight corner values:
$$
\begin{aligned}
V(\mathbf{p}) = & \ v_{000}(1-w_x)(1-w_y)(1-w_z) + v_{100}w_x(1-w_y)(1-w_z) \\
+ & \ v_{010}(1-w_x)w_y(1-w_z) + v_{110}w_x w_y (1-w_z) \\
+ & \ v_{001}(1-w_x)(1-w_y)w_z + v_{101}w_x(1-w_y)w_z \\
+ & \ v_{011}(1-w_x)w_y w_z + v_{111}w_x w_y w_z
\end{aligned}
$$
[S11][S16, unofficial]

Alternatively, using the polynomial basis form [S4]:
$$ T(x,y,z) = axz + bxy + cyz + dxz + ex + fyz + gz + h $$
where coefficients $a, \dots, h$ are linear combinations of the eight vertex values $T_{ijk}$ [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolation(volume, dims, point, shift_centers=True):
    """
    volume: 3D array of shape (Dz, Dy, Dx) or flat list of size Dz*Dy*Dx
    dims: tuple (Dz, Dy, Dx)
    point: tuple (x, y, z) in voxel coordinates
    shift_centers: bool, if True, applies -0.5 offset assuming data is at voxel centers
    """
    # 1. Coordinate offset (data-dependent)
    x, y, z = point
    if shift_centers:
        x -= 0.5
        y -= 0.5
        z -= 0.5
        
    # 2. Calculate integer indices using floor
    x0 = math.floor(x)
    y0 = math.floor(y)
    z0 = math.floor(z)
    
    # 3. Clamp indices to valid range [0, dim-1]
    x0 = max(0, min(x0, dims[2] - 1))
    y0 = max(0, min(y0, dims[1] - 1))
    z0 = max(0, min(z0, dims[0] - 1))
    
    x1 = min(x0 + 1, dims[2] - 1)
    y1 = min(y0 + 1, dims[1] - 1)
    z1 = min(z0 + 1, dims[0] - 1)
    
    # 4. Calculate fractional weights
    wx = x - x0
    wy = y - y0
    wz = z - z0
    
    # 5. Fetch 8 corner values (assuming 3D array indexing [z, y, x])
    v000 = volume[z0][y0][x0]
    v100 = volume[z0][y0][x1]
    v010 = volume[z0][y1][x0]
    v110 = volume[z0][y1][x1]
    v001 = volume[z1][y0][x0]
    v101 = volume[z1][y0][x1]
    v011 = volume[z1][y1][x0]
    v111 = volume[z1][y1][x1]
    
    # 6. Interpolate along X
    c00 = v000 * (1.0 - wx) + v100 * wx
    c10 = v010 * (1.0 - wx) + v110 * wx
    c01 = v001 * (1.0 - wx) + v101 * wx
    c11 = v011 * (1.0 - wx) + v111 * wx
    
    # 7. Interpolate along Y
    c0 = c00 * (1.0 - wy) + c10 * wy
    c1 = c01 * (1.0 - wy) + c11 * wy
    
    # 8. Interpolate along Z
    result = c0 * (1.0 - wz) + c1 * wz
    
    return result
```
[S3, S14, unofficial]

**Edge Cases and Pitfalls:**
*   **Voxel Center Alignment:** Without the $-0.5$ offset (if data is stored at centers), a sample at the exact center of a voxel will average its 8 neighbors instead of returning the voxel's value [S1, S13, unofficial].
*   **Boundary Conditions:** Queries outside the volume bounds must be handled, typically by clamping or returning a default value (e.g., 0) [S17, unofficial].
*   **Discontinuous Derivatives:** The first derivative is discontinuous at cell boundaries, which can cause visible banding artifacts in regions of rapid intensity change [S9, unofficial][S21, book].
*   **Cache Coherence:** Naive access patterns to the 8 neighbors may suffer from poor cache coherence if the volume is large and not tiled appropriately [S13, unofficial].

## Subtopics

### [Plenoxels Interpolation Methods](935-plenoxels-interpolation-methods.md)
Uses trilinear interpolation to define a continuous plenoptic function in sparse voxel grids, critical for stable gradient-based optimization in radiance fields.

### [Multi-Texture Trilinear Estimation](1164-multi-texture-trilinear-estimation.md)
Implements trilinear interpolation via a stack of 2D textures (two bilinear + one linear) to visualize rectilinear grid data.

### [Semi-Analytical Volume Rendering with Trilinear Interpolation](1312-semi-analytical-volume-rendering-with-trilinear-interpolatio.md)
Replaces uniform sampling with analytical extrema determination along rays to eliminate isosurface artifacts in hexahedral cells.

### [Trilinear Interpolation for X-ray Attenuation Approximation](10000-trilinear-interpolation-for-x-ray-attenuation-approximation.md)
Approximates line integrals for CBCT reconstruction using trilinear interpolation and rectangular rule, trading precision for speed and regularization.

### [Radial Basis Function Interpolation](16091-radial-basis-function-interpolation.md)
Handles non-uniform scattered data, contrasting with trilinear's grid dependency, but at higher computational cost.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample, requiring exactly 8 memory fetches and 7 linear interpolations (24 multiplications, 16 additions in naive form, reducible) [S11][S21, book].
*   **Memory Complexity:** $O(1)$ auxiliary space per query [G]. The volume data itself is $O(N^3)$ [S11].
*   **Performance:** Approximately 5 times slower than nearest-neighbor interpolation due to the additional arithmetic and memory accesses [S1, S22, unofficial]. It requires fewer computations than cubic interpolation, which uses a 4×4×4 neighborhood of 64 voxels [S10, unofficial].
*   **Strengths:** Simple to implement, hardware-accelerated in most GPUs (e.g., `texture3D` with `GL_LINEAR`), provides a good balance between quality and speed [S9, S18, S22, unofficial].
*   **Limitations:** Introduces blurring/bias compared to higher-order methods; discontinuous derivatives cause banding; suffers from aliasing if undersampled [S8, S9, S12, unofficial].
*   **When to Use:** Standard volume rendering where performance is critical and high-frequency detail is not the primary focus; fluid simulation; general-purpose visualization [S22, S27, unofficial].
*   **When Not to Use:** When higher visual quality is required and computational cost is acceptable, higher-order methods like cubic interpolation may be preferred [S10, unofficial].

## Background
Trilinear interpolation is the 3D extension of bilinear interpolation, widely used in computer graphics for texture mapping and volume rendering [S22, unofficial]. It was formalized in the context of volume visualization as a standard reconstruction filter to mitigate the artifacts of zero-order (nearest-neighbor) sampling [S9, unofficial][S21, book]. It is considered the de facto norm for volume visualization of MRI data and fiber tractography [S27, unofficial]. The method is equivalent to convolving the discrete data with a triangular pulse reconstruction kernel in each dimension [S12, unofficial][S26].

## Sources
[S1] Volume Rendering Based On 3D Voxel Grids, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html, fetched 2026-10-24 (unofficial)
[S2] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S3] 医疗影像开发实战:如何用光线投射算法快速生成DRR图像(附Python代码), https://un.csdn.net/98nhkcg5t04h, fetched 2026-10-26 (unofficial)
[S4] (No) More Marching Cubes, https://doi.org/10.2312/vg/vg07/081-090, fetched 2026-10-26
[S5] Volume Raycasting mit OpenCL, https://arxiv.org/abs/1609.01317v1, fetched 2026-10-26 (unofficial)
[S6] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S7] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S8] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S9] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S10] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S11] Ray Casting Architectures for Volume Visualization, https://vcg.seas.harvard.edu/publications/19990101-ray-casting-architetures-for-volume-visualization/paper, fetched 2026-10-27
[S12] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S13] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S14] Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, https://github.com/Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, fetched 2026-10-27 (unofficial)
[S15] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S16] ank1001/DualMarchingCubes, https://github.com/ank1001/DualMarchingCubes, fetched 2026-10-27 (unofficial)
[S17] ncotta/VolumeRendering, https://github.com/ncotta/VolumeRendering, fetched 2026-10-27 (unofficial)
[S18] PDF Volume Rendering - Isenberg, https://tobias.isenberg.cc/graphics/uploads/Class/07-volume-rendering.pdf, fetched 2026-10-28 (unofficial)
[S19] PDF Direct Volume Rendering, https://www.cs.unh.edu/~cs880/lectureNotes/DVR.pdf, fetched 2026-10-28 (unofficial)
[S20] Volume Rendering, Maximum Intensity Projection and ..., https://ryanrossi.com/sv3.php, fetched 2026-10-28 (unofficial)
[S21] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S22] Trilinear Interpolation, https://www.scratchapixel.com/lessons/mathematics-physics-for-computer-graphics/interpolation//trilinear-interpolation.html, fetched 2026-10-29 (unofficial)
[S23] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29
[S24] Total Internal Reflection, https://avishek.net/2022/12/05/pytorch-guide-plenoxels-nerf-part-2.html, fetched 2026-10-29 (unofficial)
[S25] renderers – diffdrr, https://vivekg.dev/DiffDRR/api/renderers.html, fetched 2026-10-29
[S26] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
[S27] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
