# Trilinear Interpolation

Also called: 3D Linear Interpolation, First-Order Interpolation, Interpolação trilinear, Linear Interpolation (Trilinear), Trilinear Interpolant, Trilinear Sampling, Voxel Trilinear Interpolation

## Overview
Trilinear interpolation estimates the scalar value at an arbitrary point within a 3D voxel grid by computing a weighted average of the values at the eight surrounding voxel corners [S1, unofficial][S11][S16, unofficial]. It solves the problem of discretization artifacts (such as the "staircase" effect) inherent in nearest-neighbor sampling by providing a continuous, first-order reconstruction of the underlying scalar field [S9, unofficial][S21, book]. It sets itself apart from its sibling [Bilinear Interpolation](858-bilinear-interpolation.md) by extending the separable linear reconstruction into the third dimension, and from [Fast tri-cubic interpolation](848-fast-tri-cubic-interpolation.md) by using a smaller support (8 voxels vs. 64) and lower computational cost, albeit with discontinuous derivatives at cell boundaries [S9, S10, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{p} = (x, y, z)$ in continuous space; a 3D volume grid $V$ of dimensions $D_x \times D_y \times D_z$ containing scalar values $V_{ijk}$ at integer indices $(i, j, k)$ [S15, unofficial].
*   **Output:** A single interpolated scalar value $V(\mathbf{p})$.

**Data Structures:**
The volume is typically stored as a 1D array or 3D array with row-major or column-major ordering. For a query, the algorithm accesses the 8 corner values of the voxel containing $\mathbf{p}$ [S18, unofficial].
*   **Corner Indices:** Let $i_0 = \lfloor x \rfloor, j_0 = \lfloor y \rfloor, k_0 = \lfloor z \rfloor$ [S16, unofficial]. The 8 neighbors are at indices $(i_0+\delta_i, j_0+\delta_j, k_0+\delta_k)$ where $\delta_i, \delta_j, \delta_k \in \{0, 1\}$ [S11].
*   **Weights:** The fractional offsets $w_x = x - i_0$, $w_y = y - j_0$, $w_z = z - k_0$ define the interpolation factors in $[0, 1]$ [S22, unofficial]. The complementary weights are $1-w_x, 1-w_y, 1-w_z$ [S11].

**Numbered Steps:**
1.  **Coordinate Mapping:** Convert the query point $\mathbf{p}$ from world/object space to voxel grid coordinates [S15, unofficial]. If the grid bounds are $[B_{min}, B_{max}]$ and resolution is $R$, compute $p_{vox} = (\mathbf{p} - B_{min}) \cdot \frac{R}{B_{max} - B_{min}}$ [S1, unofficial].
2.  **Voxel Center Alignment (Offset):** To ensure that a sample point exactly at the center of a voxel returns that voxel's value (rather than averaging neighbors), shift the coordinate by $-0.5$ [S1, S13, unofficial].
    $$ p_{lattice} = p_{vox} - 0.5 $$
    [G] *Note: This offset assumes the stored voxel value represents the density at the voxel center. If the value represents the corner, this offset is not applied.*
3.  **Index Calculation:** Compute the integer indices of the lower-left-rear corner of the containing voxel:
    $$ i_0 = \lfloor p_{lattice, x} \rfloor, \quad j_0 = \lfloor p_{lattice, y} \rfloor, \quad k_0 = \lfloor p_{lattice, z} \rfloor $$
4.  **Boundary Clamping:** Clamp indices to prevent out-of-bounds access [S16, unofficial]. If $i_0 \ge D_x - 1$, set $i_0 = D_x - 2$ (and similarly for $j, k$). This ensures the upper neighbor index $i_1 = i_0 + 1$ is valid [S14, S16, S22, unofficial].
5.  **Weight Calculation:** Compute the fractional distances (weights) within the voxel:
    $$ w_x = p_{lattice, x} - i_0, \quad w_y = p_{lattice, y} - j_0, \quad w_z = p_{lattice, z} - k_0 $$
    These values are in $[0, 1]$.
6.  **Voxel Fetch:** Retrieve the 8 scalar values from the grid:
    $$
    \begin{aligned}
    v_{000} &= V(i_0, j_0, k_0) & v_{100} &= V(i_0+1, j_0, k_0) \\
    v_{010} &= V(i_0, j_0+1, k_0) & v_{110} &= V(i_0+1, j_0+1, k_0) \\
    v_{001} &= V(i_0, j_0, k_0+1) & v_{101} &= V(i_0+1, j_0, k_0+1) \\
    v_{011} &= V(i_0, j_0+1, k_0+1) & v_{111} &= V(i_0+1, j_0+1, k_0+1)
    \end{aligned}
    $$
7.  **Interpolation:** Perform three stages of linear interpolation [S9, unofficial].
    *   **Stage 1 (X-axis):** Interpolate along the x-axis for the four y-z pairs:
        $$
        \begin{aligned}
        c_{00} &= v_{000}(1-w_x) + v_{100}w_x \\
        c_{01} &= v_{001}(1-w_x) + v_{101}w_x \\
        c_{10} &= v_{010}(1-w_x) + v_{110}w_x \\
        c_{11} &= v_{011}(1-w_x) + v_{111}w_x
        \end{aligned}
        $$
    *   **Stage 2 (Y-axis):** Interpolate the results from Stage 1 along the y-axis:
        $$
        \begin{aligned}
        c_0 &= c_{00}(1-w_y) + c_{10}w_y \\
        c_1 &= c_{01}(1-w_y) + c_{11}w_y
        \end{aligned}
        $$
    *   **Stage 3 (Z-axis):** Interpolate the results from Stage 2 along the z-axis:
        $$ V(\mathbf{p}) = c_0(1-w_z) + c_1w_z $$

**Formulas:**
The expanded form of the trilinear interpolant is a weighted sum of the 8 corners:
$$
\begin{aligned}
V(\mathbf{p}) = & \ v_{000}(1-w_x)(1-w_y)(1-w_z) + v_{100}w_x(1-w_y)(1-w_z) \\
+ & \ v_{010}(1-w_x)w_y(1-w_z) + v_{110}w_x w_y (1-w_z) \\
+ & \ v_{001}(1-w_x)(1-w_y)w_z + v_{101}w_x(1-w_y)w_z \\
+ & \ v_{011}(1-w_x)w_y w_z + v_{111}w_x w_y w_z
\end{aligned}
$$
[S1, unofficial][S11][S16, unofficial]

**Parameters:**
*   **Sampling Distance:** In ray casting, the step size along the ray determines the frequency of interpolation queries. A typical value is 0.1 times the voxel size or fixed pixel spacing [S20, unofficial].
*   **Voxel Shift:** The offset applied to align voxel centers. Default is 0.5 [S25].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** If the query point lies exactly on the upper boundary of the grid ($x = D_x$), the index $i_0+1$ would be out of bounds. Clamping $i_0$ to $D_x-2$ ensures the query uses the last two voxels [S22, unofficial].
*   **Zero-Width Voxels:** If the grid has non-uniform spacing, the denominator in weight calculation $(x_1 - x_0)$ could be zero. [S16, unofficial].
*   **Out-of-Bounds:** If the ray starts outside the volume, indices may be negative. Return 0 or handle via clamping [S17, unofficial].
*   **Derivative Discontinuities:** Trilinear interpolation has discontinuous first derivatives at cell boundaries, which can cause visible banding artifacts when visual quantities change rapidly [S9, unofficial][S21, book].
*   **Aliasing:** At high magnification, trilinear interpolation can produce "diamond" or "cross" artifacts due to its kernel shape [S10, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(volume, dims, p, shift=0.5):
    """
    volume: 3D array of shape (Dz, Dy, Dx)
    dims: tuple (Dx, Dy, Dz)
    p: tuple (x, y, z) in voxel coordinates
    shift: float, offset applied to align voxel centers (default 0.5)
    """
    # 1. Apply coordinate shift if voxel centers are at integer indices
    p_adj = (p[0] - shift, p[1] - shift, p[2] - shift)
    
    # 2. Calculate integer indices using floor (handles negative coordinates correctly)
    i0 = math.floor(p_adj[0])
    j0 = math.floor(p_adj[1])
    k0 = math.floor(p_adj[2])
    
    # 3. Clamp indices to valid range [0, dim-2]
    i0 = max(0, min(i0, dims[0] - 2))
    j0 = max(0, min(j0, dims[1] - 2))
    k0 = max(0, min(k0, dims[2] - 2))
    
    # 4. Calculate fractional weights
    wx = p_adj[0] - i0
    wy = p_adj[1] - j0
    wz = p_adj[2] - k0
    
    # 5. Fetch 8 corner values
    # Note: volume is indexed as [z, y, x]
    v000 = volume[k0, j0, i0]
    v100 = volume[k0, j0, i0 + 1]
    v010 = volume[k0, j0 + 1, i0]
    v110 = volume[k0, j0 + 1, i0 + 1]
    v001 = volume[k0 + 1, j0, i0]
    v101 = volume[k0 + 1, j0, i0 + 1]
    v011 = volume[k0 + 1, j0 + 1, i0]
    v111 = volume[k0 + 1, j0 + 1, i0 + 1]
    
    # 6. Interpolate along X
    c00 = v000 * (1 - wx) + v100 * wx
    c01 = v001 * (1 - wx) + v101 * wx
    c10 = v010 * (1 - wx) + v110 * wx
    c11 = v011 * (1 - wx) + v111 * wx
    
    # 7. Interpolate along Y
    c0 = c00 * (1 - wy) + c10 * wy
    c1 = c01 * (1 - wy) + c11 * wy
    
    # 8. Interpolate along Z
    result = c0 * (1 - wz) + c1 * wz
    
    return result
```

## Subtopics

### [Plenoxels Interpolation Methods](935-plenoxels-interpolation-methods.md)
Plenoxels Interpolation Methods define a continuous plenoptic function throughout a sparse 3D voxel grid by trilinearly interpolating density and spherical harmonic (SH) coefficients stored at voxel centers. Unlike its sibling [Trilinear Interpolation](1531-trilinear-interpolation.md) which handles general rectilinear grids, this method specifically targets the optimization stability and effective resolution of radiance field representations. The primary advantage is that trilinear interpolation produces a continuous function approximation critical for stable gradient-based optimization, outperforming nearest-neighbor approaches even at lower resolutions.

### [Multi-Texture Trilinear Estimation](1164-multi-texture-trilinear-estimation.md)
Multi-Texture Trilinear Estimation is a slice-based volume rendering technique that reconstructs scalar values from a Piecewise Regular Interval (PRI) representation using trilinear interpolation, implemented via a stack of parallel quads textured with scalar information. It solves the problem of visualizing space data defined on a 3D rectilinear grid by substituting direct 3D texture sampling with a two-stage interpolation process (two bilinear and one linear interpolation) to improve image quality over basic 2D texture rendering while maintaining speed.

### [Semi-Analytical Volume Rendering with Trilinear Interpolation](1312-semi-analytical-volume-rendering-with-trilinear-interpolatio.md)
Semi-analytical volume rendering with trilinear interpolation is a direct volume ray casting technique for hexahedral cells that eliminates topological artifacts such as discontinuities and holes in isosurfaces by analytically determining optimal sampling points along the ray. It sets itself apart from standard trilinear interpolation [1531-trilinear-interpolation.md] by replacing uniform sampling with a piecewise-linear approximation over monotonic intervals defined by the analytical extrema of the reconstructed signal, ensuring no isovalue is missed.

### [Trilinear Interpolation for X-ray Attenuation Approximation](10000-trilinear-interpolation-for-x-ray-attenuation-approximation.md)
This method approximates the line integral of the Linear Attenuation Coefficient (LAC) along an X-ray beam using trilinear interpolation and the rectangular rule, serving as a differentiable forward model for sparse-view Cone-Beam CT (CBCT) reconstruction. It sets itself apart from exact geometric methods like Siddon's method by trading precise voxel intersection calculations for speed and a regularization effect where rendered pixels influence non-intersected voxels, thereby preventing overfitting in sparse-view scenarios.

### [Radial Basis Function Interpolation](16091-radial-basis-function-interpolation.md)
Radial Basis Function (RBF) interpolation is a method for approximating scalar fields from non-uniform, scattered 3D data points without requiring a structured grid. It solves the problem of visualizing or deforming space data where the underlying domain is irregular or sparse, enabling flexible surface reconstruction and deformation. Unlike grid-dependent trilinear methods, RBFs handle irregular domains effectively by using kernel-based weighting centered at each data site. However, this flexibility comes at the cost of higher computational expense, as exact interpolation requires solving dense linear systems.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** $O(1)$ per query point. It requires exactly 8 memory fetches and 23 arithmetic operations (multiplications/additions) [S11][S14, unofficial].
*   **Memory:** $O(1)$ auxiliary space. The volume data itself is $O(N^3)$ where $N$ is the grid dimension [G].

**Measured Performance:**
*   Trilinear interpolation is approximately 5 times slower than nearest-neighbor interpolation [S1, unofficial].
*   It is significantly faster than higher-order methods like tri-cubic interpolation, which require 64 samples and more complex calculations [S10, unofficial].
*   On moderate screen sizes, raycasting with trilinear interpolation is faster than splatting methods (e.g., 7x faster on the shockwave dataset) [S23].

**Strengths and Limitations:**
*   **Strengths:** Provides a good balance between visual quality and computational cost. It eliminates the blocky artifacts of nearest-neighbor sampling and is widely supported by hardware texture units [S18, unofficial]. It is the de facto norm for volume visualization of MRI data and fiber tractography [S27, unofficial].
*   **Limitations:** It introduces bias and reduces sharpness compared to higher-order methods [S8, unofficial]. Discontinuous derivatives at cell boundaries can cause banding artifacts [S9, unofficial][S21, book]. At high magnification, it can produce diamond-shaped artifacts [S10, unofficial]. It assumes a regular grid; non-uniform grids require explicit coordinate arrays [S17, unofficial].

**When to Use:**
*   Use when real-time performance is required and visual quality needs to be better than nearest-neighbor [S6, unofficial].
*   Use for general-purpose volume rendering where artifacts from discontinuous derivatives are acceptable [S20, unofficial].
*   Use in differentiable rendering pipelines (e.g., X-ray approximation) where speed and gradient continuity (despite derivative discontinuities in the kernel, the function is continuous) are prioritized [S25].

**When Not to Use:**
*   Do not use when high-frequency detail preservation is critical and higher-order filters (cubic, sinc) are available and performance permits.
*   Do not use if the grid is highly non-uniform without explicit coordinate handling, as simple index arithmetic will fail [S17, unofficial].

## Background
Trilinear interpolation is the 3D extension of bilinear interpolation and is a fundamental reconstruction filter in computer graphics. It was widely adopted in early volume rendering systems as the standard method for resampling voxel data during ray casting [S26]. It is equivalent to convolving the discrete volume data with a 3D triangular (tent) kernel [S12, unofficial]. The method is described in foundational texts on volume visualization and is implemented in major libraries such as OpenVDB [S1, unofficial]. It is commonly used in the "cell approach" to volume rendering, where values are estimated inside hexahedral cells [S7, unofficial].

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
