# 3D Trilinear Interpolation

Also called: Trilinear Sampling, Trilinear Filtering, Trilinear Interpolant, Interpolação trilinear, 3D Linear Interpolation, Trilinear approximation, Trilinear Volume Sampling, Voxel Trilinear Interpolation, Linear Interpolation (Trilinear), Trivariate Trilinear Interpolation, Trilinear Interpolation for Resampling

## Overview
3D Trilinear Interpolation estimates the value of a scalar field at an arbitrary point within a 3D grid by computing a weighted average of the values at the eight corners of the enclosing voxel cell [S1, S2][S3, unofficial]. It solves the problem of reconstructing a continuous field from discrete grid samples, serving as the standard reconstruction filter for volume rendering and resampling [S3, unofficial][S7]. Unlike nearest-neighbor sampling, which produces blocky artifacts, trilinear interpolation provides $C^0$ continuity (continuous values) but discontinuous first derivatives [S15, unofficial]. It is computationally cheaper than higher-order methods like tricubic interpolation, which uses 64 neighbors [S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $P = (x, y, z)$ in continuous space; a 3D grid of values $V$ defined on integer coordinates $(i, j, k)$ with dimensions $W \times H \times D$ [S23].
*   **Output:** A single interpolated scalar value $V(P)$.

**Data Structures:**
The grid $V$ is typically stored in row-major order in a 1D array or as a 3D texture [G]. For a grid with dimensions $W, H, D$ (width, height, depth), the linear index for integer coordinates $(i, j, k)$ is:
$$ \text{index}(i, j, k) = k \cdot (W \cdot H) + j \cdot W + i $$
where $0 \le i < W$, $0 \le j < H$, and $0 \le k < D$ [S20, unofficial].

**Steps:**
1.  **Identify the enclosing voxel:** Determine the integer coordinates of the corner with the smallest indices $(x_0, y_0, z_0)$ that bounds the query point $P$ [S28, unofficial]. This is done by taking the floor of the coordinates:
    $$ x_0 = \lfloor x \rfloor, \quad y_0 = \lfloor y \rfloor, \quad z_0 = \lfloor z \rfloor $$
    The opposite corner is $(x_1, y_1, z_1)$, which for a uniform unit grid corresponds to $(x_0 + 1, y_0 + 1, z_0 + 1)$ [S30, S37, unofficial].
2.  **Compute fractional offsets:** Calculate the relative position of $P$ within the voxel [S11, unofficial]. For uniform grids with unit spacing, these are simply the fractional parts of the coordinates:
    $$ u = x - x_0, \quad v = y - y_0, \quad w = z - z_0 $$
    where $u, v, w \in [0, 1)$ [S7, S23]. For non-unit spacing $\Delta x, \Delta y, \Delta z$, the normalized distances are:
    $$ u = \frac{x - x_0}{x_1 - x_0}, \quad v = \frac{y - y_0}{y_1 - y_0}, \quad w = \frac{z - z_0}{z_1 - z_0} $$
    [S23][S37, unofficial].
3.  **Fetch corner values:** Retrieve the values $V_{ijk}$ for all eight corners $(i, j, k) \in \{0, 1\}^3$ from the grid. Let $V_{000} = V(x_0, y_0, z_0)$, $V_{100} = V(x_1, y_0, z_0)$, etc., up to $V_{111} = V(x_1, y_1, z_1)$ [S23][S37, unofficial].
4.  **Interpolate:** Compute the weighted sum [S12, unofficial]. The value is the tensor product of three linear interpolations [S38, book]. The efficient implementation uses 7 multiplications and 7 additions [S9, S32, unofficial]:
    $$
    \begin{aligned}
    V_{xy0} &= (1-u)(1-v)V_{000} + (1-u)vV_{010} + u(1-v)V_{100} + uvV_{110} \\
    V_{xy1} &= (1-u)(1-v)V_{001} + (1-u)vV_{011} + u(1-v)V_{101} + uvV_{111} \\
    V(P) &= (1-w)V_{xy0} + wV_{xy1}
    \end{aligned}
    $$
    Alternatively, using the explicit polynomial form [S23, S43]:
    $$ V(P) = \sum_{i=0}^{1} \sum_{j=0}^{1} \sum_{k=0}^{1} V_{ijk} \cdot (1-u)^{1-i} u^i \cdot (1-v)^{1-j} v^j \cdot (1-w)^{1-k} w^k $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(grid, x, y, z, width, height, depth):
    # 1. Boundary check: valid base indices are 0 to dim-2
    if x < 0 or x >= width - 1 or y < 0 or y >= height - 1 or z < 0 or z >= depth - 1:
        return 0.0  # [G] Return 0 for out-of-bounds coordinates [S19, S20, unofficial]

    # 2. Integer base coordinates (use floor, not truncation, to handle negatives correctly)
    x0 = math.floor(x)
    y0 = math.floor(y)
    z0 = math.floor(z)
    
    # 3. Fractional offsets (u, v, w)
    u = x - x0
    v = y - y0
    w = z - z0
    
    # 4. Fetch 8 corner values
    def get_val(ix, iy, iz):
        idx = iz * (width * height) + iy * width + ix
        return grid[idx]

    v000 = get_val(x0, y0, z0)
    v100 = get_val(x0 + 1, y0, z0)
    v010 = get_val(x0, y0 + 1, z0)
    v110 = get_val(x0 + 1, y0 + 1, z0)
    v001 = get_val(x0, y0, z0 + 1)
    v101 = get_val(x0 + 1, y0, z0 + 1)
    v011 = get_val(x0, y0 + 1, z0 + 1)
    v111 = get_val(x0 + 1, y0 + 1, z0 + 1)

    # 5. Interpolate along X
    v00 = v000 * (1 - u) + v100 * u
    v01 = v010 * (1 - u) + v110 * u
    v10 = v001 * (1 - u) + v101 * u
    v11 = v011 * (1 - u) + v111 * u

    # 6. Interpolate along Y
    v0 = v00 * (1 - v) + v01 * v
    v1 = v10 * (1 - v) + v11 * v

    # 7. Interpolate along Z
    result = v0 * (1 - w) + v1 * w
    
    return result
```

**Parameters:**
*   **Grid Dimensions:** $W, H, D$. Typical values depend on the dataset (e.g., $128^3$ for medical CT scans [S10, unofficial]).
*   **Interpolation Mode:** Often controlled by a flag (e.g., `INTER_MODE=1` enables trilinear, `0` falls back to nearest neighbor) [S11, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** If the query point lies outside the grid bounds, the behavior is undefined by the core method [G]. Common implementations return 0 for out-of-bounds coordinates [S19, S20, unofficial].
*   **Precision:** For fixed-point arithmetic, fractional offsets may be scaled (e.g., by 128) to avoid floating-point operations, but this reduces precision [S30, unofficial].
*   **Continuity:** The derivative is discontinuous at voxel boundaries. This can cause artifacts in gradient-based optimization or isosurface extraction [S15, unofficial].

## Subtopics

### [Trilinear Interpolation (Compressed/Linked)](2629-trilinear-interpolation-compressed-linked.md)
Performs trilinear interpolation on a compressed sparse grid using a links array to map voxel indices to compressed value indices. It retains the regular 8-corner neighborhood structure but adds a link lookup step. Compared to nearest neighbor, it provides sharper renderings for multidimensional transfer functions.

### [Trilinear Gradient Interpolation](3470-trilinear-gradient-interpolation.md)
Computes the exact analytical gradient of the trilinear interpolation function with respect to input data values. It enables backpropagation of loss gradients through differentiable volume rendering pipelines (e.g., in Sparse Voxel Octrees) without recomputing forward logic. Unlike finite differences, it ensures smooth gradients and avoids boundary artifacts.

### [Cubic Volume Interpolation](4278-cubic-volume-interpolation.md)
Extends 3D trilinear interpolation by replacing linear mixture weights with cubic polynomial weights for each spatial axis. It uses cubic mixture weights to determine texture sampling coordinates and interpolation factors.

### [Quantile Interpolation for Uncertain Data](5008-quantile-interpolation-for-uncertain-data.md)
Interpolates nonparametric probability distributions (PDFs) represented as histograms or KDEs by linearly interpolating quantile widths. It applies trilinear logic to quantile intervals rather than scalar values, preserving statistical properties like modality and variance in Direct Volume Rendering with linear complexity relative to the number of quantiles.

### [Analytic Derivative of Tri-linear Interpolation](6919-analytic-derivative-of-tri-linear-interpolation.md)
Computes the exact partial derivatives of a tri-linearly interpolated grid function with respect to the sample location. It is used for gradient-based optimization in neural implicit representations (e.g., NeRF variants) by solving for polynomial coefficients within a single voxel, providing exact derivatives unlike numerical differentiation.

### [Multivariate Functional Approximation](8173-multivariate-functional-approximation.md)
Models 3D scalar fields using B-splines over micro-blocks. It provides $C^1$ continuity across partition boundaries, reducing Mach ringing artifacts compared to the $C^0$ continuity of trilinear interpolation, without requiring ghost voxels.

### [Ghost Cell Stitching for Node-Centered AMR](8949-ghost-cell-stitching-for-node-centered-amr.md)
Handles Adaptive Mesh Refinement (AMR) data by marking coarse cells refined at lower levels as "ghost" cells. This preserves the structured grid layout, enabling proper trilinear interpolation at patch boundaries and hanging nodes without converting to unstructured grids.

### [Smoothstep Trilinear Interpolation](9344-smoothstep-trilinear-interpolation.md)
Achieves $C^1$-smooth interpolation in multiresolution hash encodings by applying a smoothstep function to standard trilinear weights. It eliminates derivative discontinuities at grid boundaries that cause artifacts in neural rendering, with negligible computational overhead.

### [Barycentric Interpolation](9603-barycentric-interpolation.md)
Interpolates feature vectors at the vertices of a simplex cell using barycentric coordinates derived from sorted, skewed coordinates. It serves as an efficient alternative to $n$-linear interpolation for simplex-based structures, avoiding kernel summation overhead.

### [Semi-Lagrangian Fluid Advection](12285-semi-lagrangian-fluid-advection.md)
Updates physical quantities on a fixed Eulerian grid by back-tracing from the current grid center to the previous time step using the velocity field, then interpolating the value using trilinear interpolation.

### [Multilinear Interpolation](16111-multilinear-interpolation.md)
Generalizes trilinear interpolation to $n$ dimensions, estimating values within an $n$-dimensional hypercube defined by $2^n$ grid points. It suffers from exponential complexity growth with dimensionality.

### [Trilinear Interpolation via Interleaved Fetches](19989-trilinear-interpolation-via-interleaved-fetches.md)
Optimizes 3D trilinear interpolation on volume data stored in 2D texture arrays by interleaving texture fetches. It reduces redundant sampling by reusing intermediate results along the X-axis before proceeding to Y and Z, minimizing memory bandwidth usage in GPU contexts.

### [Triquadratic Reconstruction with Analytic Derivatives](24222-triquadratic-reconstruction-with-analytic-derivatives.md)
Reconstructs a $C^1$ continuous function and its analytic partial derivatives using exactly eight trilinear texture samples. It improves image quality over standard trilinear interpolation by providing higher-order continuity and consistent gradients, requiring only one additional fetch compared to central differencing.

### Grid Querying with Interpolation
Queries volume density and color from feature grids along camera rays using interpolation operators [S26, unofficial]. To reduce computational burden, it replaces full trilinear interpolation with linear or bilinear interpolation of vector/matrix factors [S45].

### Majorant Fix for Interpolation
Adjusts the stored maximum density value in each leaf node of a density grid tree to account for interpolation artifacts [S46, unofficial]. When interpolating near leaf boundaries, the stencil may sample neighboring leaves with higher values, causing the leaf's stored max to be an underestimate [S46, unofficial]. The method iterates over all leaves, computes the interpolation Area of Effect (AoE) bounding box (expanding by the stencil order, which is 1 for trilinear), checks 3x3x3 neighbor offsets, and updates the leaf's max to ensure it is a valid upper bound for any interpolated value within the leaf [S46, unofficial]. It only updates leaf nodes [S46, unofficial].

### ID-Based Interpolation
Uses ID values at each vertex to perform interpolation, compared against standard trilinear interpolation of scalar values [S47, unofficial]. The accuracy is measured by the average relative error $A_{avg} = (\sum E_i / n) \times 100$, where $n=8$ for a cubical voxel [S47, unofficial].

### 1D Trilinear Interpolation
Interpolates a voxel value at a non-integer z-position by linearly interpolating between the two nearest integer z-slices [S48, unofficial]. It calculates $z_1 = \lfloor z \rfloor$ and $z_2 = \lceil z \rceil$, fetches $V_1$ and $V_2$, and returns $V_1 + (V_2 - V_1) \times \frac{z - z_1}{z_2 - z_1}$ [S48, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample [G]. It requires exactly 8 memory fetches and 7 multiplications plus 7 additions [S9, S32, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space [G]. The grid storage is $O(W \cdot H \cdot D)$ [S20, unofficial].
*   **Measured Performance:** On standard PC hardware, trilinear interpolation is significantly faster than tricubic interpolation, which requires 64 samples and more complex calculations [S6, S14, unofficial]. Rendering rectilinear grids with trilinear interpolation is faster than curvilinear grids, where precalculation of coefficients can take ~110 seconds [S2].
*   **Scaling:** Performance scales linearly with the number of samples (e.g., ray length). It is suitable for real-time rendering due to its low computational cost [S15, unofficial].
*   **Strengths:** Simple to implement, computationally efficient, provides smoother results than nearest-neighbor, and is the standard for many volume rendering pipelines [S3, S14, unofficial].
*   **Limitations:** Produces $C^0$ continuous functions with discontinuous derivatives, which can cause artifacts in gradient-based optimization or high-quality isosurface extraction [S15, unofficial]. It can introduce "3D crosses" or diamond artifacts at large magnification factors [S14, unofficial].
*   **When to use:** Standard volume rendering, resampling, and fluid simulation where performance is critical and high-order smoothness is not required [S3, S14, unofficial].
*   **When not to use:** Applications requiring $C^1$ continuity (e.g., smooth shading in neural rendering) or high-fidelity reconstruction where artifacts from linear approximation are unacceptable [S15, unofficial].

## Background
Trilinear interpolation is a piecewise interpolation function applied to regular, rectilinear, and curvilinear data sets to reconstruct in-between values within a cell defined by eight grid points [S1, S2]. It is the most common filter kernel for structured rectilinear data [S21, unofficial]. The method assumes the underlying function varies linearly along directions parallel to the major axes [S33, unofficial]. It is widely used in direct volume rendering (DVR) as the standard reconstruction filter [S3, S27, unofficial]. Historical implementations include precalculating trilinear coefficients for curvilinear volumes, which took approximately 110 seconds in early experiments [S2]. It is also used in medical image registration to update joint histograms via partial volume distribution interpolation [S8, unofficial].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Direct volume rendering of curvilinear volumes, https://doi.org/10.1145/99308.99318, fetched 2026-10-28
[S3] Direct Volume Rendering Techniques, https://www.scribd.com/presentation/380929057/10-raycasting, fetched 2026-10-25 (unofficial)
[S4] Direct Volume Rendering (DVR): Ray-casting | PPT, https://pt.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-25 (unofficial)
[S5] Direct Volume Rendering (DVR): Ray-casting | PPT - SlideShare, https://www.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-26 (unofficial)
[S6] GPU-based Compressive Volume Rendering, https://doi.org/10.11575/prism/5366, fetched 2026-10-26 (unofficial)
[S7] High-quality rendering of smooth isosurfaces, https://doi.org/10.1002/(sici)1099-1778(199904/06)10:2<79::aid-vis197>3.0.co;2-g, fetched 2026-10-26
[S8] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
[S9] Antara: An Interactive 3D Volume Rendering and Visualization Framework, https://arxiv.org/abs/1812.04233v1, fetched 2026-10-26 (unofficial)
[S10] kkhese/Volume-Rendering, https://github.com/kkhese/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S11] CSE-333-Computer-Graphics-2020/VolumeRayCasting, https://github.com/CSE-333-Computer-Graphics-2020/VolumeRayCasting, fetched 2026-10-26 (unofficial)
[S12] Efficient Encoding of Graphics Primitives with Simplex-based Structures, https://doi.org/10.48550/arxiv.2311.15439, fetched 2026-10-26 (unofficial)
[S13] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S14] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S15] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S16] jwbuurlage/TPT, https://github.com/jwbuurlage/TPT, fetched 2026-10-26 (unofficial)
[S17] Interactive Volume Visualization via Multi-Resolution Hash Encoding ..., https://arxiv.org/abs/2207.11620, fetched 2026-10-26
[S18] swr06/VolumetricDisplay, https://github.com/swr06/VolumetricDisplay, fetched 2026-10-26 (unofficial)
[S19] faviasono/raycastingrendering, https://github.com/faviasono/raycastingrendering, fetched 2026-10-26 (unofficial)
[S20] lamdao/sdvr, https://github.com/lamdao/sdvr, fetched 2026-10-26 (unofficial)
[S21] CPU volume rendering of adaptive mesh refinement data, https://www.researchgate.net/publication/321321949_CPU_volume_rendering_of_adaptive_mesh_refinement_data, fetched 2026-10-26 (unofficial)
[S22] arigo/CascatedVoxelConeTracing, https://github.com/arigo/CascatedVoxelConeTracing, fetched 2026-10-26 (unofficial)
[S23] trilinear interpolation, https://grokipedia.com/page/Trilinear_interpolation, fetched 2026-10-26
[S24] [PDF] Ray Casting Based Volume Rendering of Medical Images, https://ansne.du.ac.ir/article_198_0bab262270f7a40e3ac17e01ea3d912b.pdf, fetched 2026-10-26 (unofficial)
[S25] szat/Jax-Volumetric-Renderer, https://github.com/szat/Jax-Volumetric-Renderer, fetched 2026-10-27 (unofficial)
[S26] PDF Production Volume Rendering - Clemson University, https://jtessen.people.clemson.edu/reports/papers_files/ProdVolRender.pdf, fetched 2026-10-27 (unofficial)
[S27] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S28] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
[S29] Volume Rendering Volume Rendering, https://docslib.org/doc/1400821/volume-rendering, fetched 2026-10-28 (unofficial)
[S30] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
[S31] HiroSakuraba/destructible-voxel-engine, https://github.com/HiroSakuraba/destructible-voxel-engine, fetched 2026-10-28 (unofficial)
[S32] PDF Direct Volume Rendering, https://www.cs.unh.edu/~cs880/lectureNotes/DVR.pdf, fetched 2026-10-28 (unofficial)
[S33] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S34] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S35] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S36] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S37] GitHub - yuehaowang/volume_renderer: CUDA-based interactive volume ..., https://github.com/yuehaowang/volume_renderer, fetched 2026-10-29 (unofficial)
[S38] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S39] Implementation of Importance-Driven Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2005/Thurner-2005-IVR/Thurner-2005-IVR-paper.pdf, fetched 2026-10-29 (unofficial)
[S40] VOLUME RENDERING Application by Thomas Lidy, https://www.cg.tuwien.ac.at/courses/Visualisierung/2001-2002/Ergebnisse/Beispiel1/LidyT/description.html, fetched 2026-10-29
[S41] 3D Texture Only interpolates on Y-Axis, https://gamedev.stackexchange.com/questions/166205, fetched 2026-10-29 (unofficial)
[S42] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
[S43] New metric for evaluating the accuracy of marching isosurfacing algorithms, https://doi.org/10.1145/2638404.2638484, fetched 2026-11-05
[S44] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
[S45] Balanced Spherical Grid for Egocentric View Synthesis, https://doi.org/10.1109/cvpr52729.2023.01592, fetched 2026-10-29
[S46] Shibodd/volume_path_tracer, https://github.com/Shibodd/volume_path_tracer, fetched 2026-10-26 (unofficial)
[S47] Segmentation Assisted Object Distinction for Direct Volume Rendering, https://doi.org/10.22044/jadm.2019.7207.1854, fetched 2026-10-29 (unofficial)
[S48] joshcodd/volume-rendering, https://github.com/joshcodd/volume-rendering, fetched 2026-10-26 (unofficial)
