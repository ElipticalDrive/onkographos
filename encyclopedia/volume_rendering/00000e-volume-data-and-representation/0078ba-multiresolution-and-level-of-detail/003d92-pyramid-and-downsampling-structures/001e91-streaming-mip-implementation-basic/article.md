# Streaming MIP Implementation (Basic)

Also called: Streaming MIP

## Overview
Streaming MIP is a multiresolution volume rendering technique that projects detail coefficients from a morphological pyramid in decreasing order of their error contribution to approximate the Maximum Intensity Projection (MIP) [S1]. It solves the problem of rendering large volumetric datasets that exceed GPU memory capacity by streaming coefficients progressively, allowing interactive frame rates [S1]. It sets itself apart from basic texture-based MIP by storing only necessary voxels and from level-by-level MMIP by offering finer granularity in approximation error control through simultaneous resorting of detail coefficients from all pyramid levels [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A morphological pyramid of the volume data, preprocessed into a sorted list of detail coefficients $\{d_j(x, y, z)\}$ ordered by decreasing magnitude of their error contribution (L1-error reduction) [S1].
*   **Output:** A 2D MIP image rendered to the frame buffer.

**Data Structures:**
*   **Coefficient List:** A list of detail coefficients where each coefficient stores its position $(x, y, z)$ and its intensity value [S1].
*   **Voxel Attribute Layout:** To support the algorithm on graphics hardware, each voxel requires 6 bytes of attribute data [S1]:
    *   **Position:** 4 bytes. The pyramid level index $j$ is rolled into two bits of the position attribute [S1].
    *   **Intensity:** 2 bytes (short) [S1].

**Numbered Steps:**
1.  **Preprocessing:** Compute the morphological pyramid of the input data and sort the detail coefficients $\{d_j(x, y, z)\}$ such that each successive coefficient maximally reduces the L1-error between the partial reconstruction and the original data [S1].
2.  **Projection Loop:** Project the sorted coefficients successively until a maximum number of coefficients is projected or a desired accuracy is obtained [S1].
3.  **Projection Logic:** For each coefficient $k$ with value $val$ and pyramid level $j$:
    *   Compare $val$ to the current value $curval$ at the point of projection in the frame buffer [S1].
    *   Overwrite $curval$ with $val$ if $curval < val$ [S1].
    *   Perform a **local dilation** of size $j$: overwrite all pixels in the scaled neighborhood $j \cdot \tilde{A}$ around the projection point with $val$ if their current value is smaller than $val$ [S1]. Here, $\tilde{A}$ is the structuring element used for synthesis [S1].
4.  **Hardware Implementation:**
    *   Use the point size extension (mapping to `PSIZE` in Cg) to set the output voxel size for the local dilation [S1].
    *   For a square $2 \times 2$ structuring element, the point size is 1 at level 0, 2 at level 1, and 4 at level 2 [S1].
    *   If the projection of the structuring element $\tilde{A}$ is not square, use the point sprite extension to apply the specific shape [S1].
    *   Enable the maximum operator for frame buffer writes because voxels are no longer ordered by intensity globally [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def streaming_mip_basic(coefficients, frame_buffer, width, height):
    # coefficients: list of (level, x, y, z, intensity) sorted by decreasing error [S1]
    # frame_buffer: 2D array initialized to 0
    for level, x, y, z, val in coefficients:
        # Map level to point size for square 2x2 structuring element [S1]
        if level == 0:
            size = 1
        elif level == 1:
            size = 2
        else:
            size = 4
        
        # Define square neighborhood centered at (x, y) [G]
        half = size // 2
        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    if frame_buffer[ny, nx] < val:
                        frame_buffer[ny, nx] = val
```

**Parameters:**
*   **Structuring Element $\tilde{A}$:** Typically a square $2 \times 2$ element [S1].
*   **Point Size Mapping:**
    *   Level 0: Size 1
    *   Level 1: Size 2
    *   Level 2: Size 4
    *   [S1]

**Edge Cases and Pitfalls:**
*   **Global Dilation:** Global dilation cannot be used because the scale index varies per coefficient, unlike level-by-level projection where the scale is constant per level [S1].
*   **Performance Loss:** Because voxels are no longer ordered by intensity, writes to the frame buffer must use the maximum operator, causing some performance loss [S1].
*   **Holes:** For non-axis-aligned parallel projections, the voxel-based method can yield pixel-sized holes in the result. A post-processing morphological closing with the structuring element $\tilde{A}$ can fill these holes [S1].

## Subtopics

### [Streaming MIP Construction](1815-streaming-mip-construction.md)
Constructs a progressive coefficient stream from a morphological pyramid to allow interactive frame rates on large datasets. Sets itself apart by resorting detail coefficients from all pyramid levels simultaneously based on decreasing magnitude of an error measure, providing near-continuous error control. Choose when interactive frame rates are required for datasets exceeding GPU memory.

### [Advanced Algorithm with Mipmap Fallback](4791-advanced-algorithm-with-mipmap-fallback.md)
Maintains frame rate stability during camera motion by substituting missing data with coarser mipmap levels. Sets itself apart by providing an immediate, albeit approximate, visual result to avoid the latency of iterative interrupt/resume updates. Choose when camera motion causes streaming latency.

### [Block Inspection (Streamed)](6010-block-inspection-streamed.md)
Enables interactive, high-resolution inspection of a specific region within a streamed, multi-resolution volume dataset. Sets itself apart from CPU-resident block picking by opening a secondary streamed volume instance cropped to the picked brick's bounding box, leveraging the underlying octree to serve the finest available levels for that sub-region. Choose when interactive high-resolution inspection of a specific region is needed.

### [Conical MImP](7656-conical-mimp.md)
A maximum importance projection technique that corrects the spatial ambiguity of cylindrical MImP by using a conical clipping frustum instead of a cylindrical one. Sets itself apart by scaling the footprint of the focus object during the translational sweep towards the viewer, creating a countersink geometry that reveals the spatial relationship between the focus and context objects. Choose when depth cues and spatial relationships between overlapping objects are critical.

### [Sparse Volume Texture Mip Mapping](7955-sparse-volume-texture-mip-mapping.md)
Provides level-of-detail management for sparse volume data by exposing a `MipLevel` input pin on the sample node, allowing requests for specific resolution tiers. Sets itself apart from basic streaming mechanics by relying on the engine's streaming system to preload tiles, with sampling failing or falling back if the requested level is not yet loaded. Choose when explicit LOD tier requests are needed within a sparse volume engine.

### [Spread-space MIP chain with luminance weighting](9093-spread-space-mip-chain-with-luminance-weighting.md)
Constructs a multi-resolution pyramid that prevents illumination leaking artifacts by masking out low-standard-deviation pixels before blurring. Sets itself apart by introducing an auxiliary mask $\mathbb{M}$ and an auxiliary spreading-width chain $\mathbf{W}$, ensuring that bright objects with small spatial extent do not bleed into dark backgrounds at coarse levels. Choose when rendering scenes with bright, small objects against dark backgrounds to prevent bleeding artifacts.

### Optimized Streaming MIP
A variant where the error-sorted list of details is not used to set rendering order but only to guide the error for speed/quality tradeoff [S1]. It subjects the sorted array to a second histogram-sorting step with one bin per (level, intensity) pair, maintaining error ordering within bins [S1]. It chooses a percentage of detail coefficients to render, traverses the corresponding part of the sorted list, and renders voxels per pyramid level in low-to-high intensity order guided by the histogram [S1]. It avoids point sprites and frame buffer blending, and uses only 4 bytes per voxel, retaining all advantages of streaming MIP without the 6-byte overhead and blending drawbacks of the basic implementation [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the number of coefficients projected, continuing until a maximum number is reached or desired accuracy is obtained [S1].
*   **Memory Complexity:** 6 bytes per voxel for the basic implementation (4 bytes for position/level, 2 bytes for intensity) [S1]. The optimized variant uses 4 bytes per voxel [S1].
*   **Measured Performance:** Performance is given in frames per second for the VisibleWoman dataset (512 × 512 × 1734, 210 million detail coefficients) as a function of the percentage of detail coefficients kept [S1]. Not given in the sources.
*   **Strengths:** Allows interactive frame rates on large datasets that do not fit in GPU memory [S1]. Provides near-continuous error control [S1].
*   **Limitations:** Requires maximum operator for frame buffer writes, causing performance loss [S1]. Basic implementation has higher memory overhead (6 bytes) and requires point sprites [S1].
*   **When to use:** When rendering large volumetric datasets that exceed GPU memory and interactive frame rates are required [S1].
*   **When not to use:** When exact MIP is required without approximation error, or when memory bandwidth is extremely constrained and the overhead of maximum blending is prohibitive [S1].

## Background
Streaming MIP was introduced in the paper "Multiresolution MIP Rendering of Large Volumetric Data Accelerated on Graphics Hardware" [S1]. It builds on the concept of morphological pyramids and maximum intensity projection [S1]. The method addresses the limitations of level-by-level rendering (MMIP) by providing finer granularity in approximation error control [S1].

## Sources
[S1] Multiresolution MIP Rendering of Large Volumetric Data Accelerated on Graphics Hardware, https://doi.org/10.2312/vissym/eurovis07/243-250, fetched 2026-10-26
[S2] 3DSS: 3D Surface Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2605.05876, fetched 2026-10-26 (unofficial)
[S3] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
