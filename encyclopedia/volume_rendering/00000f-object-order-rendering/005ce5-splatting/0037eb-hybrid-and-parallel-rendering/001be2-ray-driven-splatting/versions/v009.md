# Ray-Driven Splatting

Also called: Hybrid Splatting/Ray Casting, Muller Yagel hybrid, Muller and Yagel hybrid, Ray-Driven Volume Splatting

## Overview
Ray-driven splatting is a hybrid volume rendering technique that combines the precomputation efficiency of object-order splatting with the geometric accuracy and optimization potential of image-order ray casting [S1, unofficial][S2]. It solves the problem of perspective distortion and occlusion handling in traditional voxel-driven splatting by suspending splats in object space and determining pixel contributions via ray-splat intersection [S3, unofficial]. Unlike traditional splatting, which projects footprints directly to the screen, this method shoots rays into the volume to determine which splats contribute to each pixel, enabling the use of ray-tracing optimizations such as early ray termination and spatial acceleration structures [S1, unofficial][S3, unofficial].

## How it works
**Inputs:** 3D volumetric data grid; viewing parameters (camera position, orientation, projection type); rendering parameters (kernel extent, shading model).
**Outputs:** 2D image with color and opacity values per pixel.

**Data Structures:**
1.  **Volumetric Data:** Regular 3D grid of voxels.
2.  **Footprint Table:** Precomputed table storing the contribution (color, opacity, density) of a voxel kernel at various relative offsets. For 3D, this is indexed by horizontal ($dr_{row}$) and vertical ($dr_{col}$) distances [S2].
3.  **Shaded Volume (Optional):** Cache storing pre-shaded voxel colors to avoid recomputing shading for voxels accessed by multiple rays [S2].

**Method Steps:**

1.  **Precomputation (Splatting in Object Space):**
    Compute the footprint contributions for each voxel. This involves determining the spatial extent (footprint) of the interpolation kernel for each voxel in object space [S1, unofficial]. These contributions are stored in the footprint table. If shading is used, voxels may be pre-shaded or shaded on-the-fly and cached in an additional shaded volume [S2].

2.  **Volume Slicing:**
    Divide the volume into 2D slices parallel to the image plane. These slices define the planes along which the ray advances [S2].

3.  **Ray Initialization (Outer Loop):**
    For each pixel in the image plane, spawn a ray originating from the pixel and penetrating the volume [S2][S3, unofficial].
    *   For orthographic projection, all rays are parallel, so plane equations can be computed once [S2].
    *   For perspective projection, each ray has a unique direction and origin [S3, unofficial].

4.  **Ray Advancement and Voxel Interval Determination (Inner Loop):**
    Advance the ray through the volume slice by slice [S2]. For each slice $x_s$ intersected by the ray:
    a.  Determine the intersection point of the ray with the slice plane. Let $y(i, x_s)$ be the y-coordinate of this intersection for pixel $i$ at slice $x_s$ [S2].
    b.  Calculate the range of voxel kernels within slice $x_s$ that are traversed by the ray. This is defined by the interval $[Ceil(y_{Left}(i, x_s)), Floor(y_{Right}(i, x_s))]$ [S2].
    c.  Compute the right boundary $y_{Right}(i, x_s)$ using the formula:
        $$y_{Right}(i, x_s) = y(i, x_s) + \frac{extent_{kernel}}{\cos(\alpha)}$$
        where $extent_{kernel}$ is the spatial extent of the kernel and $\alpha$ is the angle between the ray and the slice normal [S2].
    d.  Compute $y_{Left}(i, x_s)$ analogously [S2].

5.  **Footprint Index Calculation:**
    For each active voxel $v$ at coordinates $(y_v, x_v)$ within the determined interval, compute the index $dr$ into the footprint table. This index represents the distance between the parallel lines (or planes in 3D) traversing the voxel center and the ray's intersection point [S2].
    For orthographic projection in 2D, the index is calculated as:
    $$dr = b \cdot (y(i, x_s) - y_v)$$
    where $b$ is the y-component of the normalized ray vector, derived from the implicit line equation $a \cdot x_s + b \cdot y(i, x_s) = 0$ [S2].
    *   Maintain $y_{Left}$, $y_{Right}$, and $dr$ along the ray using incremental additions for efficiency [S2].

6.  **3D Extension:**
    In 3D, the ray is defined by the intersection of two orthogonal planes.
    a.  Compute the normal of the first plane as the cross product of the ray vector and one of the volume's minor axes.
    b.  Compute the normal of the second plane as the cross product of the ray vector and the first plane's normal [S2].
    c.  Intersect these planes with the voxel footprint polygons to determine horizontal ($dr_{row}$) and vertical ($dr_{col}$) indexes into the footprint table [S2].

7.  **Contribution Retrieval and Compositing (Innermost Loop):**
    Retrieve the voxel's contribution (color, opacity, density) from the footprint table using the computed indexes ($dr$ or $dr_{row}, dr_{col}$) [S2].
    Accumulate these contributions into the pixel's color and opacity buffers, respecting the compositing order (typically back-to-front) [S2].

**Pitfalls and Edge Cases:**
*   **Voxel Re-access:** A voxel may be composited multiple times for different rays. To avoid shading overhead, pre-shade the volume or cache results in an additional shaded volume or hash table [S2].
*   **Perspective Complexity:** While ray-driven splatting is insensitive to perspective non-linearity, the setup cost for perspective rays is higher than for orthographic rays (approximately 4x more expensive for X-ray summation) [S2].
*   **Precision:** Incremental additions must be managed carefully to avoid drift errors over long ray paths [S2].

## Subtopics

### [Splat Rasterization via Raycasting](1437-splat-rasterization-via-raycasting.md)
This method rasterizes Ellipsoid-Wise Adaptive (EWA) splats on general-purpose graphics hardware by treating point primitives as screen-space squares and casting a viewing ray for each fragment to test inclusion within the splat's volume. It distinguishes itself from polygon-based bounding approximations (e.g., Botsch et al.) by providing a correct upper bound to splat extents that remains stable for large splats near the near plane, while avoiding the numerical instabilities of explicit conic centralization or matrix inversions.

## Operating characteristics
*   **Time Complexity:** The inner loop requires approximately 10 additions, multiplications, and divisions per voxel per slice [S2]. For orthographic projection, the time cost is slightly higher than voxel-driven splatting for X-ray rendering, but offers a 3x speedup over traditional raycasting with better accuracy [S2]. For perspective projection, the cost is about 4x higher than orthographic projection for X-ray rendering [S2].
*   **Memory Complexity:** Requires storage for the volumetric data, footprint tables, and optionally a shaded volume cache [S2].
*   **Performance:** Reported performance of 30 seconds for the MRbrain data set (260^2 viewport) on an SGI Indigo with 200 MHz [S1, unofficial].
*   **Strengths:** Inherently insensitive to the complexity of the perspective viewing transform; supports acceleration methods like early ray termination and bounding volumes, which traditional voxel-driven splatting cannot benefit from [S3, unofficial]. Enables the use of other ray tracing optimization techniques such as space leaping, adaptive screen sampling, or spatial acceleration structures [S1, unofficial].
*   **Limitations:** Higher setup cost for perspective rays compared to orthographic; potential for redundant voxel access requiring caching strategies [S2].
*   **When to use:** Direct volume rendering where perspective accuracy and early ray termination benefits dominate setup costs; scenes requiring adaptive sampling or complex occlusion handling [S2][S3, unofficial].
*   **When not to use:** Simple orthographic X-ray rendering where voxel-driven splatting is slightly faster and simpler [S2].

## Background
Ray-driven splatting was introduced by Müller and Yagel as a hybrid approach to address the limitations of traditional voxel-driven splatting, particularly regarding perspective projection and occlusion [S1, unofficial]. It merges the technique of splatting with principles of raycasting, imagining splats suspended in object space and intersecting them with spawned rays [S3, unofficial]. The method builds on the foundational footprint evaluation techniques described by Westover [S2].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Fast perspective volume rendering with splatting by utilizing a ray-driven approach, https://doi.org/10.5555/244979.245004, fetched 2026-11-01
[S3] (PDF) EWA volume splatting - ResearchGate, https://www.researchgate.net/publication/48546966_EWA_volume_splatting, fetched 2026-10-28 (unofficial)
