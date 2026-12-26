# 3D Scan-conversion

Also called: Polygon-to-voxel conversion, Voxelization (3D Scan-Conversion), Voxelization with geometric primitives

## Overview
3D scan-conversion converts continuous geometric primitives, typically polygons, into a discrete voxel grid to combine them with volumetric data for unified rendering [S1, unofficial]. It solves the problem of integrating sharp geometric boundaries into volume rendering pipelines by generating a 3D database of discrete digitization rather than a final rendered image [S2, book]. Unlike standard rasterization which produces a 2D image, this method creates a volumetric representation that can be composited with scalar fields [S1, unofficial]. It is distinguished from sibling methods like [Distance-based Voxelization](3500-distance-based-voxelization.md) by its focus on exact geometric intersection and volume matting of surfaces rather than implicit field approximation [G].

## How it works
**Inputs:**
1. A volumetric dataset defined on an $N \times N \times N$ grid [S1, unofficial].
2. A set of geometric primitives (polygons) defined in world or object space [S1, unofficial].

**Outputs:**
1. A composite volumetric dataset where each voxel contains a composite color $c_c$ and opacity $o_c$ [S1, unofficial].

**Data Structures:**
* **Volumetric Buffer:** A 3D array storing initial color $c_v$ and opacity $o_v$ for each voxel [S1, unofficial].
* **Polygon Buffer:** A 3D array storing polygon color $c_p$ and opacity $o_p$ for each voxel [G].
* **Composite Buffer:** A 3D array storing final $c_c$ and $o_c$ [G].

**Algorithm Steps:**
1. **Volumetric Classification:** Shade and classify the input volumetric data to yield initial color $c_v$ and opacity $o_v$ for each voxel [S1, unofficial].
2. **Polygon Filtering (Anti-aliasing):** Prior to sampling, polygonal data must be sufficiently bandlimited to prevent aliasing artifacts [S1, unofficial]. Polygons are filtered using a 3D version of the edge filtering algorithm described by Feibush et al. [1980] [S1, unofficial]. The convolution kernel employed is a constant weight ball 2 voxels in diameter [S1, unofficial].
3. **Polygon Sampling (Scan-conversion):** Independently sample each filtered polygon at the resolution of the volumetric data to yield polygon color $c_p$ and opacity $o_p$ for each voxel [S1, unofficial]. For each voxel, determine if it intersects the polygon [G]. If it intersects, assign the polygon's shaded color and opacity [G].
4. **Volume Matting (Combination):** Combine the volumetric data ($c_v, o_v$) and polygon data ($c_p, o_p$) using volume matting operators to yield composite color $c_c$ and opacity $o_c$ [S1, unofficial]. The standard alpha compositing over operator is used [G]. If a polygon is to be rendered *inside* the volume, it is matted with the existing voxel [G]. If it is *over* the volume, it is matted over [G]. The formula for combining a polygon layer ($p$) with a background layer ($b$) is:
   $$ o_c = o_p + o_b(1 - o_p) $$
   $$ c_c = \frac{c_p o_p + c_b o_b (1 - o_p)}{o_c} $$
   (If $o_c = 0$, $c_c = 0$) [G].
5. **Rendering:** Ray trace, resample, and composite the resulting composite dataset ($c_c, o_c$) using standard volume rendering techniques, without further reference to the original geometric primitives [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scan_convert(volumetric_data, polygons, grid_shape):
    # Step 1: Classify volumetric data to yield color c_v and opacity o_v
    c_v = list(volumetric_data)
    o_v = [1.0 - v for v in volumetric_data]  # Standard scalar-to-opacity classification [G]

    # Step 2 & 3: Filter and sample polygons into grid
    c_p = [0.0] * (grid_shape[0] * grid_shape[1] * grid_shape[2] * 3)
    o_p = [0.0] * (grid_shape[0] * grid_shape[1] * grid_shape[2])
    kernel = [1.0] * 8  # Constant weight ball, 2 voxels diameter [S1, unofficial]

    for poly in polygons:
        # Apply 3D edge filtering kernel to polygon contribution
        # Sources do not specify the exact convolution implementation [Comment]
        # filtered = apply_standard_convolution(poly.geometry, kernel)
        # Sample filtered polygon into intersecting voxels
        # Sources do not specify the exact voxel intersection test [Comment]
        # for voxel_idx in standard_voxel_intersection_test(filtered, grid_shape):
        #     c_p[voxel_idx * 3 : voxel_idx * 3 + 3] = poly.color
        #     o_p[voxel_idx] = poly.opacity

    # Step 4: Volume matting combination
    c_c = [0.0] * (grid_shape[0] * grid_shape[1] * grid_shape[2] * 3)
    o_c = [0.0] * (grid_shape[0] * grid_shape[1] * grid_shape[2])
    for idx in range(len(o_c)):
        o_c[idx] = o_p[idx] + o_v[idx] * (1.0 - o_p[idx])
        if o_c[idx] > 0.0:
            c_c[idx * 3 : idx * 3 + 3] = (
                (c_p[idx * 3 : idx * 3 + 3] * o_p[idx] +
                 c_v[idx * 3 : idx * 3 + 3] * o_v[idx] * (1.0 - o_p[idx])) / o_c[idx]
            )
        else:
            c_c[idx * 3 : idx * 3 + 3] = [0.0, 0.0, 0.0]

    return {"color": c_c, "opacity": o_c}
```

**Parameters:**
* **Filter Kernel:** Constant weight ball, 2 voxels in diameter [S1, unofficial].
* **Sampling Rate:** One ray per pixel is usually sufficient to prevent aliasing, provided the pre-filtering in Step 2 was adequate [S1, unofficial].

**Pitfalls and Edge Cases:**
* **Non-Commutativity:** The order in which polygons are scan-converted affects the appearance of polygon-polygon intersections [S1, unofficial]. Polygons may also be matted over or under volumetric data, altering the final appearance [S1, unofficial].
* **Separability:** The voxelized surface must be "thick enough" such that it cannot be penetrated by a crossing line (separability criterion) [S2, book]. Failure to meet this causes "holes" in the rendered surface where background voxels leak through [S2, book].
* **Minimality:** The surface should only contain voxels indispensable to satisfy separability (minimality criterion) to preserve shape fidelity [S2, book].
* **Smoothness:** Boundaries must be smooth to ensure accurate gradient estimation for volume rendering [S2, book].

## Subtopics

### [Hybrid Ray Tracer vs 3D Scan-Conversion](2036-hybrid-ray-tracer-vs-3d-scan-conversion.md)
This entry compares 3D scan-conversion with hybrid ray tracing. Both produce aliasing-free images but differ in computational cost and versatility. Choose scan-conversion when shadows and textures are required, as its pre-filtered representation conveniently stores light strength in a 3D buffer.

### [Cylindrical Rasterization](6239-cylindrical-rasterization.md)
This entry describes a specialized variant for rotating volumetric displays. It transforms primitives into a cylindrical coordinate system to account for kinematics and keystoning, unlike standard Cartesian 3D scan-conversion. Choose this method when rendering to hardware with a rotating projection plane.

## Operating characteristics
* **Time Complexity:** Algorithms should have complexity not more than linear with the number of voxels generated [S2, book]. In practice, this depends on the rasterization efficiency and the number of polygons [G].
* **Memory Complexity:** Requires storage for the volumetric buffer, the polygon buffer, and the composite buffer [G]. The amount of memory required for a 3D buffer is obviously much greater than a 2D buffer [S1, unofficial].
* **Measured Performance:** Not given in the sources.
* **Scaling:** Not given in the sources.
* **Strengths:** Produces images free from aliasing artifacts if pre-filtering is applied [S1, unofficial]. Allows standard volume rendering engines to render mixed data without modification [S1, unofficial]. Convenient for adding shadows and textures by storing light strength in a 3D buffer [S1, unofficial].
* **Limitations:** Matting order sensitivity requires careful management of polygon rendering order [S1, unofficial]. High memory usage for large grids compared to 2D shadow buffers [S1, unofficial]. Requires careful implementation to satisfy separability and minimality criteria to avoid visual artifacts like holes [S2, book].
* **When to use:** When integrating sharp geometric objects (e.g., molecular surfaces, CAD models) into a volume rendering pipeline that already handles scalar data, and when anti-aliasing is critical [G].
* **When not to use:** When memory is extremely constrained, or when the geometric data is dynamic and recomputing the voxel buffer every frame is too expensive (though GPU rasterization mitigates this) [G].

## Background
The method was developed to render mixtures of geometric and volumetric data, building on established volume rendering techniques [S1, unofficial]. The theoretical framework relies on 3D discrete topology to define surface separability and minimality [S2, book]. Early implementations cited related work from 1988, including Levoy [1988a] and Drebin et al. [1988] [S1, unofficial]. Modern implementations typically map 3D geometry to a 3D grid using the GPU's fixed-function rasterizer or programmable shaders [G].

## Sources
[S1] DTIC ADA208085: Rendering Mixtures of Geometric and Volumetric Data, https://archive.org/details/DTIC_ADA208085, fetched 2026-10-26 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
