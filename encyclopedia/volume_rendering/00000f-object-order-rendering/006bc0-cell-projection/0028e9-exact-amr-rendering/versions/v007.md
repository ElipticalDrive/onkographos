# Exact AMR Rendering

Also called: AMRHealpixRenderer, AMRImageRenderer

## Overview
Exact AMR Rendering treats Adaptive Mesh Refinement (AMR) gas cells as piecewise-constant geometric cubes rather than smoothing them as Smoothed Particle Hydrodynamics (SPH) kernels [S1]. It solves the problem of biased, smoothed representation in AMR visualization by providing mass-conserving, exact pixel-averaged projections and slices [S1]. Unlike its sibling [Projected Tetrahedra](877-projected-tetrahedra.md), which decomposes cells into tetrahedra for general convex polyhedra, this method exploits the axis-aligned cubic topology of AMR cells to use separable overlaps, polygon clipping, and tabulated corner functions for efficiency [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** AMR cell data (positions, sizes `smooth`, physical quantities like density/mass), camera parameters (view, projection, orientation), and rendering mode (slice, orthographic projection, perspective projection, or HEALPix map) [S1].
*   **Output:** A 2D image or map where each pixel value represents the integrated quantity (e.g., mass, density) of the cell volume intersecting the pixel's cone or slice plane [S1].

**Data Structures:**
*   **AMR Families:** Declared in `SimSnap._amr_cell_families` (e.g., set to `'gas'` for RamsesSnap) [S1].
*   **Renderer:** `AMRImageRenderer` (for images) and `AMRHealpixRenderer` (for HEALPix maps) [S1]. These inherit from `ImageRenderer` for array handling, units, and periodic wrapping but reject kernel settings [S1].
*   **Corner Function Table:** For rotated orthographic projections, a tabulated function $F(X,Y)$ is used, representing the volume of a cell with $x \le X, y \le Y$ [S1].

**Steps:**

1.  **Initialization and Validation:**
    *   Check if the snapshot declares AMR cells via `_amr_cell_families` [S1].
    *   If `use_true_amr=True` (or config `use-true-amr`), enable AMR rendering [S1]. Raise `ValueError` if the snapshot mixes families, lacks AMR declaration, or if a kernel/target='volume' is specified [S1].
    *   Skip cells with non-finite positions/sizes or non-positive sizes to prevent NaN/infinite outputs [S1].

2.  **Orientation Handling:**
    *   Apply rotations from `Transformable.net_rotation_matrix` or explicit `orientation` overrides [S1].

3.  **Projection/Slice Calculation:**
    *   **Aligned Projections (Orthographic):**
        *   Use exact separable overlaps for cells aligned with the image axes (including 90° rotations) [S1].
    *   **Rotated Projections (Orthographic):**
        *   **Approximate Fast Path (`approximate_fast=True`):** For cells up to 16 pixels across, interpolate the tabulated corner function $F(X,Y)$ [S1].
            *   $F(X,Y) = \text{vol}(\text{cell with } x \le X, y \le Y)$ [S1].
            *   The integral over a pixel is the difference of $F(X,Y)$ across the pixel corners [S1].
            *   Errors are typically $10^{-5}$, max $10^{-3}$ [S1].
        *   **Exact Path (`approximate_fast=False` or large cells):** Use an exact row-difference method scaling with the cell's perimeter [S1]. Exact corner volumes are derived via the divergence theorem [S1].
    *   **Perspective Projections:**
        *   Compute $\int q \, dl$ along each ray from the camera [S1].
        *   Under perspective mapping, faces remain planar [S1]. The depth where a ray crosses a face is $K/L(X,Y)$ with $L$ affine [S1].
        *   The pixel integral is a sum of $\int 1/L$ over convex polygons formed by clipping the cube to the pixel's cone [S1].
        *   Use series from polygon moments where they converge, otherwise exact Hermite–Genocchi formulas on triangles [S1].
        *   Integrate the $\sec\theta$ path-length factor to second order per pixel [S1].
        *   **Approximate Fast Path:** If the perspective image differs from the scaled orthographic image by less than `perspective_tolerance` (default 0.1 px) at every corner, use orthographic tables [S1].
    *   **Slices:**
        *   Provide exact pixel-averaged cross-sections [S1].
        *   Aligned cells use separable overlaps; rotated cells use polygon clipping [S1].
        *   Slices exactly on cell faces consistently take the $+z$ cells [S1].
    *   **HEALPix Maps:**
        *   Each pixel receives $q V(\text{cell} \cap \text{cone}_p) / \Omega_p$ [S1].
        *   Compute exact clipping of each cube to the pixel's cone [S1].
        *   Apply corrections for slivers between HEALPix pixel sides and great circles (area correction to $3 \times 10^{-5}$) [S1].
        *   **Thin Shells:** If `shell_distance` is set, sample sub-pixels [S1]. Accept sub-pixels wholly inside/outside cells; compute edge fractions using the tangent plane of the shell [S1].

4.  **Compositing:**
    *   Sum contributions [S1]. Shared faces cancel, ensuring cells tile exactly [S1].
    *   Cells lying entirely within a single pixel deposit their volume directly [S1].

**Parameters:**
*   `approximate_fast`: Boolean. Default `True`. Allows tabulated approximations for rotated/perspective cells [S1].
*   `perspective_tolerance`: Float. Default `0.1` px. Threshold for using orthographic tables in perspective mode [S1].

**Pitfalls:**
*   **Round-off Errors:** Cells just beyond the image edge (right/top) may compute pixel index `nx` or `ny`, causing out-of-bounds writes [S1]. Skip such cells after bounding-box tests [S1].
*   **SPH Perspective Bug:** Historically, kernels were integrated along $z$ instead of the oblique ray, causing off-axis particles to be faint by $\cos\theta$ [S1]. This method avoids this by exact geometric integration [S1].

## Subtopics

### [Exact perspective projection of AMR cells](4428-exact-perspective-projection-of-amr-cells.md)
A method to render perspective images of AMR cells exactly by computing the pixel average of the integral of the quantity along each ray from the camera. It differs from its sibling [Approximate perspective projection of AMR cells](4400-approximate-perspective-projection-of-amr-cells.md) by avoiding orthographic approximations, ensuring geometric fidelity for cells where perspective distortion is significant. It builds on [Exact AMR Rendering](4399-exact-amr-rendering.md) by treating cells as piecewise-constant cubic volumes rather than particles.

### [Software Cell-Projection Progressive Rendering](17551-software-cell-projection-progressive-rendering.md)
Software Cell-Projection Progressive Rendering is a higher-quality software-based method for rendering Adaptive Mesh Refinement (AMR) data sets that supports progressive refinement. It builds on [Exact AMR Rendering](4399-exact-amr-rendering.md) by storing additional per-pixel information during the rendering of individual hierarchy levels, which allows the contribution of refined domain parts to be replaced with a more accurate representation from finer levels.

### [Cell-based AMR volume rendering via front/back-face subtraction](17797-cell-based-amr-volume-rendering-via-front-back-face-subtract.md)
This method renders Adaptive Mesh Refinement (AMR) datasets by representing each cell as a geometric cube and computing the line-of-sight integral via front/back-face subtraction. It solves the problem of perspective-correct volume integration for piecewise-constant cubic cells, distinguishing itself from the "cell kernel" texture approach by supporting arbitrary camera projections without requiring mipmapped texture lookups.

### Mapping AMR-Based Bit-Vectors to Three-Space
A rendering algorithm that transforms query bit-vectors into renderable hexahedral cells in 3D space, handling dynamic cell sizes and arbitrary counts per dimension in AMR grids, which prevents the use of simple modular indexing [S2].
*   **Steps:**
    1.  Generate a `recordID` list for each composite template, storing spatial location and refinement level for each grid cell [S2].
    2.  Access the bit-vector solution. For each passing record, lookup its spatial location and refinement level from the `recordID` list [S2].
    3.  Write hexahedral cell parameters to a GPU global memory buffer [S2]. Determine color using refinement level and a lookup table [S2].
    4.  Map the buffer as a Vertex Buffer Object (VBO) and render [S2].
*   **Pitfall:** Modular indexing fails for AMR data due to dynamic cell sizes; the `recordID` list solves this [S2].

## Operating characteristics
*   **Time Complexity:**
    *   Orthographic slices: 0.13s for AMR vs 0.58s for SPH on 500², 60 kpc Ramses [S1].
    *   Orthographic projections: 0.45s for AMR vs 0.30s for SPH on 500², 60 kpc Ramses; 0.19s for AMR vs 0.64s for SPH on 500², 96³ uniform grid [S1].
    *   Perspective projections: 4.31s for AMR vs 5.90s for SPH on 500², 60 kpc Ramses (camera at 120 kpc) [S1].
    *   HEALPix: 4.55s for AMR vs 3.59s for SPH on nside 64, 200 kpc Ramses [S1].
    *   Exact mode (`approximate_fast=False`) is significantly slower than approximate mode (e.g., 3.96s vs 0.19s for 500² uniform grid projection) [S1].
*   **Memory Complexity:** In-place accumulation reduces peak memory to 12 bytes per pixel (the float32 result plus the float64 buffer) for renders containing large rotated cells [S1].
*   **Accuracy:** Mass conservation error for HEALPix is $2 \times 10^{-8}$ for AMR vs $5 \times 10^{-3}$ for SPH [S1]. Rotated orthographic approximations have pixel errors typically $10^{-5}$, max $10^{-3}$ [S1]. Perspective approximations have r.m.s. errors around $10^{-4}$ of the peak [S1].
*   **Strengths:** Exact mass conservation, no smoothing bias, handles arbitrary rotations and perspective correctly [S1].
*   **Limitations:** Exact mode is computationally expensive for large cells; approximate mode introduces small errors [S1].

## Background
Exact AMR Rendering was added to the `pynbody.imaging` package [S1]. It was developed to replace the previous practice of rendering AMR gas cells as SPH particles, which introduced bias and smoothing [S1]. The method was implemented in Cython modules `_render_amr.pyx` and `_render_amr_healpix.pyx` [S1].

## Sources
[S1] Opt-in exact AMR rendering, new pynbody.imaging package, and SPH perspective fixes, https://github.com/pynbody/pynbody/pull/1048, fetched 2026-10-26
[S2] Query-Driven Visualization of Time-Varying Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc897115/?q=amr volume rendering, fetched 2026-10-28
