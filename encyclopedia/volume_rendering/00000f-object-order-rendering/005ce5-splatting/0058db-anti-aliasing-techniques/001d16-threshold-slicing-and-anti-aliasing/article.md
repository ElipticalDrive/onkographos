# Threshold Slicing and Anti-Aliasing

## Overview
Threshold Slicing and Anti-Aliasing is a hybrid volume rendering technique for unstructured grids that partitions cells based on a scalar value threshold [S1]. It addresses sampling gaps between slice planes or pixel samples by rendering cells above the threshold as projected polyhedra and cells below the threshold as anti-aliased ellipsoidal splats [S1]. This approach builds on [Splatting](23-splatting.md) and combines exact geometric projection with anti-aliased splatting to handle large datasets [S1].

## How it works
**Inputs:**
- Unstructured grid data containing cells with scalar values [S1].
- A scalar threshold $T$ [S1].
- Camera parameters (view and projection matrices) [G].
- Rendering resolution [G].

**Outputs:**
- A 2D image with anti-aliased transitions between high-fidelity and splatted regions [G].

**Data Structures:**
- **Cell List:** Each cell stores its geometry (vertices, connectivity) and scalar value $v$ [G].
- **Threshold Buffer:** A boolean or integer flag indicating if $v > T$ [G].
- **Render Targets:** Separate accumulation buffers or a single buffer with blending modes for polyhedra and splats [G].

**Steps:**
1. **Threshold Classification:** Iterate through all cells in the unstructured grid. For each cell $C_i$ with scalar value $v_i$: if $v_i > T$, classify $C_i$ as a "Polyhedron Cell"; if $v_i \le T$, classify $C_i$ as a "Splat Cell" [S1].
2. **Polyhedron Rendering:** For each Polyhedron Cell, project the cell edges onto the image plane. The projections divide the image plane into polygons, each lying within the projection of a single front-facing face and a single back-facing face of the cell [S1]. Render the cell as a solid polygon or set of polygons [S1].
3. **Ellipsoidal Splatting:** For each Splat Cell, render using anti-aliased ellipsoidal splats [S1]. These splats fill gaps between slice planes or pixel samples that might otherwise be missed by the polyhedron projection [S1].
4. **Compositing:** Accumulate the splat contributions to the image buffer using alpha blending [G]. Combine the rendered polyhedra and splats, ensuring proper depth sorting or depth buffering to handle overlaps [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def threshold_slicing_and_aa(grid, threshold, view_matrix, proj_matrix, image_width, image_height):
    poly_cells = []
    splat_cells = []
    for cell in grid:
        if cell.scalar_value > threshold:
            poly_cells.append(cell)
        else:
            splat_cells.append(cell)

    render_buffer = zeros(image_width, image_height, 4) # RGBA

    # Polyhedron rendering: project edges to image plane, form polygons from front/back face projections
    # Compute ray segment length l for orthogonal projection [S1]
    # Render polygons with depth buffering [G]
    for cell in poly_cells:
        # Step not given in sources: project cell edges to image plane and form polygons
        # Step not given in sources: compute ray segment length l and render polygons
        pass

    # Ellipsoidal splatting: render cells below threshold as anti-aliased ellipsoidal splats [S1]
    for cell in splat_cells:
        # Step not given in sources: compute approximating ellipsoid and render anti-aliased splat
        pass

    return render_buffer
```

**Formulas:**
- **Ray Segment Length (Orthogonal):** For a convex polyhedral cell, the length $l$ of the viewing ray segment within the cell is determined by the intersection of the ray with the front and back faces [S1]. The exact formula is not given in the sources [S1].

**Parameters:**
- **Threshold $T$:** Determines the boundary between high-fidelity and splatted rendering [S1]. Typical values depend on the data distribution [G].

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point precision issues may arise when computing ray-cell intersections for polyhedra [G].
- **Boundaries:** Cells exactly at the threshold $T$ must be consistently classified to avoid gaps or overlaps [G].
- **Degenerate Input:** Cells with zero volume or collapsed geometry should be handled or filtered out [G].

## Subtopics

### [Opacity Compensation Methods](1473-opacity-compensation-methods.md)
Techniques to correct opacity inaccuracies in splatting/compositing, ensuring accurate density representation.

## Operating characteristics
- **Time Complexity:** Depends on the number of cells above threshold $N_{poly}$ and below threshold $N_{splat}$. Polyhedron rendering is $O(N_{poly} \cdot P)$ where $P$ is polygon complexity [G]. Splatting is $O(N_{splat})$ with constant-time splat accumulation [G].
- **Memory Complexity:** $O(N)$ for storing cell data and thresholds [G].
- **Measured Performance:** Not given in the sources [S1].
- **Scaling:** Parallelized parts of the two rendering methods are described for large datasets [S1].
- **Strengths:** Reduces aliasing for low-value regions; maintains geometric accuracy for high-value regions [G].
- **Limitations:** Requires careful threshold selection; polyhedron rendering can be slow for complex geometries [G].
- **When to Use:** Large unstructured grids with significant scalar value variation [G].
- **When Not to Use:** Uniform scalar fields or when real-time performance is critical and polyhedron rendering is too slow [G].

## Background
Proposed for volume rendering of curvilinear and unstructured grids [S1]. The method builds on polyhedron projection techniques by Yagel et al. [4] and anti-aliased ellipsoidal splatting by Zwicker et al. [5] [S1]. It was developed to handle large datasets requiring parallel processing for interactive visualization [S1].

## Sources
[S1] Volume Rendering for Curvilinear and Unstructured Grids, https://www.sci.utah.edu/~csilva/papers/cgi2003.pdf, fetched 2026-10-27
