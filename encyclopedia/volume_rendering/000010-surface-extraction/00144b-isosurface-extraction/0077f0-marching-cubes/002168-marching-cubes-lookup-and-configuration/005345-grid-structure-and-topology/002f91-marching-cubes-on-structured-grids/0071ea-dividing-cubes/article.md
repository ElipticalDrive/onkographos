# Dividing Cubes

Also called: Screen-Adaptive Surface Rendering (via subdivision)

## Overview
Dividing Cubes is a screen-adaptive isosurface extraction method that replaces the triangle primitives of Marching Cubes with 3D points [S6, unofficial][S7, book]. It solves the inefficiency of generating superfluous sub-voxel triangles that map to a single pixel or smaller in the final image [S4, unofficial][S8]. Unlike Marching Cubes, which generates a fixed mesh regardless of viewing distance, Dividing Cubes adaptively subdivides voxels intersected by the surface until each resulting subcell projects onto a single pixel, rendering the surface directly as points [S3, unofficial][S7, book].

## How it works
**Inputs:**
*   A structured 3D scalar field $V$ defined on a regular grid.
*   An isovalue $T$.
*   Camera parameters (view matrix, projection matrix, viewport dimensions $W \times H$).

**Outputs:**
*   A set of 3D points $P$ with associated normals and intensities, ready for direct rendering into the image buffer.

**Data Structures:**
*   **Voxel:** Defined by 8 corner values $v_{ijk}$ and grid coordinates $(i, j, k)$.
*   **Subcell:** A recursively subdivided voxel.
*   **Point Primitive:** A tuple $(x, y, z, n_x, n_y, n_z, intensity)$ representing a surface point and its shading data.

**Steps:**

1.  **Identify Intersected Voxels:**
    Iterate through all voxels in the grid. A voxel intersects the isosurface if the isovalue $T$ lies between the minimum and maximum scalar values of its 8 corners [S6, unofficial].

2.  **Project and Evaluate Coverage:**
    For each intersected voxel, project its bounding box into screen space using the current camera parameters. Calculate the projected area $A_{proj}$ in pixels [S4, unofficial].

3.  **Adaptive Subdivision:**
    *   If $A_{proj} \le 1$ pixel (or a small threshold $\epsilon$), the voxel is rendered as a single surface point [S8].
    *   If $A_{proj > 1$ pixel, the voxel is subdivided into 8 sub-cubes (octree split) [S6, unofficial].
    *   Recursively apply steps 2 and 3 to each sub-cube until the projected area of each leaf sub-cube is $\le 1$ pixel [S7, book].
    *   *Note:* Some implementations may subdivide into facets if the projection is large, but the core "Dividing Cubes" definition emphasizes point primitives for screen-adaptive rendering [S8].

4.  **Surface Point Generation:**
    For each leaf sub-cube that intersects the surface:
    *   Determine the intersection point of the isosurface within the sub-cube. This is typically done using linear interpolation along the edges of the sub-cube, similar to Marching Cubes, but restricted to the smaller domain [S2, unofficial].
    *   Let the intersection point be $p = (x, y, z)$.

5.  **Gradient and Normal Calculation:**
    *   Calculate the gradient $\nabla V$ at point $p$ using interpolation between the original grid cells surrounding $p$ [S4, unofficial].
    *   The normal $n$ is the normalized gradient: $n = \frac{\nabla V}{\|\nabla V\|}$ [S6, unofficial].

6.  **Intensity Calculation:**
    *   Calculate the intensity $I$ at $p$ by interpolating the scalar values from the original grid [S2, unofficial].
    *   Alternatively, use the gradient magnitude or other shading models if specified [S4, unofficial].

7.  **Rendering:**
    *   Render the set of points $P$ directly into the image buffer using standard hidden-surface removal algorithms (e.g., depth buffer) [S4, unofficial].
    *   Apply shading based on the calculated normals and intensities [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dividing_cubes(volume, isovalue, camera, width, height):
    """
    volume: 3D array of scalar values
    isovalue: float, the threshold for surface extraction
    camera: object with project_point(point) -> (sx, sy) method
    width, height: int, viewport dimensions
    """
    points = []
    
    # Step 1: Identify intersected voxels
    for i in range(volume.shape[0] - 1):
        for j in range(volume.shape[1] - 1):
            for k in range(volume.shape[2] - 1):
                voxel = get_voxel(volume, i, j, k)
                if isovalue_between(voxel.min(), voxel.max(), isovalue):
                    # Step 2-3: Adaptive subdivision
                    process_voxel(voxel, isovalue, camera, width, height, points)
                    
    return points

def process_voxel(voxel, isovalue, camera, width, height, points):
    """
    Recursively subdivide voxel until it projects to <= 1 pixel
    """
    # Project voxel bounding box to screen
    corners = get_voxel_corners(voxel)
    screen_corners = [camera.project(c) for c in corners]
    projected_area = calculate_screen_area(screen_corners, width, height)
    
    # Step 3: Check coverage
    if projected_area <= 1.0:
        # Step 4-6: Generate single point
        p = find_intersection(voxel, isovalue)
        if p is not None:
            normal = calculate_gradient_normal(voxel, p)
            intensity = interpolate_intensity(voxel, p)
            points.append(Point(p, normal, intensity))
    else:
        # Subdivide into 8 sub-cubes
        sub_cubes = subdivide_voxel(voxel)
        for sub_cube in sub_cubes:
            process_voxel(sub_cube, isovalue, camera, width, height, points)

def find_intersection(voxel, isovalue):
    """
    Find intersection point using linear interpolation on edges
    """
    # Standard Marching Cubes edge interpolation logic
    # Returns 3D point or None if no intersection
    pass

def calculate_gradient_normal(voxel, point):
    """
    Calculate gradient using interpolation between original cells
    """
    # Gradient estimation at point
    grad = estimate_gradient(voxel, point)
    return normalize(grad)
```

**Parameters:**
*   **Isovalue:** The threshold scalar value defining the surface.
*   **Subdivision Threshold:** Typically 1 pixel. Can be adjusted for performance/quality trade-offs [S7, book].
*   **Max Subdivision Depth:** Not given in the sources. [G] A practical implementation should limit depth to prevent infinite recursion in degenerate cases.

**Edge Cases and Pitfalls:**
*   **Void Data:** The algorithm does not gracefully handle voids in the dataset. Special cases must be added if voids are anticipated [S8].
*   **Ambiguity:** Like Marching Cubes, it suffers from topological ambiguities when the surface configuration is complex within a voxel. The sources note that ambiguities are still present if only neighbor data points are considered [S1, unofficial].
*   **Amorphous Data:** Not well-suited for amorphous data that lacks thin surfaces suitable for isosurface visualization [S8].
*   **Precision:** Interpolation accuracy depends on the smoothness of the underlying gradient function. If the gradient cannot be represented by a quadratic curve, accuracy may degrade [S1, unofficial].

## Subtopics

### Uniform Marching Cubes with Snapping
Uses fixed subdivision and snaps vertices to grid lines. Choose when uniformity is required over screen-adaptivity. [7468-uniform-marching-cubes-with-snapping.md]

### Smart Conversion
Converts existing meshes to optimized formats. Choose when starting from a pre-existing mesh. [7489-smart-conversion.md]

### Flying Edges
Uses edge-based traversal for faster extraction. Choose for performance on large datasets where point primitives are not required. [7520-flying-edges.md]

### Undeformed Space Ray Start via Deformed Hull Intersection
Handles deformed meshes. Choose for non-rigid deformation scenarios. [10141-undeformed-space-ray-start-via-deformed-hull-intersection.md]

### Cell Subdivision Isosurface Extraction
General subdivision approach. Dividing Cubes is a specific screen-adaptive variant. [10502-cell-subdivision-isosurface-extraction.md]

### Analytic Marching
Uses analytic functions for intersection. Choose for higher precision in smooth fields. [12525-analytic-marching.md]

### GPU-Accelerated Metaball Isoball Generation
Optimized for metaballs on GPU. Choose for particle-based surfaces. [12526-gpu-accelerated-metaball-isosurface-generation.md]

## Operating characteristics
*   **Time Complexity:** $O(N \cdot D)$, where $N$ is the number of intersected voxels and $D$ is the average subdivision depth. Depth depends on viewing distance and voxel size relative to pixel size [S7, book].
*   **Memory Complexity:** $O(N \cdot D)$ for storing the point primitives. No large mesh structures are generated [S4, unofficial].
*   **Measured Performance:** Works far more faster than Marching Cubes even without rendering hardware [S4, unofficial]. Parallelizable [S4, unofficial].
*   **Strengths:** Eliminates scan conversion step [S2, unofficial]. Avoids superfluous triangles [S4, unofficial]. Screen-adaptive, ensuring consistent visual quality regardless of zoom level [S3, unofficial].
*   **Limitations:** Limited by display resolution rather than dataset resolution [S3, unofficial]. Not suitable for void data [S8]. Topological ambiguities remain [S1, unofficial].
*   **When to Use:** Dense datasets where Marching Cubes yields polygons smaller than pixel size [S3, unofficial]. Interactive visualization where performance is critical [S5, unofficial].
*   **When Not to Use:** When topological correctness is critical and ambiguities are a concern [S1, unofficial]. When void data is present and not handled [S8].

## Background
Dividing Cubes was developed as an extension to Marching Cubes to overcome the problem of superfluous triangles [S4, unofficial]. It was introduced in the late 1980s/early 1990s as a screen-adaptive surface rendering algorithm [S5, unofficial][S7, book]. The method was designed to eliminate the scan conversion step of Marching Cubes by projecting cells to image space and rendering surface points directly [S2, S4, unofficial]. It is particularly useful for dense datasets where the number of triangles becomes excessive [S3, unofficial].

## Sources
[S1] An Overview of Rendering from Volume Data --- including Surface and Volume Rendering, https://core.ac.uk/download/63614.pdf, fetched 2026-10-30 (unofficial)
[S2] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S3] DTIC ADA296601: An Investigation of the Parallel Implementation of Two Volume Visualization Techniques on the nCUBE 2., https://archive.org/details/DTIC_ADA296601, fetched 2026-10-26 (unofficial)
[S4] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S5] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S6] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S7] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S8] 3.4 Pitfalls, https://kev.pulo.com.au/sv3/sv3_1999_assignment1/node15.html, fetched 2026-10-30
