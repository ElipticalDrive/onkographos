# Dividing Cubes

Also called: Screen-adaptive surface rendering

## Overview
Dividing Cubes is a screen-adaptive isosurface extraction method that replaces the triangle primitives of Marching Cubes with 3D points [S6, unofficial][S7, book]. It solves the inefficiency of generating superfluous sub-voxel triangles that map to a single pixel or smaller in the final image [S4, unofficial][S8]. Unlike Marching Cubes, which generates a fixed mesh regardless of viewing distance, Dividing Cubes adaptively subdivides voxels intersected by the surface until each resulting subcell projects onto a single pixel, rendering the surface directly as points [S3, unofficial][S5, unofficial].

## How it works
**Inputs:**
*   A structured 3D scalar field $V$ defined on a regular grid [G].
*   An isovalue $T$ [G].
*   Camera parameters (view matrix, projection matrix, viewport dimensions $W \times H$) [G].

**Outputs:**
*   A set of 3D points with associated intensities, ready for direct rendering into the image buffer [S4, unofficial].

**Data Structures:**
*   **Voxel:** Defined by 8 corner scalar values and grid coordinates $(i, j, k)$ [G].
*   **Subcell:** A recursively subdivided voxel [G].
*   **Point Primitive:** A tuple $(x, y, z, \text{intensity})$ representing a surface point and its shading data [G].

**Steps:**

1.  **Identify Intersected Voxels:**
    Iterate through all voxels in the grid. A voxel intersects the isosurface if the isovalue $T$ lies between the minimum and maximum scalar values of its 8 corners [G].

2.  **Project to Image Space:**
    Project all cells intersected by the iso-surface to the image/screen space [S4, unofficial][S8].

3.  **Adaptive Subdivision:**
    *   If a projected voxel maps to a single pixel or smaller, render it as a single surface point [S8].
    *   If a cell projects to a larger area than a pixel, divide it into sub-cells [S4, unofficial].
    *   Subdivide each cell through which a surface passes into subcells, selecting the number of divisions such that the subcells project onto a single pixel on the image plane [S5, unofficial][S7, book].

4.  **Surface Point Generation:**
    For each leaf subcell that intersects the surface, project the intensity calculated for the intersection of the small cube and the surface onto the viewing plane, forming a gradient shaded representation of the object's 3D surface [S2, unofficial].

5.  **Gradient and Shading:**
    Calculate gradients using interpolation between the original cells after surface points are determined [S4, unofficial]. Calculate shading using the given gradient and render the image [S4, unofficial].

6.  **Rendering:**
    Render surface points into the image buffer directly using standard computer graphics hidden-surface removal algorithms [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dividing_cubes(volume, isovalue, width, height):
    """
    volume: 3D array of scalar values
    isovalue: float, the threshold for surface extraction
    width, height: int, viewport dimensions
    """
    points = []
    
    # Step 1: Identify intersected voxels
    for i in range(volume.shape[0] - 1):
        for j in range(volume.shape[1] - 1):
            for k in range(volume.shape[2] - 1):
                if intersects_surface(volume, i, j, k, isovalue):
                    process_voxel(i, j, k, volume, isovalue, width, height, points)
                    
    # Step 5: Calculate gradients and shading after points are determined
    for p, intensity in points:
        points[points.index((p, intensity))] = (p, intensity, compute_gradient(p, volume))
        
    return points

def intersects_surface(volume, i, j, k, isovalue):
    # Check if isovalue lies between min and max of 8 corners
    # Not given in the sources.
    vals = [volume[i][j][k], volume[i+1][j][k], volume[i][j+1][k], volume[i+1][j+1][k],
            volume[i][j][k+1], volume[i+1][j][k+1], volume[i][j+1][k+1], volume[i+1][j+1][k+1]]
    return min(vals) <= isovalue <= max(vals)

def process_voxel(i, j, k, volume, isovalue, width, height, points):
    # Step 2: Project voxel bounding box to screen
    corners = [
        (i, j, k), (i+1, j, k), (i, j+1, k), (i+1, j+1, k),
        (i, j, k+1), (i+1, j, k+1), (i, j+1, k+1), (i+1, j+1, k+1)
    ]
    screen_corners = [project_to_screen(c, width, height) for c in corners]
    projected_area = compute_screen_area(screen_corners)
    
    # Step 3: Check coverage
    if projected_area <= 1.0:
        # Step 4: Generate single point
        # Not given in the sources.
        center = (i + 0.5, j + 0.5, k + 0.5)
        intensity = volume[int(i)][int(j)][int(k)]
        points.append((center, intensity))
    else:
        # Subdivide into 8 subcells
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    ni = i + di * 0.5
                    nj = j + dj * 0.5
                    nk = k + dk * 0.5
                    process_voxel(ni, nj, nk, volume, isovalue, width, height, points)

def project_to_screen(point, width, height):
    # Standard perspective/orthographic projection to normalized device coordinates
    # Not given in the sources.
    return (point[0] * width, point[1] * height)

def compute_screen_area(screen_corners):
    xs = [c[0] for c in screen_corners]
    ys = [c[1] for c in screen_corners]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))

def compute_gradient(point, volume):
    # Interpolation between original cells after surface points are determined
    # Not given in the sources.
    i, j, k = point
    dx = volume[int(i)+1][int(j)][int(k)] - volume[int(i)-1][int(j)][int(k)]
    dy = volume[int(i)][int(j)+1][int(k)] - volume[int(i)][int(j)-1][int(k)]
    dz = volume[int(i)][int(j)][int(k)+1] - volume[int(i)][int(j)][int(k)-1]
    return (dx, dy, dz)
```

**Parameters:**
*   **Isovalue:** The threshold scalar value defining the surface [G].
*   **Subdivision Threshold:** The subdivision stops when subcells project onto a single pixel on the image plane [S5, unofficial][S7, book].
*   **Max Subdivision Depth:** Not given in the sources. [G] A practical implementation should limit depth to prevent infinite recursion in degenerate cases.

**Edge Cases and Pitfalls:**
*   **Void Data:** Void data is not gracefully handled by the algorithm and requires special cases if anticipated [S8].
*   **Amorphous Data:** Not well-suited for amorphous data that lacks thin surfaces suitable for isosurface visualization [S8].

## Subtopics

### Uniform Marching Cubes with Snapping
Uses fixed subdivision and snaps vertices to grid lines [G]. Choose when uniformity is required over screen-adaptivity [G]. [7468-uniform-marching-cubes-with-snapping.md]

### Smart Conversion
Converts existing meshes to optimized formats [G]. Choose when starting from a pre-existing mesh [G]. [7489-smart-conversion.md]

### Flying Edges
Uses edge-based traversal for faster extraction [G]. Choose for performance on large datasets where point primitives are not required [G]. [7520-flying-edges.md]

### Undeformed Space Ray Start via Deformed Hull Intersection
Handles deformed meshes [G]. Choose for non-rigid deformation scenarios [G]. [10141-undeformed-space-ray-start-via-deformed-hull-intersection.md]

### Cell Subdivision Isosurface Extraction
General subdivision approach. Dividing Cubes is a specific screen-adaptive variant [S2, unofficial]. [10502-cell-subdivision-isosurface-extraction.md]

### Analytic Marching
Uses analytic functions for intersection [G]. Choose for higher precision in smooth fields [G]. [12525-analytic-marching.md]

### GPU-Accelerated Metaball Isosurface Generation
Optimized for metaballs on GPU [G]. Choose for particle-based surfaces [G]. [12526-gpu-accelerated-metaball-isosurface-generation.md]

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Works faster than Marching Cubes even without rendering hardware and is parallelizable [S4, unofficial].
*   **Strengths:** Eliminates the scan conversion step of Marching Cubes [S2, unofficial]. Avoids superfluous triangles [S4, unofficial]. Limited by display resolution rather than dataset resolution [S3, unofficial].
*   **Limitations:** Void data is not gracefully handled [S8]. Not suitable for amorphous data [S8].
*   **When to Use:** Dense datasets where Marching Cubes yields polygons smaller than pixel size [S3, unofficial].
*   **When Not to Use:** Amorphous data lacking thin surfaces [S8].

## Background
Dividing Cubes was developed as an extension to Marching Cubes to overcome the problem of superfluous triangles [S4, unofficial]. It was introduced as a screen-adaptive surface rendering algorithm [S5, unofficial][S7, book]. The method was designed to eliminate the scan conversion step of Marching Cubes by projecting cells to image space and rendering surface points directly [S2, unofficial][S4, unofficial]. It is particularly useful for dense datasets where the number of triangles becomes excessive [S3, unofficial].

## Sources
[S1] An Overview of Rendering from Volume Data --- including Surface and Volume Rendering, https://core.ac.uk/download/63614.pdf, fetched 2026-10-30 (unofficial)
[S2] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S3] DTIC ADA296601: An Investigation of the Parallel Implementation of Two Volume Visualization Techniques on the nCUBE 2., https://archive.org/details/DTIC_ADA296601, fetched 2026-10-26 (unofficial)
[S4] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S5] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S6] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S7] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S8] 3.4 Pitfalls, https://kev.pulo.com.au/sv3/sv3_1999_assignment1/node15.html, fetched 2026-10-30
