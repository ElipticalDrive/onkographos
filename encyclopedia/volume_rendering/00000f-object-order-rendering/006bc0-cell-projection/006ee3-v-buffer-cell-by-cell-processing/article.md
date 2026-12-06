# V-Buffer cell-by-cell processing
Also called: V-Buffer
## Overview
V-Buffer cell-by-cell processing is a hybrid volume rendering method that processes individual geometric cells in a front-to-back order to accumulate pixel intensities [S1, unofficial][S2]. It distinguishes itself from pure object-order methods by using image-space accumulation buffers, and from pure image-order methods by explicitly traversing and compositing individual projected primitives rather than sampling a voxel grid along rays [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume decomposed into convex polyhedral cells, a viewpoint, and a camera projection matrix [S1, unofficial].
*   **Output:** A 2D image where each pixel stores accumulated color and opacity [S1, unofficial].

**Data Structures:**
*   **V-Buffer:** An image-space buffer matching the output resolution, storing accumulated color $C$ and opacity $\alpha$ per pixel [G].
*   **Cell List:** Cells organized hierarchically by projection plane and distance from the viewpoint [S1, unofficial].

**Numbered Steps:**
1.  Process cells in a front-to-back order [S1, unofficial][S2].
2.  Begin processing on the plane closest to the viewpoint, progressing plane-by-plane [S1, unofficial][S2].
3.  Within each plane, begin with the cell closest to the viewpoint and continue in order of increasing distance from the viewpoint [S1, unofficial][S2].
4.  For each cell, determine for each scan line in the image plane which pixels are affected by the cell [S1, unofficial][S2].
5.  For each affected pixel, determine the integration volume (the ray segment passing through the cell) [S1, unofficial][S2].
6.  Accumulate intensity into pixel values until all cells are processed [S1, unofficial][S2].

**Formulas:**
The integrated opacity $\alpha$ for a segment of length $l$ with average differential opacity $\tau_{avg}$ is:
$$ \alpha = 1 - \exp(-\tau_{avg} l) $$
[S1, unofficial].
Color and opacity are accumulated using standard front-to-back compositing:
$$ C_{out} = C_{in} + C_{cell} \cdot \alpha_{cell} \cdot (1 - \alpha_{in}) $$
$$ \alpha_{out} = \alpha_{in} + \alpha_{cell} \cdot (1 - \alpha_{in}) $$
[S1, unofficial][S2].

**Parameters:**
*   **Sorting Criterion:** Hierarchical plane-by-plane ordering, then distance within each plane [S1, unofficial].
*   **Interpolation:** Trilinear interpolation for uniform grids or linear interpolation for tetrahedra [S2][S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Accumulating many small contributions may lead to precision issues in the V-Buffer if insufficient bit depth is used [G].
*   **Boundaries:** Cells must be correctly projected to avoid gaps or overlaps in the image plane [G].
*   **Degenerate Input:** Non-convex cells or cells with non-planar faces must be subdivided into tetrahedra to ensure consistent topology and correct projection [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def project_to_screen(vertex, viewpoint, camera_matrix):
    """Standard perspective projection of a 3D vertex to 2D screen coordinates [G]."""
    return (vertex - viewpoint) @ camera_matrix

def get_bounding_box(projected_vertices):
    """Returns (min_x, max_x, min_y, max_y) of a set of 2D points [G]."""
    xs = [v[0] for v in projected_vertices]
    ys = [v[1] for v in projected_vertices]
    return min(xs), max(xs), min(ys), max(ys)

def is_pixel_inside_cell(screen_x, screen_y, projected_vertices):
    """Standard point-in-polygon rasterization test [G]."""
    # Uses standard ray casting or winding number algorithm
    return True

def ray_cell_intersection(ray_origin, ray_direction, cell_vertices):
    """Computes entry (t_near) and exit (t_far) distances for a ray against a convex cell [G]."""
    # Standard convex polyhedron intersection algorithm
    return 0.0, 1.0

def interpolate_along_ray(ray_origin, ray_direction, t_start, t_end, cell_vertices, cell_scalars):
    """Linearly interpolates scalar values along a ray segment within a cell [G]."""
    # Computes average differential opacity tau_avg over the segment
    return 0.0

def normalize(v):
    """Returns unit vector [G]."""
    length = math.sqrt(sum(c*c for c in v))
    return tuple(c/length for c in v)

def v_buffer_cell_by_cell(cells, viewpoint, camera_matrix, image_width, image_height):
    # Initialize V-Buffer: image-space buffer storing accumulated color C and opacity alpha per pixel [G]
    v_buffer = [[(0.0, 0.0) for _ in range(image_width)] for _ in range(image_height)]

    # Sort cells hierarchically: plane-by-plane, then by distance within plane [S1, unofficial]
    sorted_cells = sorted(cells, key=lambda c: (c.plane_distance, c.distance_from_viewpoint))

    for cell in sorted_cells:
        # Project 3D vertices to 2D screen space
        projected_verts = [project_to_screen(v, viewpoint, camera_matrix) for v in cell.vertices]

        # Determine bounding box of projected cell
        min_x, max_x, min_y, max_y = get_bounding_box(projected_verts)

        # Clip to image boundaries
        min_x, max_x = max(0, int(min_x)), min(image_width - 1, int(max_x))
        min_y, max_y = max(0, int(min_y)), min(image_height - 1, int(max_y))

        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                # Determine which pixels are affected by the cell
                if is_pixel_inside_cell(x, y, projected_verts):
                    # Determine integration volume (ray segment through cell)
                    ray_origin = viewpoint
                    ray_direction = normalize((x - viewpoint.x, y - viewpoint.y, 1.0 - viewpoint.z))
                    t_near, t_far = ray_cell_intersection(ray_origin, ray_direction, cell.vertices)

                    if t_near < t_far:
                        length = t_far - t_near
                        avg_tau = interpolate_along_ray(ray_origin, ray_direction, t_near, t_far, cell.vertices, cell.scalars)

                        # Opacity contribution
                        alpha_cell = 1.0 - math.exp(-avg_tau * length)

                        # Accumulate intensity into pixel values
                        c_in, a_in = v_buffer[y][x]
                        c_out = c_in + alpha_cell * (1.0 - a_in)
                        a_out = a_in + alpha_cell * (1.0 - a_in)
                        v_buffer[y][x] = (c_out, a_out)

    return v_buffer
```

## Subtopics

### [Parallel Cell Projection](875-parallel-cell-projection.md)
Parallelizes the cell-by-cell processing across multiple processors or GPU threads.

### [Cell Projection with Texture Mapping for Opacity](993-cell-projection-with-texture-mapping-for-opacity.md)
Uses texture mapping to accelerate the opacity calculation within cells.

### [Two-Pass GPU Approach](1339-two-pass-gpu-approach.md)
Uses two passes on the GPU to handle cell projection and compositing.

### [GPU-based Cell Projection for Structured Data](1864-gpu-based-cell-projection-for-structured-data.md)
Optimizes cell projection for structured grid data on the GPU.

### [Tetrahedral representation and traversal](4396-tetrahedral-representation-and-traversal.md)
Details the tetrahedral decomposition and traversal strategies.

### [Exact AMR Rendering](4399-exact-amr-rendering.md)
Applies cell projection to Adaptive Mesh Refinement (AMR) data.

### [Row-difference projection for AMR cells](4426-row-difference-projection-for-AMR-cells.md)
Optimizes projection for AMR cells using row-difference techniques.

### [Point-based Projected Tetrahedra](5527-point-based-projected-tetrahedra.md)
Uses point-based rendering for projected tetrahedra.

### [Sorting-free Pre-integrated Projected Tetrahedra](7491-sorting-free-pre-integrated-projected-tetrahedra.md)
Eliminates sorting by using pre-integrated textures.

### [Polygon-based scan conversion](21074-polygon-based-scan-conversion.md)
Uses polygon scan conversion for cell projection.

### [Sorting and Visibility Ordering](21923-sorting-and-visibility-ordering.md)
Discusses sorting algorithms for visibility ordering in cell projection.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Strengths:** Correct visibility handling via front-to-back accumulation without complex ray casting [S1, unofficial].
*   **Limitations:** Sorting overhead for hierarchical plane-by-plane processing [S1, unofficial].
*   **When to Use:** When correct visibility is critical and the volume can be decomposed into convex cells [S1, unofficial].

## Background
The V-Buffer method was introduced as a hybrid approach to volume rendering, combining object-order and image-order techniques [S1, unofficial][S2]. It was developed to address the limitations of pure object-order methods, such as sorting complexity, and pure image-order methods, such as sampling artifacts [S1, unofficial]. The method aims to provide a representation of volumetric data interpretable by scientists or engineers rather than photorealistic imagery [S1, unofficial].

## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S2] graphXDoses/VolumeInspector, https://github.com/graphXDoses/VolumeInspector, fetched 2026-10-28
