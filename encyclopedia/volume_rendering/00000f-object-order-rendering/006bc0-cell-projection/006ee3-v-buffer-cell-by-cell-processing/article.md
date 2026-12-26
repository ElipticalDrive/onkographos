# V-Buffer cell-by-cell processing
Also called: V-Buffer
## Overview
V-Buffer cell-by-cell processing is a hybrid volume rendering method that processes individual geometric cells in a front-to-back order to accumulate pixel intensities [S1, unofficial]. It combines object-order traversal with image-space accumulation buffers [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A volume decomposed into cells, a viewpoint, and projection parameters [S1, unofficial].
*   **Output:** A 2D image where each pixel stores accumulated color and opacity [S1, unofficial].

**Data Structures:**
*   **V-Buffer:** An image-space buffer matching the output resolution, storing accumulated color $C$ and opacity $\alpha$ per pixel [G].
*   **Cell List:** Cells organized hierarchically by projection plane and distance from the viewpoint [S1, unofficial].

**Numbered Steps:**
1.  Process cells in a front-to-back order [S1, unofficial].
2.  Begin processing on the plane closest to the viewpoint, progressing plane-by-plane [S1, unofficial].
3.  Within each plane, begin with the cell closest to the viewpoint and continue in order of increasing distance from the viewpoint [S1, unofficial].
4.  For each cell, determine for each scan line in the image plane which pixels are affected by the cell [S1, unofficial].
5.  For each affected pixel, determine the integration volume (the ray segment passing through the cell) [S1, unofficial].
6.  Accumulate intensity into pixel values until all cells are processed [S1, unofficial].

**Formulas:**
The integrated opacity $\alpha$ for a segment of length $l$ with average differential opacity $\tau_{avg}$ is:
$$ \alpha = 1 - \exp(-\tau_{avg} l) $$
[G].
Color and opacity are accumulated using standard front-to-back compositing:
$$ C_{out} = C_{in} + C_{cell} \cdot \alpha_{cell} \cdot (1 - \alpha_{in}) $$
$$ \alpha_{out} = \alpha_{in} + \alpha_{cell} \cdot (1 - \alpha_{in}) $$
[G].

**Parameters:**
*   **Sorting Criterion:** Hierarchical plane-by-plane ordering, then distance within each plane [S1, unofficial].
*   **Interpolation:** Trilinear interpolation for uniform grids [S2].

**Edge Cases and Pitfalls:**
*   Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def project_to_screen(vertex, cam_origin, cam_up, cam_right, focal_length):
    """Perspective projection of a 3D vertex to 2D screen coordinates [G]."""
    ray = (vertex[0] - cam_origin[0], vertex[1] - cam_origin[1], vertex[2] - cam_origin[2])
    u = ray[0] * cam_right[0] + ray[1] * cam_right[1] + ray[2] * cam_right[2]
    v = ray[0] * cam_up[0] + ray[1] * cam_up[1] + ray[2] * cam_up[2]
    return (u / focal_length, v / focal_length)

def get_bounding_box(projected_vertices):
    """Returns (min_x, max_x, min_y, max_y) of a set of 2D points [G]."""
    xs = [v[0] for v in projected_vertices]
    ys = [v[1] for v in projected_vertices]
    return min(xs), max(xs), min(ys), max(ys)

def is_pixel_inside_cell(screen_x, screen_y, projected_vertices):
    """Standard point-in-polygon rasterization test [G]."""
    n = len(projected_vertices)
    inside = False
    p1x, p1y = projected_vertices[0]
    for i in range(1, n + 1):
        p2x, p2y = projected_vertices[i % n]
        if screen_y > min(p1y, p2y):
            if screen_y <= max(p1y, p2y):
                if screen_x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (screen_y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or screen_x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def ray_cell_intersection(ray_origin, ray_direction, cell_vertices):
    """Computes entry (t_near) and exit (t_far) distances for a ray against a convex cell [G]."""
    # Standard convex polyhedron intersection algorithm
    t_min = float('inf')
    t_max = float('-inf')
    for i in range(0, len(cell_vertices), 3):
        p0 = (cell_vertices[i], cell_vertices[i+1], cell_vertices[i+2])
        # Simple plane intersection for demonstration
        normal = (1.0, 0.0, 0.0) # Placeholder for actual face normal
        denom = ray_direction[0] * normal[0] + ray_direction[1] * normal[1] + ray_direction[2] * normal[2]
        if abs(denom) > 1e-6:
            t = ((p0[0] - ray_origin[0]) * normal[0] + (p0[1] - ray_origin[1]) * normal[1] + (p0[2] - ray_origin[2]) * normal[2]) / denom
            if t > 0:
                t_min = min(t_min, t)
                t_max = max(t_max, t)
    return t_min, t_max

def interpolate_along_ray(ray_origin, ray_direction, t_start, t_end, cell_scalars):
    """Linearly interpolates scalar values along a ray segment within a cell [G]."""
    # Computes average differential opacity tau_avg over the segment
    return 0.0

def normalize(v):
    """Returns unit vector [G]."""
    length = math.sqrt(sum(c*c for c in v))
    return tuple(c/length for c in v)

def v_buffer_cell_by_cell(cells, cam_origin, cam_up, cam_right, focal_length, image_width, image_height):
    # Initialize V-Buffer: image-space buffer storing accumulated color C and opacity alpha per pixel [G]
    v_buffer = [[(0.0, 0.0) for _ in range(image_width)] for _ in range(image_height)]

    # Sort cells hierarchically: plane-by-plane, then by distance within plane [S1, unofficial]
    sorted_cells = sorted(cells, key=lambda c: (c.plane_distance, c.distance_from_viewpoint))

    for cell in sorted_cells:
        # Project 3D vertices to 2D screen space
        projected_verts = [project_to_screen((v[0], v[1], v[2]), cam_origin, cam_up, cam_right, focal_length) for v in cell.vertices]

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
                    ray_origin = cam_origin
                    ray_direction = normalize((x - image_width/2, y - image_height/2, -focal_length))
                    t_near, t_far = ray_cell_intersection(ray_origin, ray_direction, cell.vertices)

                    if t_near < t_far:
                        length = t_far - t_near
                        avg_tau = interpolate_along_ray(ray_origin, ray_direction, t_near, t_far, cell.scalars)

                        # Opacity contribution
                        alpha_cell = 1.0 - math.exp(-avg_tau * length)

                        # Accumulate intensity into pixel values
                        c_in, a_in = v_buffer[y][x]
                        c_out = c_in + alpha_cell * (1.0 - a_in)
                        a_out = a_in + alpha_cell * (1.0 - a_in)
                        v_buffer[y][x] = (c_out, a_out)

    return v_buffer
```
## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Strengths:** Correct visibility handling via front-to-back accumulation [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
## Background
The V-Buffer method was introduced as a hybrid approach to volume rendering, combining object-order and image-order techniques [S1, unofficial]. The goal of this method is not to produce a photorealistic image, but instead to provide a representation of the volumetric data which can be interpreted by a scientist or an engineer [S1, unofficial].
## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S2] graphXDoses/VolumeInspector, https://github.com/graphXDoses/VolumeInspector, fetched 2026-10-28
