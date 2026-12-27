# Polygon Backface Culling & Projection

Also called: Polygon Projection

## Overview
Polygon Backface Culling & Projection is a geometric preprocessing stage within polygon-based scan conversion that filters out polygons facing away from the camera and maps 3D vertices to 2D screen coordinates [S1, unofficial][S2, unofficial]. It builds on [Polygon-based scan conversion](21074-polygon-based-scan-conversion.md) by applying object-order culling and projection before rasterization.

## How it works
**Data Structures:** Each polygon object stores the following fields [S1, unofficial]:
- `vertexes`: Array of 3D vectors.
- `normal`: 3D vector (normalized plane normal).
- `projectX`: Integer array (screen X coordinates of vertices).
- `projectY`: Integer array (screen Y coordinates of vertices).
- `projectC`: 3D vector (projected center point).
- `projectN`: 3D vector (projected normal line).
- `lighting`: Double (precomputed lighting value).
- `distance`: Double (distance from camera).

**Steps:**

1.  **Recompute Normal:** Calculate the plane normal from the polygon's vertices and normalize it [S1, unofficial].
    $$ \mathbf{n} = \text{normalize}(\text{Plane}(\text{vertices}).\text{normal}) $$

2.  **Backface Culling Test:** Compute the view vector from the first vertex to the camera position [S1, unofficial]. Discard the polygon if it faces away or is parallel to the view [S1, unofficial][S2, unofficial].
    $$ \mathbf{v}_{\text{view}} = \mathbf{p}_{\text{camera}} - \mathbf{p}_0 $$
    $$ \text{if } \mathbf{n} \cdot \mathbf{v}_{\text{view}} \ge 0 \text{, discard polygon.} $$
    *Note: [S2, unofficial] specifies discarding if $\le 0$, which implies a different normal winding convention (e.g., inward-facing normals). The implementation must match the winding order of the mesh generator [G].*

3.  **Project Center:** Project the polygon's center point into camera space [S1, unofficial].
    $$ \mathbf{c}_{\text{proj}} = \text{project}(\text{center}, \text{camera}) $$
    If the depth $z$ of the projected center is greater than $0.5$, discard the polygon [S1, unofficial].

4.  **Map Center to Screen:** Convert the projected center to screen coordinates [S1, unofficial].
    $$ x_{\text{screen}} = \frac{\text{Window.width}}{2} - \text{viewFocus.x} + \mathbf{c}_{\text{proj}}.x \times \text{zoom} $$
    $$ y_{\text{screen}} = \frac{\text{Window.height}}{2} - \text{viewFocus.y} + \mathbf{c}_{\text{proj}}.y \times \text{zoom} $$

5.  **Project Vertices:** Loop over all vertices of the polygon [S1, unofficial]:
    a. Project each vertex to camera space.
    b. If the projected $z < 0$, discard the polygon (behind camera) [S1, unofficial].
    c. Map to screen coordinates:
    $$ \text{projectX}[i] = \left\lfloor \frac{\text{Window.width}}{2} - \text{viewFocus.x} + \mathbf{v}_{\text{proj}}.x \times \text{zoom} \right\rfloor $$
    $$ \text{projectY}[i] = \left\lfloor \frac{\text{Window.height}}{2} - \text{viewFocus.y} + \mathbf{v}_{\text{proj}}.y \times \text{zoom} \right\rfloor $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def project_and_cull_polygon(polygon, camera, window_width, window_height, view_focus, zoom):
    # 1. Recompute Normal
    v0, v1, v2 = polygon.vertexes[0], polygon.vertexes[1], polygon.vertexes[2]
    e1 = [v1[k] - v0[k] for k in range(3)]
    e2 = [v2[k] - v0[k] for k in range(3)]
    normal = [e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0]]
    mag = (normal[0]**2 + normal[1]**2 + normal[2]**2)**0.5
    if mag == 0: return None
    normal = [n/mag for n in normal]

    # 2. Backface Culling
    p0 = polygon.vertexes[0]
    view_vector = [camera.position[k] - p0[k] for k in range(3)]
    if sum(normal[k]*view_vector[k] for k in range(3)) >= 0: return None

    # 3. Project Center
    center = [sum(v[k] for v in polygon.vertexes)/len(polygon.vertexes) for k in range(3)]
    # Evidence uses project(player); simplified to translation for demo context [G]
    center_proj = [center[k] - camera.position[k] for k in range(3)]
    if center_proj[2] > 0.5: return None

    # 4. Map Center to Screen
    project_c_x = (window_width / 2.0 - view_focus[0]) + center_proj[0] * zoom
    project_c_y = (window_height / 2.0 - view_focus[1]) + center_proj[1] * zoom

    # 5. Project Vertices
    projected_vertices = []
    for idx, vertex in enumerate(polygon.vertexes):
        v_proj = [vertex[k] - camera.position[k] for k in range(3)]
        if v_proj[2] < 0: return None
        sx = int((window_width / 2.0 - view_focus[0]) + v_proj[0] * zoom)
        sy = int((window_height / 2.0 - view_focus[1]) + v_proj[1] * zoom)
        projected_vertices.append((sx, sy))

    return {
        'vertexes': polygon.vertexes,
        'normal': normal,
        'projectX': [v[0] for v in projected_vertices],
        'projectY': [v[1] for v in projected_vertices],
        'projectC': (project_c_x, project_c_y, center_proj[2]),
        'projectN': None, # Not computed in the source snippet [G]
        'lighting': 0.0, # Not given in the sources.
        'distance': (center_proj[0]**2 + center_proj[1]**2 + center_proj[2]**2)**0.5
    }
```

**Edge Cases and Pitfalls:**
- **Degenerate Triangles:** If the face normal has zero length (collinear vertices), normalization fails. [S2, unofficial] explicitly checks `length_squared(face_normal) > 0.0f` before normalizing to avoid division by zero.
- **Winding Order:** The sign of the dot product test depends on the winding order of the vertices (CW vs CCW) and whether normals point inward or outward. [S1, unofficial] and [S2, unofficial] use opposite thresholds (`>= 0` vs `<= 0`), indicating different conventions. The implementation must match the winding order of the mesh generator [G].
- **Precision:** Screen coordinate mapping uses integer truncation (`int()`), which may cause slight shifts in polygon position compared to floating-point rasterization [G].

## Subtopics

### Polygon Backface Culling
A specific optimization step that discards triangles facing away from the camera by computing the face normal and comparing it with the view vector [S2, unofficial]. Pitfall: Degenerate triangles with zero area must be skipped to prevent division by zero during normalization [S2, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources. [S1, unofficial][S2, unofficial]
**Memory Complexity:** Not given in the sources. [S1, unofficial][S2, unofficial]
**Performance:** Not given in the sources. [S1, unofficial][S2, unofficial]
**Strengths:** Not given in the sources. [S1, unofficial][S2, unofficial]
**Limitations:** Not given in the sources. [S1, unofficial][S2, unofficial]

## Background
Originated in early voxel engine implementations and terrain rendering demos, specifically noted in the AlmondVoxel project's switch to marching cubes and the Gorman Voxel Engine [S1, unofficial][S2, unofficial].

## Sources
[S1] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
[S2] Switch terrain demo to marching cubes and tighten meshing, https://github.com/Autodidac/AlmondVoxel/pull/12/commits/934fd0b706ae7f1b2b12920814a58b35060e25cc, fetched 2026-11-08 (unofficial)
