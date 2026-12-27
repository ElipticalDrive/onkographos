# Frustum Clipping (Sutherland-Hodgman)


## Overview
This method clips a transformed 3D polygon (specifically a quad) against the view frustum planes using the Sutherland-Hodgman algorithm [S1, unofficial]. It serves as the geometry generation step in object-order volume rendering, ensuring only visible geometry is rasterized [S1, unofficial]. It differs from sibling methods by operating on the full 3D clip space coordinates before projection to screen space, handling the near, far, and depth-axis boundaries explicitly [S1, unofficial].

## How it works
**Inputs:**
- A list of 3D vertices representing a polygon (quad) [S1, unofficial].
- View and projection matrices [S1, unofficial].
- A normal index for backface culling [S1, unofficial].

**Outputs:**
- A list of clipped polygons (list of lists of vertices) that lie within the frustum [S1, unofficial].

**Data Structures:**
- `world_vertex_cache`: Dictionary mapping original vertex tuples to their view-space transformed coordinates [S1, unofficial].
- `clip_vertex_cache`: Dictionary mapping view-space vertex tuples to their clip-space transformed coordinates [S1, unofficial].
- `clipped_polygon`: List of vertices in clip space [S1, unofficial].

**Steps:**
1. **World to View Transformation:** For each vertex in the input polygon, compute the view-space position using the view matrix [S1, unofficial]. Cache results to avoid redundant calculations [S1, unofficial].
2. **Backface Culling:** In view space, compute the surface normal using the cross product of two edge vectors [S1, unofficial]. If the dot product of the normal and the first vertex position is less than or equal to zero, the face is back-facing and is discarded [S1, unofficial].
3. **View to Clip Transformation:** For each vertex in the surviving polygon, compute the clip-space position using the projection matrix [S1, unofficial]. Cache results [S1, unofficial].
4. **Frustum Clipping:** Apply the Sutherland-Hodgman algorithm sequentially against three clipping planes defined by the clip-space axes [S1, unofficial].
    - **Near Plane (Axis 0):** Clip against the plane where the x-coordinate is tested against the homogeneous weight [S1, unofficial].
    - **Far Plane (Axis 1):** Clip against the plane where the y-coordinate is tested against the homogeneous weight [S1, unofficial].
    - **Depth Axis (Axis 2):** Clip against the plane where the z-coordinate is tested against the homogeneous weight [S1, unofficial].
5. **Intersection Calculation:** When an edge crosses a clipping plane, compute the intersection point and weight using linear interpolation [S1, unofficial].

**Formulas:**
- **View Transformation:** $V_{view} = M_{view} \times V_{world}$ [S1, unofficial].
- **Clip Transformation:** $V_{clip} = M_{proj} \times V_{view}$ [S1, unofficial].
- **Inside Test:** A vertex is inside if $c_{curr} \le w_{curr}$, where $c$ is the component corresponding to the clipping axis and $w$ is the homogeneous weight [S1, unofficial].
- **Intersection Parameter:**
  $$t = \frac{w_{prev} - c_{prev}}{(w_{prev} - c_{prev}) - (w_{curr} - c_{curr})}$$
  Where $w_{prev}, c_{prev}$ are the weight and clipped component of the previous vertex, and $w_{curr}, c_{curr}$ are those of the current vertex [S1, unofficial].
- **Intersection Point:**
  $$P_{int} = P_{prev} + t \times (P_{curr} - P_{prev})$$
  $$w_{int} = w_{prev} + t \times (w_{curr} - w_{prev})$$ [S1, unofficial].

**Parameters:**
- `W_CLIPPING_PLANE`: Defined as `0.0001` in the source code but is not used in the core clipping logic shown [S1, unofficial].

**Pitfalls:**
- **Far Plane Skipping:** The source code explicitly skips clipping against the far plane in some contexts (`if polygon and axis not in [2] : # don't clip to far plane`), which may cause geometry to be rendered beyond the intended depth range [S1, unofficial].
- **Division by Zero:** During screen space conversion, if $w=0$, it is clamped to `0.00001` to prevent division by zero [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mat_vec_mul(matrix, vec):
    """Standard 4x4 matrix-vector multiplication."""
    return [sum(matrix[i][j] * vec[j] for j in range(4)) for i in range(4)]

def clip_polygon(vertices, axis_index):
    """
    Clips a polygon against a single plane using Sutherland-Hodgman.
    axis_index: 0 for near, 1 for far, 2 for depth.
    """
    if not vertices:
        return []
    clipped = []
    prev = vertices[-1]
    for curr in vertices:
        c_prev = prev[0][axis_index]
        w_prev = prev[1]
        c_curr = curr[0][axis_index]
        w_curr = curr[1]

        curr_inside = c_curr <= w_curr
        prev_inside = c_prev <= w_prev

        if curr_inside:
            if not prev_inside:
                differ = w_prev - c_prev
                denom = differ - (w_curr - c_curr)
                t = differ / denom if denom != 0 else 0.0
                int_pos = prev[0] + t * (curr[0] - prev[0])
                int_w = w_prev + t * (w_curr - w_prev)
                clipped.append((int_pos, int_w))
            clipped.append(curr)
        elif prev_inside:
            differ = w_prev - c_prev
            denom = differ - (w_curr - c_curr)
            t = differ / denom if denom != 0 else 0.0
            int_pos = prev[0] + t * (curr[0] - prev[0])
            int_w = w_prev + t * (w_curr - w_prev)
            clipped.append((int_pos, int_w))
        prev = curr
    return clipped

def frustum_clip(quad, view_matrix, projection_matrix):
    """
    Full frustum clipping pipeline.
    """
    transformed_view = []
    for vertex in quad:
        transformed_view.append(mat_vec_mul(view_matrix, vertex))

    v0 = transformed_view[0][0]
    line1 = transformed_view[1][0] - v0
    line2 = transformed_view[2][0] - v0
    normal = line1.cross(line2)
    if normal.dot(v0) > 0:
        return []

    transformed_clip = []
    for vertex in transformed_view:
        transformed_clip.append(mat_vec_mul(projection_matrix, vertex))

    clipped = clip_polygon(transformed_clip, 0)
    clipped = clip_polygon(clipped, 1)
    clipped = clip_polygon(clipped, 2)
    return clipped
```

## Operating characteristics
- **Time Complexity:** $O(V \cdot P)$, where $V$ is the number of vertices and $P$ is the number of clipping planes (3 in this implementation) [G].
- **Memory Complexity:** $O(V)$ for storing the clipped polygon [G].
- **Strengths:** Simple to implement; robust for convex polygons [G].
- **Limitations:** The specific implementation relies on a non-standard coordinate system interpretation (axis 0 for near, axis 1 for far) [S1, unofficial]. The explicit skipping of far plane clipping in some code paths is a significant limitation for standard frustum culling [S1, unofficial].

## Background
This implementation is derived from a specific 3D voxel renderer project [S1, unofficial]. It adapts the classic Sutherland-Hodgman algorithm to a custom rendering pipeline that uses a specific view/projection matrix setup and a custom vertex caching mechanism [S1, unofficial].

## Sources
[S1] Jet-omnivore/3d-Voxel-renderer, https://github.com/Jet-omnivore/3d-Voxel-renderer, fetched 2026-11-08 (unofficial)
