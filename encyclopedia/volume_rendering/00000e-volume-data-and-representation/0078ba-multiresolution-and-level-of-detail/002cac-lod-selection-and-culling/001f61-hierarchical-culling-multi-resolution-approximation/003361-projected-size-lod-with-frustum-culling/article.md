# Projected Size LOD with Frustum Culling

Also called: Dynamic Projected Size LOD, Surface Display with View Frustum Culling and Projected Size LOD

## Overview
This method selects the Level of Detail (LOD) for hierarchical volume data by combining view frustum culling with a projected size threshold to limit geometric complexity [S1]. It solves the problem of excessive triangle counts at leaf levels of a cell hierarchy by pruning cells that are either outside the view frustum or too small to contribute meaningfully to the screen image [S1]. It sets itself apart from its siblings, such as [Coarse Floor Rendering](5760-coarse-floor-rendering.md), by dynamically adjusting the minimum projected size threshold based on frame timing to maintain a target framerate, rather than relying on a static user-defined constant [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A hierarchical cell structure (e.g., octree) representing the volume data; camera parameters (position, projection matrix); target framerate or display time budget [S1].
*   **Output:** A set of surface elements (triangles) from the hierarchy to be rendered [S1].

**Data Structures:**
The hierarchy consists of nodes (cells). Each cell contains:
*   `center`: 3D position of the cell center [G].
*   `size`: Extent or radius of the cell [G].
*   `children`: References to child cells (if not a leaf) [G].
*   `surface_element`: The geometric representation (e.g., triangles) at the current resolution [S1].

**Steps:**

1.  **Frustum Culling:** Test the bounding volume of the current cell against the view frustum [S1]. If the cell is completely outside the frustum, prune it and do not visit its children [S1].
2.  **Projected Size Estimation:** For each cell inside the frustum, compute an estimated projected size on the screen [S1]. This is derived from the cell's physical size and the distance from the cell's center to the screen projection plane [S1]. Let $S$ be the cell size and $d$ be the distance to the projection plane. The projected size $P$ is proportional to $S/d$ [S1]. A specific pixel threshold $T_{min}$ is used for comparison [S1].
3.  **LOD Selection:** Compare the estimated projected size $P$ against the dynamic minimum projected size threshold $T_{min}$ [S1]. If $P < T_{min}$, the cell is too small, stop exploring children, and render the `surface_element` of the current cell [S1]. If $P \ge T_{min}$, the cell is significant, and visit its children recursively [S1].
4.  **Dynamic Adjustment of $T_{min}$:** Adjust $T_{min}$ frame-by-frame to maintain a target framerate [S1]. Measure the time spent rendering the previous frame, $t_{render}$ [S1]. Calculate the difference from the desired display time, $\Delta t = t_{render} - t_{target}$ [S1]. Update $T_{min}$ by weighting its growth factor with the cube of $\Delta t$, minimizing influence when near the goal and emphasizing it when far, while preserving the sign of $\Delta t$ [S1]. If the user is idle, progressively reduce $T_{min}$ towards zero to allow full detail [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def distance_to_projection_plane(center, camera):
    # Standard graphics operation: distance from point to camera's projection plane
    view_dir = camera.view_direction
    to_center = center - camera.position
    return max(1e-6, dot(view_dir, to_center))

def render_hierarchy(cell, frustum, camera, target_time, current_time_budget):
    # Step 1: Frustum Culling
    if not cell.is_inside_frustum(frustum):
        return []

    # Step 2: Projected Size Estimation
    dist = distance_to_projection_plane(cell.center, camera)
    projected_size = cell.size / dist

    # Step 3: LOD Selection
    if projected_size < global_min_projected_size:
        return cell.surface_element

    # Cell is large enough, recurse to children
    triangles = []
    for child in cell.children:
        triangles.extend(render_hierarchy(child, frustum, camera, target_time, current_time_budget))
    return triangles

def update_min_projected_size(render_time, target_time, is_idle):
    global global_min_projected_size

    if is_idle:
        # Reduce limit projected size close to zero when idle
        global_min_projected_size *= 0.9
        if global_min_projected_size < 1e-6:
            global_min_projected_size = 0
        return

    # Calculate difference
    delta_t = render_time - target_time

    # Weight the growing factor by the third power of the difference, keeping sign
    # This emphasizes error when far from goal and minimizes when near
    weight = delta_t * (delta_t ** 2)

    # Update threshold
    # Note: Exact growth factor constant is not specified in sources [G]
    global_min_projected_size *= (1.0 + weight)
```

**Parameters:**
*   **Minimum Projected Size ($T_{min}$):** A global threshold controlling the number of displayed cells [S1]. Initially user-editable, then dynamically adjusted [S1]. Typical value: Not given in the sources [S1].
*   **Target Display Time:** The desired time per frame to maintain the target framerate [S1].

**Edge Cases and Pitfalls:**
*   **Idle State:** If the user is idle, the threshold must decay to zero to restore full detail; failure to do so results in permanently coarsened geometry [S1].
*   **Zooming:** Static thresholds cause poor or over-populated models when zooming in or out; dynamic adjustment mitigates this [S1].
*   **Precision:** The use of the third power of the time difference can lead to rapid oscillations if the frame time fluctuates significantly around the target [S1].

## Subtopics

### [Block-based Terrain LOD with Transition Meshes](23888-block-based-terrain-lod-with-transition-meshes.md)
A rendering technique using an octree of $16 \times 16 \times 16$ cell blocks to manage terrain Level of Detail (LOD), where each level corresponds to a separate mesh resolution. It solves the problem of seamless stitching between meshes of different resolutions by using transition cells and dual-vertex boundary positions. It sets itself apart from simple distance-based LOD by explicitly managing geometric continuity at block boundaries through conditional rendering of transition meshes.

## Operating characteristics
*   **Time Complexity:** Proportional to the number of visible cells that exceed the projected size threshold [S1]. Frustum culling reduces the search space significantly for small features [S1].
*   **Memory Complexity:** Depends on the hierarchy depth and the number of active nodes [S1]. Leaf nodes store surface elements [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Strengths:** Efficiently prunes invisible cells; dynamically adapts to user interaction and zoom level; maintains target framerate [S1].
*   **Limitations:** Requires a hierarchical structure; dynamic adjustment may cause visual popping if not smoothed [S1].
*   **When to use:** Interactive volume sculpting or editing where framerate stability is critical and the model may be large [S1].
*   **When not to use:** Static scenes where pre-computed LOD is preferred; scenes with very small features that require high detail regardless of distance [S1].

## Background
Originating from the work on Resolution Adaptive Volume Sculpting, this method was developed to address the issue of excessive triangle counts at the leaf level of a cell hierarchy during interactive editing [S1]. The authors first implemented simple object-based view frustum culling, which was effective for small features but insufficient when the whole model was visible [S1]. The projected size mechanism was introduced to provide dynamic LOD control, initially with a user-editable global minimum projected size, which was later refined to be automatically adjusted based on frame timing to handle idle states and zooming [S1].

## Sources
[S1] Resolution Adaptive Volume Sculpting, https://doi.org/10.1006/gmod.2001.0558, fetched 2026-10-26
