# Octree-based Level of Detail and Culling

Also called: CPU Culling, LoD, CPU Frustum Culling, CPU-based Octree LOD & Frustum Culling, Distance-based LOD, Octree LOD, Point Cloud LOD, Point Cloud Level of Detail with Octrees

## Overview
This method reduces the rendering load of large point clouds by traversing an octree on the CPU to cull nodes outside the camera frustum and select point subsets based on distance thresholds [S1, unofficial] or screen-size thresholds [S2, unofficial] before uploading them to the GPU. It solves the problem of rendering billion-point clouds in real time without exceeding memory or GPU draw limits by serving coarse-to-fine samples [S2, unofficial]. Unlike a simple spatial index used only for search, this octree stores usable coarse samples at every node, turning it into a rendering tree where the union of stopping points forms a faithful picture at a fraction of the cost [S2, unofficial]. It differs from siblings like [Sparse Point Probability Octree](18231-sparse-point-probability-octree.md) by explicitly optimizing for view-dependent sampling and budget constraints rather than probabilistic density estimation [G].

## How it works
**Inputs:** Point cloud with Axis-Aligned Bounding Box (AABB) defined by `min` and `max` vectors; Camera parameters including eye position, near plane distance, focal length in pixels, and Model-View-Projection (MVP) matrix; Rendering parameters including maximum recursion depth, pixel threshold, point budget, and node capacity [G].
**Outputs:** A list of points ready for upload to a Vertex Buffer Object (VBO) [S1, unofficial].

**Data Structures:**
*   **Octree Node:**
    *   `min`: `vec3` (float), bounding box minimum corner.
    *   `max`: `vec3` (float), bounding box maximum corner.
    *   `points`: `list`, subsample of points belonging to this node.
    *   `children`: `list` of 8 nodes or `null`, up to 8 child nodes.
    *   `activeOctants`: `int` (bitmask), indicates which children exist [S1, unofficial].
*   **PointModel:**
    *   `position`: `vec3` (float).
    *   `color`: unspecified (implied by VBO upload) [S1, unofficial].
*   **Frustum Planes:**
    *   List of 6 planes, each defined by normal `(a, b, c)` and distance `d` from origin, such that a point `p` is inside if `a*p.x + b*p.y + c*p.z + d >= 0` [G].

**Formulas:**
*   Projected screen size: `projected_px = diag / dist * focal_px`, where `diag` is the bounding-box diagonal in meters, `dist` is the distance from camera eye to node center (clamped to near plane), and `focal_px` is the focal length in pixels [S2, unofficial].
*   Distance thresholds: `dist > _world_size / 2` → depth 9; `_world_size / 4 < dist <= _world_size / 2` → depth 10; `dist <= _world_size / 4` → depth 15 [S1, unofficial].

**Parameters:**
*   `maxDepth`: Maximum recursion depth for LOD. Typical value: 15 [S1, unofficial].
*   `pixel_threshold`: Screen-space size threshold (in pixels) below which a node's coarse sample is considered sufficient. Typical value: 100 pixels [S2, unofficial].
*   `point_budget`: Maximum number of points allowed to be drawn per frame. Typical value: 2,000,000 points [S2, unofficial].
*   `node_capacity`: Number of points kept per node during the octree build. Typical value: 2500 [S2, unofficial].
*   `_cpuCulling`: Boolean flag enabling CPU-side aggregation and frustum culling. Default: false [S1, unofficial].
*   `_cpuCullingEveryFrame`: Recompute culling every frame. Default: false [S1, unofficial].

**Steps:**

1.  **Build Octree (Load Time):**
    *   Compute `world_size` as the diagonal length of the point cloud's AABB: `world_size = length(pc.aabb.max - pc.aabb.min)` [S1, unofficial].
    *   Bound the entire cloud with a cube.
    *   Store a thinned subsample (coarse portrait) of size `node_capacity` in the root node [S2, unofficial].
    *   Split the cube into eight children.
    *   Recurse: For each child, if it contains points, store a subsample of those points and split further, stopping when `depth > maxDepth` or the node is empty [S2, unofficial].

2.  **Per-Frame Traversal and Culling:**
    *   Initialize `points_to_draw` as an empty list [G].
    *   Initialize `points_drawn` counter to 0 [G].
    *   Start traversal at the root node with `current_depth = 0` [G].
    *   Define a recursive function `Traverse(node, current_depth)`:
        1.  **Frustum Culling:**
            *   Calculate the node's center: `center = 0.5 * (node.min + node.max)` [G].
            *   Test the node's AABB against the six view frustum planes [S2, unofficial].
            *   For each plane `(a, b, c, d)`, find the most-positive corner `(px, py, pz)`:
                *   `px = node.max.x if a >= 0 else node.min.x` [S2, unofficial].
                *   `py = node.max.y if b >= 0 else node.min.y` [S2, unofficial].
                *   `pz = node.max.z if c >= 0 else node.min.z` [S2, unofficial].
            *   If `a*px + b*py + c*pz + d < 0` for any plane, the entire subtree is outside the frustum. Return immediately [S2, unofficial].
        2.  **LOD Decision (Pixel-Threshold Method):**
            *   Calculate the projected screen size of the node's bounding box in pixels:
                *   `diag = length(node.max - node.min)` [G].
                *   `dist = max(length(center - camera.eye), camera.near)` [S2, unofficial].
                *   `projected_px = (diag / dist) * camera.focal_px` [S2, unofficial].
            *   If `projected_px <= pixel_threshold`:
                *   Enforce a point budget by tracking the total points drawn per frame and stopping descent when the budget is exhausted, prioritizing nodes closest to the camera and largest on screen [S2, unofficial].
                *   Return.
            *   If `node.children` is empty or `current_depth >= maxDepth`:
                *   Enforce a point budget by tracking the total points drawn per frame and stopping descent when the budget is exhausted, prioritizing nodes closest to the camera and largest on screen [S2, unofficial].
                *   Return.
        3.  **LOD Decision (Distance-Based Method, Alternative):**
            *   If using distance thresholds instead of pixel threshold:
                *   `dist = length(center - camera.eye)` [G].
                *   If `dist > world_size / 2`: recurse with depth limit 9 [S1, unofficial].
                *   Else if `world_size / 4 < dist <= world_size / 2`: recurse with depth limit 10 [S1, unofficial].
                *   Else: recurse with depth limit 15 [S1, unofficial].
        4.  **Recurse:**
            *   For each of the 8 children (check `activeOctants` bitmask):
                *   If child exists:
                    *   `Traverse(child, current_depth + 1)` [G].
                    *   If `points_drawn >= point_budget`, stop descent for remaining siblings [S2, unofficial].

3.  **Upload and Draw:**
    *   If `points_to_draw` is empty, return to prevent drawing invalid buffers [S1, unofficial].
    *   Upload `points_to_draw` to a VBO.
    *   Draw points using `glDrawArrays(GL_POINTS, 0, points_to_draw.size())` [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def build_octree(points, depth, max_depth, node_capacity, aabb_min, aabb_max):
    """Recursively build the octree with subsampled points at each node."""
    node = {
        "min": aabb_min,
        "max": aabb_max,
        "points": [],
        "children": [None] * 8,
        "activeOctants": 0
    }

    if len(points) > 0:
        indices = [int(i) for i in math.floor(len(points) * i / node_capacity) for i in range(node_capacity)]
        node["points"] = [points[i] for i in indices if i < len(points)]

    if depth >= max_depth or len(points) == 0:
        return node

    center = [(a + b) / 2.0 for a, b in zip(aabb_min, aabb_max)]
    octants = []
    for i in range(8):
        x_min = center[0] if (i & 1) else aabb_min[0]
        x_max = aabb_max[0] if (i & 1) else center[0]
        y_min = center[1] if (i & 2) else aabb_min[1]
        y_max = aabb_max[1] if (i & 2) else center[1]
        z_min = center[2] if (i & 4) else aabb_min[2]
        z_max = aabb_max[2] if (i & 4) else center[2]
        octants.append(((x_min, y_min, z_min), (x_max, y_max, z_max)))

    child_points = [[] for _ in range(8)]
    for p in points:
        pos = p[0]
        for i, ((ox_min, oy_min, oz_min), (ox_max, oy_max, oz_max)) in enumerate(octants):
            if ox_min <= pos[0] < ox_max and oy_min <= pos[1] < oy_max and oz_min <= pos[2] < oz_max:
                child_points[i].append(p)
                node["activeOctants"] |= (1 << i)
                break

    for i in range(8):
        if len(child_points[i]) > 0:
            node["children"][i] = build_octree(
                child_points[i], depth + 1, max_depth, node_capacity,
                octants[i][0], octants[i][1]
            )
    return node

def projected_px(node, camera):
    """Screen-space size (pixels) of a node's bounding box."""
    center = [(a + b) / 2.0 for a, b in zip(node["min"], node["max"])]
    diag = math.sqrt(sum((a - b) ** 2 for a, b in zip(node["max"], node["min"])))
    dist = max(math.sqrt(sum((c - e) ** 2 for c, e in zip(center, camera["eye"]))), camera["near"])
    return (diag / dist) * camera["focal_px"]

def aabb_in_frustum(node, planes):
    """True if the node's box is at least partly inside the frustum."""
    bmin = node["min"]
    bmax = node["max"]
    for a, b, c, d in planes:
        px = bmax[0] if a >= 0 else bmin[0]
        py = bmax[1] if b >= 0 else bmin[1]
        pz = bmax[2] if c >= 0 else bmin[2]
        if a * px + b * py + c * pz + d < 0:
            return False
    return True

def traverse_and_cull(node, camera, planes, pixel_threshold, point_budget, points_drawn, points_to_draw, current_depth, max_depth):
    """Recursively traverse the octree, cull, and select points."""
    if not aabb_in_frustum(node, planes):
        return points_drawn

    proj = projected_px(node, camera)
    
    if proj <= pixel_threshold:
        if points_drawn + len(node["points"]) <= point_budget:
            points_to_draw.extend(node["points"])
            points_drawn += len(node["points"])
        return points_drawn

    if current_depth >= max_depth or all(c is None for c in node["children"]):
        if points_drawn + len(node["points"]) <= point_budget:
            points_to_draw.extend(node["points"])
            points_drawn += len(node["points"])
        return points_drawn

    for i in range(8):
        if node["children"][i] is not None:
            points_drawn = traverse_and_cull(
                node["children"][i], camera, planes, pixel_threshold,
                point_budget, points_drawn, points_to_draw,
                current_depth + 1, max_depth
            )
            if points_drawn >= point_budget:
                break

    return points_drawn
```

**Edge Cases and Pitfalls:**
*   Empty aggregated point list after culling causes early return in draw() to prevent drawing invalid buffers [S1, unofficial].
*   If `node_capacity` is too small, coarse levels look threadbare when zoomed out; if too large, tiles are expensive to draw and LOD steps feel chunky [S2, unofficial].
*   If the `pixel_threshold` is too tight, the point budget is blown fast on busy views, causing frame rate drops [S2, unofficial].

## Subtopics

### [Unstructured 3D Clustering](24511-unstructured-3d-clustering.md)
Unstructured 3D clustering stores volume data as point clouds or arbitrarily placed voxel-sets to reduce processing cost and memory requirements. It differs from regular grid-based methods by allowing non-uniform data distribution and can be combined with techniques like RLE or KD-trees into a hybrid solution. Choose it when scene geometry is highly irregular or sparse, and when memory bandwidth or cache locality for uniform grids becomes a bottleneck [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Capable of rendering billion-point clouds in real time [S2, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Reduces GPU load significantly by culling out-of-view points and reducing point count based on distance [S1, S2, unofficial]. Simple to implement on CPU [G].
*   **Limitations:** CPU traversal overhead. If `node_capacity` is too small, coarse levels look threadbare; if too large, tiles are expensive to draw [S2, unofficial]. If `pixel_threshold` is too tight, point budget is blown fast, causing frame rate drops [S2, unofficial].
*   **When to use:** Real-time rendering of large point clouds where GPU memory or draw call limits are a bottleneck [S2, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The technique originates from the need to handle large point clouds in real-time applications, such as geospatial visualization and LiDAR data processing [S2, unofficial]. It was popularized by Dr. Florent Poux in the context of 3D data science with Python [S2, unofficial]. The implementation details, including specific parameters and C++ code snippets, are found in the `arminkz/PointCloudRendering` repository [S1, unofficial]. The method builds on the concept of hierarchical spatial indexing and view-dependent rendering [G].

## Sources
[S1] arminkz/PointCloudRendering, https://github.com/arminkz/PointCloudRendering, fetched 2026-10-28 (unofficial)
[S2] Point Cloud Level of Detail: Octrees and Out-Core ..., https://learngeodata.eu/point-cloud-level-of-detail-octree/, fetched 2026-10-28 (unofficial)
