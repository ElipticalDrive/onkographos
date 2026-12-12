# Multi-Resolution Points
Also called: Error-controlled Point Splatting, Reduced Point Cloud Rendering
## Overview
Multi-Resolution Points is a technique to render one large point in place of many small points to reduce rasterization cost and storage [S1, unofficial]. It solves the performance bottleneck of dense point cloud rendering by organizing points into a hierarchical tree and using a local error metric to decide on point size, effectively controlling point size by volume content [S1, unofficial]. It sets itself apart from siblings like [Hierarchical Splatting](1168-hierarchical-splatting.md) by explicitly using an error threshold to control tree traversal and point aggregation, rather than just distance-based LOD [S1, unofficial].
## How it works
**Inputs:** A set of points and an error threshold $\epsilon$ [S1, unofficial].
**Outputs:** A rendered image using aggregated splats [G].
**Data Structures:**
*   **Point Tree:** A hierarchical structure organizing the input points [S1, unofficial].
*   **Visibility Map:** A quadtree used to cull occluded nodes [S1, unofficial].
**Steps:**
1.  Organize the input points into a tree structure [S1, unofficial].
2.  Traverse the tree and cull occluded octree nodes using the visibility map [S1, unofficial].
3.  Subdivide an octree node if it is not occluded [S1, unofficial].
4.  Calculate a local error metric for a group of points to decide on the size of the resulting splat; Laur and Hanrahan use Root Mean Square (RMS) error [S1, unofficial].
5.  Compare the error against a user-set error threshold $\epsilon$ to control tree traversal [S1, unofficial]. If the error is below $\epsilon$, aggregate the points into a single larger point; otherwise, traverse deeper [S1, unofficial].
6.  Rasterize points that fail the occlusion test [S1, unofficial].
7.  Update the visibility map [S1, unofficial].
**Parameters:**
*   **Error Threshold ($\epsilon$):** User-set value to control tree traversal and aggregation granularity [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_multi_resolution_points(points, error_threshold):
    # Organize points into a tree structure
    tree = {"points": points, "children": [], "bounds": compute_bounds(points)}
    visibility_map = {}
    render_node(tree, visibility_map, error_threshold)

def render_node(node, visibility_map, error_threshold):
    # Cull occluded octree nodes
    if not is_visible(node, visibility_map):
        return
    # Use a local error metric to decide on point size
    error = compute_error_metric(node["points"])
    # User sets an error threshold to control tree traversal
    if error <= error_threshold:
        # Aggregate points into one large point
        splat = aggregate(node["points"])
        # Rasterize points that fail the occlusion test
        draw(splat)
        # Update visibility map
        visibility_map.update(splat)
    else:
        # Subdivide octree node if not occluded
        for child in node["children"]:
            render_node(child, visibility_map, error_threshold)

def compute_error_metric(point_set):
    # Laur and Hanrahan use RMS error
    # Not given in the sources: specific formula for RMS error in this context
    return 0.0

def is_visible(node, visibility_map):
    # Standard occlusion check against visibility map
    return True

def aggregate(point_set):
    # Combine points into a single splat
    return {"position": mean(point_set), "size": max(p["size"] for p in point_set)}

def draw(splat):
    # Rasterize the splat
    pass
```
## Subtopics

### [Cloud Impostor Rendering](5125-cloud-impostor-rendering.md)
Cloud Impostor Rendering is a technique to accelerate cloud rendering by replacing geometric particle models with 2D texture impostors, exploiting the lack of high-frequency edges in clouds to tolerate lower resolution textures and frequent updates. It solves the performance bottleneck of particle-based cloud rendering by dynamically generating 2D impostors to accelerate rendering.

### Multiresolution Hierarchy Based on Bounding Spheres with Point-Based Rendering
A system for representing and progressively displaying complex meshes described by Szymon and Marc [4]. It combines a multiresolution hierarchy based on bounding spheres with a point based rendering system [S2].

## Operating characteristics
**Time and Memory Complexity:**
*   Reduces rasterization cost by minimizing overlap areas through aggregation [S1, unofficial].
*   Reduces storage required by retaining only a list of relevant points, providing lossless data compression [S1, unofficial].
**Measured Performance:**
*   Welsh '02 reduced 240k points to 90k points using a frequency-space metric [S1, unofficial].
**When to Use:**
*   When rendering large point clouds where storage and rasterization cost are bottlenecks [S1, unofficial].
## Background
The concept of using a frequency-space metric to control error and determine the size of the splatted point was introduced by Welsh in 2002 [S1, unofficial]. The use of RMS error for point size decision is attributed to Laur and Hanrahan (1991) [S1, unofficial]. The technique is discussed in the context of volumetric points and compression opportunities, including alternative grids like BCC and hexagonal grids for more efficient sampling [S1, unofficial].
## Sources
[S1] Volumetric Points - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/volPts.pdf, fetched 2026-10-29 (unofficial)
[S2] Simplified voxel based visualization, https://ojs.uni-miskolc.hu/index.php/psaie/article/view/3824, fetched 2026-10-31
