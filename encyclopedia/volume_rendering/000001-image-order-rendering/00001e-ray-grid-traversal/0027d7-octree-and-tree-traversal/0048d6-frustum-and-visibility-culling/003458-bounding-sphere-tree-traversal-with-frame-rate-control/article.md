# Bounding-Sphere Tree Traversal with Frame-Rate Control

Also called: Adaptive Tree Traversal, Adaptive Tree Traversal with Frame-Rate Control, Visibility Culling Tests

## Overview
This method is a traversal strategy for hierarchical partition trees (specifically Shell and Solid bounding-sphere trees) that uses heuristics to adaptively render images based on viewpoint-dependent criteria (minimizing time while retaining quality) and framerate-dependent criteria (sacrificing quality for speed) [S1, S2, unofficial]. It sets itself apart from its siblings by combining explicit view-frustum, back-face, and occlusion culling tests with a dynamic feedback loop that adjusts minimum splat sizes ($\delta_r, \delta_b$) or traversal depth to maintain a target frame rate [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A hierarchical tree structure (Shell or Solid) where nodes are represented by bounding spheres; camera parameters (viewing frustum planes); target frame rate; current frame rate measurement [S2, unofficial].
*   **Output:** A rendered image of the volumetric data [S2, unofficial].

**Data Structures:**
*   **Tree Nodes:** Each node contains a bounding sphere defined by center $(c_x, c_y, c_z)$ and radius $r$ [S2, unofficial].
*   **Attributes:** Bounding sphere attributes are stored in a compressed format and decompressed on-the-fly via table lookups during traversal [S2, unofficial].
*   **Shell Nodes:** Store hierarchically encoded normal vectors and bounding normal cones [S2, unofficial].
*   **Solid Nodes:** Do not store normal information during traversal; normals are derived from a CSG probe at render time [S2, unofficial].

**Parameters:**
*   $\delta_r$: Global minimum regular splat size in pixels [S2, unofficial].
*   $\delta_b$: Global minimum boundary splat size in pixels [S2, unofficial].
*   *Note:* In the current implementation, $\delta_r$ and $\delta_b$ are only allowed to decrease after a fully completed tree traversal has led to too high frame rates [S2, unofficial].

**Numbered Steps:**

1.  **Frame-Rate Feedback Adjustment:**
    *   Measure the time necessary to render the previous frame and estimate the current frame rate [S1, unofficial].
    *   If the estimated frame rate is too low: Increase $\delta_r$ and $\delta_b$ smoothly [S2, unofficial].
    *   If the estimated frame rate is too high (after a completed traversal): Allow $\delta_r$ and $\delta_b$ to decrease [S2, unofficial].
    *   *Alternative Strategy:* Specify a traversal depth for interactive rendering. If frame rate is too low, decrease traversal depth; if higher than desired, increase traversal depth (and quality) [S1, unofficial].

2.  **Tree Traversal (Recursive):**
    *   Call `TraverseTree(root node)` [S2, unofficial].
    *   For each child of the input node:
        a.  **Attribute Decompression:** Perform fast on-the-fly table lookups to decompress the attributes of the bounding sphere [S2, unofficial].
        b.  **Culling Tests:** Check if the child passes visibility culling tests (see below). If the child does not pass, ignore it and skip further processing [S2, unofficial].
        c.  **Screen Size Estimation:** Calculate $S$, the screen size of the bounding sphere of the child in pixels [S2, unofficial].
        d.  **Leaf/Node Decision:**
            i.  If the child is a leaf node: Render the child as a splat of size $S$ pixels [S2, unofficial].
            ii. If the child is a regular node and $S < \delta_r$: Render the child as a splat of size $\delta_r$ pixels [S2, unofficial].
            iii. If the child is a boundary node and $S < \delta_b$: Render the child as a splat of size $\delta_b$ pixels [S2, unofficial].
            iv. Otherwise: Recursively call `TraverseTree(child)` [S2, unofficial].

3.  **Viewpoint-Dependent Culling (Frustum):**
    *   **Bounding Sphere Test:** If the bounding sphere is completely outside the viewing frustum, ignore the node and all its children [S2, unofficial]. If it intersects any plane of the view-frustum, traverse to its children [S2, unofficial]. If completely inside, disable this specific culling test for its children [S2, unofficial].
    *   **Heuristic for Partition Nodes:** For partition nodes (non-bounding-sphere specific regions), check if the region intersects the viewing frustum [S1, unofficial]. To avoid expensive bounding box vs. frustum intersection tests, project an arbitrary diagonal of the region (line segment from one vertex of a 3D cell to the opposite-corner vertex) to view coordinates [S1, unofficial]. Check if the bounding box of that diagonal intersects the view region in normalized view coordinates $[-1, 1] \times [-1, 1] \times [-1, 1]$ [S1, unofficial].
    *   **Resolution Selection:** When traversing a completely refined-grid-part node, estimate the footprint of the voxel [S1, unofficial]. If each cell of the refining grid covers only sub-pixels (fractions of pixels), render at the parent level resolution [S1, unofficial]. Efficient estimation is performed by using the bounding box of the projected diagonal of a cell [S1, unofficial].

4.  **Back-Face Culling:**
    *   **Shell:** Use hierarchically encoded normal vectors and bounding normal cones to eliminate branches where all nodes point entirely away from the camera [S2, unofficial].
    *   **Solid:** Perform back-face culling before rendering individual Solid splats using normals derived from the CSG probe, as Solid nodes lack normal information during traversal [S2, unofficial].

5.  **Occlusion Culling:**
    *   Enable the z-buffer algorithm in graphics hardware for occlusion culling, as hierarchical occlusion culling is hard for point-based primitives [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global parameters [S2, unofficial]
delta_r = 1.0  # Minimum regular splat size in pixels
delta_b = 1.0  # Minimum boundary splat size in pixels

def traverse_tree(node, frustum_planes):
    """
    Recursive traversal of the bounding-sphere tree [S2, unofficial].
    """
    # Decompress attributes via table lookups [S2, unofficial]
    node.decompress_attributes()

    # Culling tests [S2, unofficial]
    if not is_visible_bounding_sphere(node.bounding_sphere, frustum_planes):
        return

    # Screen size estimation [S2, unofficial]
    S = compute_screen_size(node.bounding_sphere)

    # Leaf/Node decision [S2, unofficial]
    if node.is_leaf():
        render_splat(node, S)
    elif node.is_regular_node() and S < delta_r:
        render_splat(node, delta_r)
    elif node.is_boundary_node() and S < delta_b:
        render_splat(node, delta_b)
    else:
        for child in node.children:
            traverse_tree(child, frustum_planes)

def is_visible_bounding_sphere(sphere, frustum_planes):
    """
    View-frustum culling for bounding sphere nodes [S2, unofficial].
    """
    for plane in frustum_planes:
        dist = plane.distance_to_point(sphere.center)
        if dist < -sphere.radius:
            return False
    return True

def compute_screen_size(bounding_sphere):
    # Estimate screen size in pixels from bounding sphere radius and projection [G]
    return bounding_sphere.radius * 2.0

def render_splat(node, size_pixels):
    """
    Renders a node as a splat.
    Back-face culling for Solid uses CSG probe normals [S2, unofficial].
    Hardware z-buffer handles occlusion [S2, unofficial].
    """
    if node.node_type == "Solid":
        normal = node.get_normal_from_csg_probe()
        view_dir = node.get_view_direction()
        if normal.dot(view_dir) > 0:
            return
    node.draw_splat(size_pixels)
```

**Edge Cases and Pitfalls:**
*   **Parameter Adjustment Constraint:** $\delta_r$ and $\delta_b$ are only allowed to decrease after a fully completed tree traversal has led to too high frame rates. This prevents oscillating quality during incomplete or aborted traversals [S2, unofficial].
*   **Solid Node Normals:** Solid nodes do not have normal information during traversal because it depends on the CSG probe. Back-face culling must be deferred to the splat rendering stage [S2, unofficial].
*   **Occlusion Culling:** Hierarchical occlusion culling is difficult for point-based primitives. The method relies on hardware z-buffering rather than tree-based occlusion culling [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the tree depth and the number of visible nodes. Culling tests (frustum, back-face) reduce the number of nodes visited [S2, unofficial]. Frame-rate control dynamically adjusts the granularity of rendering (splat size or depth), effectively trading computation for quality [S1, S2, unofficial].
*   **Memory Complexity:** The tree is stored breadth-first, allowing progressive loading of only the parts of the data structure actually rendered, saving physical memory [S2, unofficial].
*   **Measured Performance:** On an SGI Onyx with InfiniteReality2 graphics, a frame rate of five frames per second was achieved while using almost the entire AMR hierarchy (five to six of eight levels) [S1, unofficial]. Performance on an Indigo2 with SolidImpact was also noted, though specific metrics are not provided in the source text [S1, unofficial].
*   **Strengths:** Adaptive quality control ensures interactive frame rates even for large datasets. Efficient heuristics (diagonal projection) avoid expensive intersection tests [S1, unofficial]. Progressive loading reduces memory footprint [S2, unofficial].
*   **Limitations:** Relies on hardware z-buffering for occlusion, which may not be as efficient as hierarchical occlusion for all scenes [S2, unofficial]. Parameter adjustment for quality improvement is constrained (only after full traversal) [S2, unofficial].

## Background
This method originates from research on real-time rendering of large volumetric datasets, specifically Adaptive Mesh Refinement (AMR) data and Shell/Solid representations [S1, S2, unofficial]. It was developed by Weber, Hagen, Hamann, Joy, Ligocki, Ma, Shalf, and others for visualization purposes [S1, unofficial]. A related implementation by Museth and Lombeyda (TetSplat) applied similar bounding-sphere tree traversal with frame-rate control to Shell and Solid structures for real-time volume clipping [S2, unofficial]. The approach is used for interactive preview and exploration of complex volumetric data, allowing users to dynamically clip and explore interiors while maintaining performance [S1, S2, unofficial].

## Sources
[S1] Visualization of Adaptive Mesh Refinement Data, https://web.cs.ucdavis.edu/~hamann/WeberHagenHamannJoyLigockiMaShalf2001.pdf, fetched 2026-10-27 (unofficial)
[S2] TetSplat: Real-time Rendering and Volume Clipping of Large ..., https://ken.museth.org/Publications_files/Museth-Lombeyda_VIS04.pdf, fetched 2026-10-28 (unofficial)
