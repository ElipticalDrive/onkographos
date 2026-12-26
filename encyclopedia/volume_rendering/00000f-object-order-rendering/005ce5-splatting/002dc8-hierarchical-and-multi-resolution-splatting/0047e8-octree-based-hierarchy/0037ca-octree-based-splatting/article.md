# Octree-based Splatting

Also called: Laur and Hanrahan Splatting

## Overview
Octree-based Splatting is an object-order interactive volume rendering technique that approximates volume contributions using an octree hierarchy and geometric splats [S2, book]. It accelerates rendering by culling voxels using an octree structure, which is inherently faster than ray-casting [S1, unofficial][S2, book]. Unlike standard splatting, this method adapts the resolution of the rendered primitives based on a user-defined error tolerance, trading visual fidelity for speed [S2, book].

## How it works
**Inputs and Outputs**
- **Input:** A 3D scalar volume dataset organized into an octree; an error tolerance threshold $\epsilon$.
- **Output:** A 2D image composed of splatted primitives.

**Data Structures**
The volume is organized into an octree [S2, book]. Each parent node in the octree stores:
1. **Approximate Scalar Value ($V_{approx}$):** A representative scalar value for the region covered by the node [S2, book].
2. **Error Value ($E$):** A metric indicating the deviation of the child nodes' scalar values from $V_{approx}$ [S2, book].

**Algorithm Steps**
1. **Preprocessing (Octree Construction):**
   The volume is decomposed into an octree [S2, book]. For each internal node, $V_{approx}$ is computed as a representative value of its children, and $E$ is calculated to quantify the approximation error [S2, book]. The exact formula for $E$ is not detailed in the sources, but it represents the deviation of child scalar values from the parent's approximate value [S2, book].
2. **Traversal and Selection:**
   The algorithm traverses the octree starting from the root [S2, book].
   - At each node, check if the stored error value $E$ is less than the given error tolerance $\epsilon$ [S2, book].
   - **If $E < \epsilon$:** Stop descending [S2, book]. The node is selected as a leaf [G]. The region of the volume represented by this node is approximated by rendering a single geometric primitive (splat) [S2, book].
   - **If $E \ge \epsilon$:** Recurse to the children nodes [G].
3. **Splat Rendering:**
   When a node is selected as a leaf, a splat is rendered to approximate the contribution of that volume region [S2, book].
   - The size of the splat is changed based upon the cell it represents in the octree representation [S1, unofficial].
   - The splat is composited into the image using standard splatting techniques (e.g., texture-mapped polygons) [S1, unofficial][S2, book].

**Parameters**
- **Error Tolerance ($\epsilon$):** A threshold value for the error stored in octree nodes [S2, book]. Increasing $\epsilon$ decreases rendering time by allowing larger regions to be approximated at higher levels in the octree [S2, book].

**Edge Cases and Pitfalls**
- **Precision:** The accuracy of the error metric $E$ directly impacts the traversal path [G]. The sources do not specify behavior for degenerate nodes or zero-error regions [G].
- **Scaling:** The size of the splat must be scaled to the octree cell size to maintain correct spatial correspondence [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_octree_splat(root_node, epsilon, camera):
    """Recursively traverse the octree and render splats for leaf nodes."""
    traverse(root_node, epsilon, camera)

def traverse(node, epsilon, camera):
    """Traverse a single octree node."""
    if node.error < epsilon:
        # Node is a leaf for rendering purposes
        render_splat(node, camera)
    else:
        # Node is not a leaf, recurse to children
        for child in node.children:
            traverse(child, epsilon, camera)

def render_splat(node, camera):
    """Render a single splat for an octree node."""
    # Determine splat size based on the octree cell the node represents
    # [S1, unofficial] states size changes based on the octree cell
    cell_extent = node.bounding_box.side_length
    distance = abs(node.center.z - camera.position.z)
    screen_size = cell_extent * camera.focal_length / distance
    
    # Project node center to screen space
    clip_coords = camera.projection_matrix @ (camera.view_matrix @ node.center)
    screen_pos = (clip_coords.x / clip_coords.w, clip_coords.y / clip_coords.w)
    
    # Rasterize the splat primitive
    rasterize_splat(screen_pos, screen_size, node.approximate_scalar_value)

def rasterize_splat(position, size, value):
    # Standard splatting rasterization: draw a textured polygon or circle
    # with radius proportional to size, blending into the image buffer
    # [S1, unofficial][S2, book]
    # Implementation details for blending are not provided in the sources.
    pass
```

## Subtopics

### Hierarchical Splatting
A general class of methods using tree structures for adaptive resolution [G]. It sets itself apart by using generic tree hierarchies rather than octrees specifically [G]. Choose it when the data structure does not naturally fit a grid-based decomposition [G]. See [Octree-based Splatting](12129-octree-based-splatting.md).

### Standard Splatting
The base method that processes every voxel without hierarchical culling [G]. It sets itself apart by guaranteeing full resolution at the cost of performance [G]. Choose it when visual fidelity is prioritized over speed [G]. See [Splatting](23-splatting.md).

## Operating characteristics
- **Time Complexity:** Depends on the number of leaf nodes selected by the error tolerance; higher $\epsilon$ yields fewer leaves and faster rendering [S2, book].
- **Memory Complexity:** Requires storing an approximate scalar value and an error value in each parent node [S2, book].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Decreases rendering time by allowing larger regions to be approximated at higher levels in the octree [S2, book]. Enables interactive frame rates [S2, book].
- **Limitations:** Not given in the sources.
- **When to Use:** When interactive performance is required for large volume datasets and some loss of fidelity is acceptable [S2, book].
- **When Not to Use:** Not given in the sources.

## Background
Octree-based Splatting was introduced by Laur in 1991 [S2, book]. It is also referred to as Laur and Hanrahan Splatting [S1, unofficial]. The method was developed to address the dependency of rendering speed on the number of voxels in the dataset [S2, book]. It builds on earlier splatting techniques [S2, book] and uses octree structures to cull voxels [S1, unofficial].

## Sources
[S1] DTIC ADA606342: An Anti-Aliasing Technique for Splatting, https://archive.org/details/DTIC_ADA606342, fetched 2026-10-26 (unofficial)
[S2] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
