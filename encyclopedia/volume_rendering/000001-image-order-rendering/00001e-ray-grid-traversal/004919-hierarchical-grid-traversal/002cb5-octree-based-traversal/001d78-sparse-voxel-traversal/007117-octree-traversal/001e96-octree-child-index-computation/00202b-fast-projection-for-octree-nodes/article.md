# Fast Projection for Octree Nodes
## Overview
Fast Projection for Octree Nodes computes the 2D screen-space projected center of an octree node from its parent's projected center using a simple 2D translation [S1]. It solves the problem of efficiently mapping hierarchical 3D nodes to 2D pixel grids by replacing expensive perspective division with precomputed translation vectors and 32-bit integer arithmetic [S1].
## How it works
**Inputs:**
- Parent projected center $(x_{\text{parent}}, y_{\text{parent}})$ as 32-bit integers [S1].
- Octree level $L$ [S1].
- Child octant index $i \in \{0, \dots, 7\}$ [S1].
**Outputs:**
- Child projected center $(x_{\text{child}}, y_{\text{child}})$ as 32-bit integers [S1].
- Subdivision indices and affected pixel coordinates [S1].
- Updated Hierarchical Occlusion Maps (HOMs) [S1].
**Data Structures:**
- **Precomputed Translation Vectors:** For each octree level $L$ and octant $i$, a constant 2D vector $\vec{T}_{L,i} = (dx_{L,i}, dy_{L,i})$ stores the screen-space offset from the parent's projected center to the child's projected center [S1].
- **Integer State:** 32-bit integers store coordinates, subdivision indices, and pixel assignments [S1].
**Steps:**
1. Preprocess eight constant 2D translation vectors for every octree level [S1].
2. Compute the root node's projected center using standard projection, then convert to integer coordinates [G].
3. For each child node at level $L+1$ with octant $i$, retrieve $\vec{T}_{L,i}$ and compute the child's projected center via integer addition [S1].
4. Use the resulting integer coordinates to determine subdivisions and affected pixels [S1].
5. Recursively update occlusion maps (HOMs) using the integer coordinates [S1].
**Formulas:**
$$x_{\text{child}} = x_{\text{parent}} + dx_{L,i}$$
$$y_{\text{child}} = y_{\text{parent}} + dy_{L,i}$$
where $(x_{\text{parent}}, y_{\text{parent}})$ are the integer screen coordinates of the parent's projected center, and $(dx_{L,i}, dy_{L,i})$ are the precomputed translation components for level $L$ and octant $i$ [S1].
**Parameters:**
- **Arithmetic:** 32-bit integer arithmetic is used for subdivision determination, pixel assignment, and recursive HOM updates [S1].
- **Vectors:** Eight constant 2D translation vectors are preprocessed per octree level [S1].
**Edge Cases and Pitfalls:**
- The translation vectors must be correctly computed for all levels, including deep levels where node sizes are small [S1].
- Incorrect precomputation can lead to misaligned projections [S1].
- Degenerate camera projections (e.g., zero scale) may produce zero or undefined translation vectors, requiring special handling [G].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Precomputed data structure: translations[level][octant] = (dx, dy)
# All coordinates and offsets are 32-bit integers.

def project_node(parent_x, parent_y, level, octant, translations):
    """Compute the projected center of an octree node using 2D translation."""
    dx, dy = translations[level][octant]
    child_x = parent_x + dx
    child_y = parent_y + dy
    return child_x, child_y

# The sources do not specify the exact algorithm for subdivision determination,
# pixel coordinate mapping, or HOM updates beyond stating they use 32-bit integer arithmetic.
# A standard implementation would map integer coordinates to pixel bounds and
# recursively update the occlusion map arrays based on node opacity.
```
## Subtopics

### [Sparse Octree Filtering with Node Map](2337-sparse-octree-filtering-with-node-map.md)
Sparse Octree Filtering with Node Map is a thread-synchronization heuristic used during the hierarchical MIP-mapping pass of a sparse voxel octree. It solves the problem of redundant computation where multiple threads attempt to update the same 3D octree node. By deriving a 2D node map from the light-view map, the method identifies common ancestors among threads and terminates all but the upper-left thread, ensuring each node is filtered exactly once. It differs from [Software Z-buffer Brick Projection](22976-software-z-buffer-brick-projection.md) by operating on the hierarchical octree structure directly rather than projecting bricks into a 2D buffer, and it serves as the synchronization foundation for [Distribution over Levels (MIP-mapping)](3045-distribution-over-levels-mip-mapping.md).

### [Software Z-buffer Brick Projection](22976-software-z-buffer-brick-projection.md)
Software Z-buffer Brick Projection is a CPU-based method for determining ray-volume intersection regions in sparse voxel octrees by projecting a single representative brick per viewing direction to create a z-buffer footprint template. It solves the problem of integrating volume rendering into systems where off-screen OpenGL rendering (PBuffers) is unavailable or memory-constrained, such as high-resolution dual-display medical visualization setups. Unlike hardware-accelerated approaches, it avoids the overhead of `glReadPixels` and dedicated GPU memory buffers by exploiting the geometric regularity of octree bricks, achieving performance comparable to OpenGL implementations while remaining fully software-defined.

## Operating characteristics
- **Time Complexity:** $O(1)$ per node for projection, using only integer addition and array lookup [S1].
- **Memory Complexity:** $O(L \times 8)$ for precomputed translation vectors, where $L$ is the number of octree levels [S1].
- **Strengths:** High speed due to integer arithmetic and precomputed constants; low memory overhead; simple implementation [S1].
- **Limitations:** Requires precomputation for each camera configuration; less flexible than general-purpose projection methods [S1].
- **When to Use:** Real-time volume rendering where performance is critical and the camera projection is known in advance [S1].
- **When Not to Use:** Dynamic camera projections that change frequently without precomputation, or scenes requiring high-precision floating-point projection [G].
## Background
Fast Projection for Octree Nodes was introduced in the context of object-order ray-casting algorithms for volume rendering [S1]. It leverages the hierarchical structure of octrees to accelerate the mapping of 3D nodes to 2D screen space [S1]. The use of 32-bit integer arithmetic and precomputed translation vectors reduces computational overhead during subdivision determination, pixel assignment, and recursive occlusion map updates [S1].
## Sources
[S1] A new object-order ray-casting algorithm, https://doi.org/10.5555/602099.602130, fetched 2026-10-26
