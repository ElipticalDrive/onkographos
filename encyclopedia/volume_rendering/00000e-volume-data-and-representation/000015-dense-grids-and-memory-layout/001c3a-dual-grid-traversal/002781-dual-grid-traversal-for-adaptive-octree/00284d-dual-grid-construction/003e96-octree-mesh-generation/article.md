# Octree Mesh Generation

Also called: MeshFromOctree

## Overview
Octree Mesh Generation builds on [Dual Grid Construction](4257-dual-grid-construction.md) to produce a triangular mesh from an adaptive octree volume [G]. It handles adaptive boundaries and T-junctions through a recursive traversal that processes faces and edges, ensuring consistent connectivity across resolution changes [S1, unofficial].

## How it works
**Inputs:**
- An adaptive octree root node [G].
- A vertex buffer to store generated vertex positions [G].
- An index buffer to store generated triangle indices [G].

**Data Structures:**
- `Octree` node: Contains a boolean `m_leaf` flag indicating if the node is a leaf or has children, and pointers to its children or leaf data [G].
- `IndexBuffer`: A dynamic array of integers storing triangle vertex indices [G].

**Steps:**
1. **Generate Vertex Indices:** Call `GenerateVertexIndices` with the root node and the vertex buffer [S1, unofficial]. This recursively assigns a unique index to each node's dual grid point and stores the position in the vertex buffer [G].
2. **Process Faces and Edges:** Call `CellProc` with the index buffer [S1, unofficial]. This function recursively traverses the octree hierarchy, processing faces and edges to generate triangles [G]. It uses a helper `LeafOrChild` to abstract accessing the correct node (leaf data or child node) based on the `m_leaf` flag [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_mesh(root, vertex_buffer, index_buffer):
    """Entry point for mesh generation."""
    generate_vertex_indices(root, vertex_buffer)
    cell_proc(root, index_buffer)

def generate_vertex_indices(node, vertex_buffer):
    """Recursively assign vertex indices to octree nodes."""
    if node is None:
        return
    node.vertex_index = len(vertex_buffer)
    vertex_buffer.append(compute_vertex_position(node)) # Not given in the sources.
    if not node.m_leaf:
        for child in node.children:
            generate_vertex_indices(child, vertex_buffer)

def cell_proc(node, index_buffer):
    """Recursively process faces and edges to generate triangles."""
    if node is None:
        return
    # Process adjacent node pairs along each axis [G]
    for neighbor in get_adjacent_nodes(node):
        face_proc_x(node, neighbor, index_buffer)
        face_proc_y(node, neighbor, index_buffer)
        face_proc_z(node, neighbor, index_buffer)

def face_proc_x(node_a, node_b, index_buffer):
    """Process faces along the X-axis."""
    if node_a is None or node_b is None:
        return
    if node_a.m_leaf and node_b.m_leaf:
        return
    for a, b in [(1, 0), (3, 2), (5, 4), (7, 6)]:
        face_proc_x(leaf_or_child(node_a, a), leaf_or_child(node_b, b), index_buffer)
    for a, b, c, d in [(1, 0, 3, 2), (5, 4, 7, 6)]:
        edge_proc_xy(leaf_or_child(node_a, a), leaf_or_child(node_b, b), leaf_or_child(node_a, c), leaf_or_child(node_b, d), index_buffer)

def face_proc_y(node_a, node_b, index_buffer):
    """Process faces along the Y-axis. Follows the same recursive pattern as face_proc_x."""
    # Not given in the sources.
    pass

def face_proc_z(node_a, node_b, index_buffer):
    """Process faces along the Z-axis. Follows the same recursive pattern as face_proc_x."""
    # Not given in the sources.
    pass

def edge_proc_xy(node_a, node_b, node_c, node_d, index_buffer):
    """Process edges along the XY plane. Follows the same recursive pattern as face_proc_x."""
    # Not given in the sources.
    pass

def leaf_or_child(node, index):
    """Helper to access leaf data or child node."""
    if node.m_leaf:
        return node
    return node.children[index]
```

**Parameters:**
- Not given in the sources. [G]

**Edge Cases and Pitfalls:**
- **T-Junctions:** The recursive subdivision ensures that T-junctions are resolved by generating triangles only at the finest level of detail where adjacent nodes meet [G].
- **Boundary Conditions:** The algorithm must handle the boundary of the octree volume. Neighbors outside the octree are treated as non-existent, and no triangles are generated for faces on the boundary unless explicitly required [G].
- **Precision:** Vertex positions must be computed consistently for shared vertices to avoid gaps. The dual grid construction must ensure that vertices on shared faces/edges are identical [G].

## Subtopics

### Ghost Point Gradient Computation
Ghost Point Gradient Computation is a method for calculating gradients on an adaptive octree grid where T-junctions prevent the use of standard central differences [S2]. It projects T-junction points onto faces or edges of neighboring nodes to create "ghost points," whose values are interpolated from the neighbors' data [S2]. These ghost points are used only for gradient computation and do not exist in the octree structure [S2]. Choose this method when high-quality gradients are needed for optimization (e.g., SDF or SH coefficients) on an adaptive grid [S2].

**Steps:**
1. Identify T-junctions where a grid point lacks neighbors on one side for central difference calculation [S2].
2. Project the T-junction point onto the face or edge of the adjacent leaf node on the side without neighbors [S2].
3. Calculate the property value $S(\tilde{\mathbf{p}})$ of the ghost point by interpolation:
   - For a ghost point on a face:
     $$S(\tilde{\mathbf{p}}_{mt}) = \frac{d_1^n s_{m0} + d_0^n s_{n1}}{d_1^n + d_0^n}$$
   - For a ghost point on an edge:
     $$S(\tilde{\mathbf{p}}_{mt}) = \frac{d_{30}^m d_{23}^m s_{m1} + d_{30}^m d_{01}^m s_{m2} + d_{12}^m d_{23}^m s_{m0} + d_{12}^m d_{01}^m s_{m3}}{(d_{12}^m + d_{30}^m)(d_{01}^m + d_{23}^m)}$$
   Where $d$ indicates distance, and $s$ are the property values of the surrounding nodes [S2].
4. Calculate the gradient using the interpolated ghost point values. For example, the gradient $D_0^x(S)$ is:
   $$D_0^x(S) = \frac{s_{t3} - s_{t0}}{d_{30}^t} \cdot \frac{d_{nt}}{d_{30}^t + d_{nt}} + \frac{s_{t0} - S(\tilde{\mathbf{p}}_{nt})}{d_{nt}} \cdot \frac{d_{30}^t}{d_{30}^t + d_{nt}}$$
   SH coefficients gradients are calculated similarly [S2].

**Pitfalls:**
- Octree structures have T-junctions where adjacent neighbor grid points may be missing for central difference calculation [S2].

### Point-based Refinement
Point-based Refinement is an iterative optimization process that deforms a partial mesh generated by voxel meshing towards an input point cloud stored in an octree [S3]. It uses differential vertex positions to converge rapidly without neural networks [S3]. Choose this method when you need to refine a coarse voxel mesh to match detailed point cloud geometry [S3].

**Steps:**
1. Represent the deformed vertex position as $v_t = v_{t-1} + \Delta v_t$, where $\Delta v_t$ is the optimized differential vertex position [S3].
2. Use a differential sampling mechanism where the distance between sampled points on the mesh and the input point cloud $X$ contributes to a gradient update [S3]. This guides the update of the three vertex coordinates of each triangle [S3].
3. Optimize the vertex positions using an optimizer (e.g., ADAM) for a fixed number of iterations [S3].

**Parameters:**
- Learning rate for vertex positions: 0.0001 [S3].
- Number of iterations for optimization: 300 [S3].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** Not given in the sources. [G]
- **Strengths:** Handles adaptive resolution efficiently; generates watertight meshes; no need for neural networks for refinement [S3].
- **Limitations:** Requires careful handling of T-junctions; gradient computation is complex due to T-junctions [S2].
- **When to use:** When working with adaptive octree data and needing a mesh representation [S1, unofficial].

## Background
The method for handling T-junctions in gradient computation was introduced by Min and Gibou (2008) [S2]. Point-based refinement using differential vertex positions was proposed in HVOFusion [S3].

## Sources
[S1] Tsarpf/procgen, https://github.com/Tsarpf/procgen, fetched 2026-10-26 (unofficial)
[S2] Real-time volume rendering with octree-based implicit surface representation, https://doi.org/10.1016/j.cagd.2024.102322, fetched 2026-10-27
[S3] HVOFusion: Incremental Mesh Reconstruction Using Hybrid Voxel Octree, https://doi.org/10.24963/ijcai.2024/757, fetched 2026-10-26
