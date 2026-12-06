# Octree Mesh Generation
Also called: MeshFromOctree
## Overview
Octree Mesh Generation constructs a surface mesh from an adaptive octree by recursively traversing node connectivity and processing faces and edges [S1, unofficial]. It differs from gradient-based dual contouring by operating directly on octree node adjacency rather than scalar field gradients, ensuring watertightness at adaptive boundaries [G].
## How it works
**Inputs and Outputs:**
- Input: Root octree node, vertex buffer (stores 3D positions), index buffer (stores triangle indices) [S1, unofficial].
- Output: Populated index buffer defining the mesh topology [G].

**Data Structures:**
- `Octree`: Node containing `m_leaf` (boolean), children pointers (up to 8), and spatial bounds [S1, unofficial].
- `IndexBuffer`: Dynamic array of integers storing triangle vertex indices [G].
- `LeafOrChild(n, i)`: Helper returning the $i$-th child of node $n$ if $n$ is not a leaf, otherwise returning $n$ itself [S1, unofficial].

**Algorithm:**
The generation proceeds in two phases: vertex index generation and cell processing [S1, unofficial].

1. **Generate Vertex Indices:**
   Call `GenerateVertexIndices` with the root node and the vertex buffer [S1, unofficial].

2. **Cell Processing:**
   Call `CellProc` with the index buffer [S1, unofficial].

**Recursive Procedures:**
The core logic relies on recursive functions that process faces and edges of the octree cells [S1, unofficial].

**FaceProcX (Processing X-aligned faces):**
For a pair of adjacent octree nodes $n_0$ and $n_1$ along the X-axis:
1. If either node is null or both are leaves, return [S1, unofficial].
2. Define face pairs: $\{(1,0), (3,2), (5,4), (7,6)\}$ [S1, unofficial].
3. Define XY-edge pairs: $\{(1,0,3,2), (5,4,7,6)\}$ [S1, unofficial].
4. Define XZ-edge pairs: $\{(3,2,7,6), (1,0,5,4)\}$ [S1, unofficial].
5. For each face pair $(a,b)$, recursively call `FaceProcX(LeafOrChild(n0, a), LeafOrChild(n1, b), indexBuffer)` [S1, unofficial].
6. For each XY-edge tuple $(a,b,c,d)$, call `EdgeProcXY(LeafOrChild(n0, a), LeafOrChild(n1, b), LeafOrChild(n0, c), LeafOrChild(n1, d), indexBuffer)` [S1, unofficial].
7. For each XZ-edge tuple $(a,b,c,d)$, call `EdgeProcXZ(LeafOrChild(n0, a), LeafOrChild(n1, b), LeafOrChild(n0, c), LeafOrChild(n1, d), indexBuffer)` [S1, unofficial].

**EdgeProcYZ (Processing YZ-aligned edges):**
For four octree nodes $n_0, n_1, n_2, n_3$ forming a YZ-edge configuration, call `EdgeProcYZ(LeafOrChild(n0, 7), LeafOrChild(n1, 5), LeafOrChild(n2, 3), LeafOrChild(n3, 1), indexBuffer)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_mesh(root_node, vertex_buffer, index_buffer):
    # Sources do not specify the implementation of generate_vertex_indices.
    generate_vertex_indices(root_node, vertex_buffer)
    # Sources do not specify the implementation of cell_proc.
    cell_proc(index_buffer)

def face_proc_x(n0, n1, index_buffer):
    if n0 is None or n1 is None:
        return
    if n0.is_leaf and n1.is_leaf:
        return

    face_pairs = [(1, 0), (3, 2), (5, 4), (7, 6)]
    edge_xy_pairs = [(1, 0, 3, 2), (5, 4, 7, 6)]
    edge_xz_pairs = [(3, 2, 7, 6), (1, 0, 5, 4)]

    for a, b in face_pairs:
        face_proc_x(leaf_or_child(n0, a), leaf_or_child(n1, b), index_buffer)

    for a, b, c, d in edge_xy_pairs:
        # Sources do not specify the implementation of edge_proc_xy.
        edge_proc_xy(leaf_or_child(n0, a), leaf_or_child(n1, b), leaf_or_child(n0, c), leaf_or_child(n1, d), index_buffer)

    for a, b, c, d in edge_xz_pairs:
        # Sources do not specify the implementation of edge_proc_xz.
        edge_proc_xz(leaf_or_child(n0, a), leaf_or_child(n1, b), leaf_or_child(n0, c), leaf_or_child(n1, d), index_buffer)

def edge_proc_yz(n0, n1, n2, n3, index_buffer):
    # Sources do not specify the implementation of edge_proc_yz.
    edge_proc_yz(leaf_or_child(n0, 7), leaf_or_child(n1, 5), leaf_or_child(n2, 3), leaf_or_child(n3, 1), index_buffer)

def leaf_or_child(node, index):
    if node.is_leaf:
        return node
    return node.children[index]
```

**Parameters:**
- Not given in the sources.

**Edge Cases:**
- Null nodes are handled by early return in `FaceProcX` [S1, unofficial].
- Leaf nodes cause internal faces between two leaves to be skipped to avoid duplicate or invalid geometry [S1, unofficial].
- Adaptive boundaries are handled by the `LeafOrChild` helper, which ensures traversal continues into child nodes when a boundary exists, maintaining connectivity [G].

## Subtopics

### [Adaptive Octree Voxel Grid](18773-adaptive-octree-voxel-grid.md)
A dynamic volume representation that refines/coarsens based on simulation activity. Choose when memory optimization for sparse/dynamic scenes is required [G].

## Operating characteristics
- Time Complexity: Linear with respect to the number of octree nodes involved in the surface boundary [G].
- Memory Complexity: Proportional to the number of triangles generated [G].
- Strengths: Watertight mesh generation at adaptive boundaries without lookup tables [G].
- Limitations: Requires complex recursive traversal logic [G].
- When to use: Adaptive octree volume rendering where manifold mesh output is needed [G].
- When not to use: Static uniform grids where simpler methods suffice [G].

## Background
Originated in the context of procedural generation and adaptive volume rendering [S1, unofficial].

## Sources
[S1] Tsarpf/procgen, https://github.com/Tsarpf/procgen, fetched 2026-10-26 (unofficial)
