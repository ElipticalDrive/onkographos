# Connectivity Table Generation

Also called: MC Connectivity Table, Vertex Index Mapping

## Overview
Connectivity Table Generation is the post-processing step in Marching Cubes 2 that maps the edge indices defined in the standard `tri_table` to actual vertex indices within the voxel grid [S1, unofficial]. It solves the problem of translating topological triangle definitions into geometric mesh data by resolving which grid vertices lie on the isosurface for each active edge [S1, unofficial]. It differs from sibling methods like [Extended Marching Cubes Lookup Table](2187-extended-marching-cubes-lookup-table.md) by focusing specifically on the vertex-index resolution phase rather than the triangle topology definition itself [G].

## How it works
**Inputs and Outputs:**
- Input: `tri_table` (256 cases, each containing 18 integers representing edge indices), `_mc_verts` (a mapping from edge index to vertex index) [S1, unofficial].
- Output: A connectivity table (or vertex index array) where each entry corresponds to a vertex index for a triangle vertex [S1, unofficial].

**Data Structures:**
- `tri_table`: A 2D array of size $256 \times 18$. Each row represents a cube case. The 18 integers are grouped into triplets $(e_1, e_2, e_3)$ representing the three edges of a triangle. A value of $-1$ indicates no triangle [S1, unofficial].
- `_mc_verts`: A lookup array or function that maps an edge index $e \in \{1, \dots, 12\}$ to the corresponding vertex index $v$ in the voxel grid [S1, unofficial].

**Numbered Steps:**
1. Iterate through all 256 cases of the Marching Cubes `tri_table` [S1, unofficial].
2. For each case, map the edge indices from `tri_table` to vertex indices using `_mc_verts` to build a connectivity table [S1, unofficial].
3. If an edge index is not found or is $0$, assign $0$ to the connectivity table entry; otherwise assign the found vertex index [S1, unofficial].

**Formulas:**
Let $T$ be a row from `tri_table` containing edge indices $e_i$. The connectivity table entry $C_i$ is computed as:
$$
C_i = \begin{cases} 
0 & \text{if } e_i \le 0 \text{ or } e_i \notin \text{domain}(\text{\_mc\_verts}) \\
\text{\_mc\_verts}[e_i] & \text{otherwise}
\end{cases}
$$
where $e_i \in \{1, \dots, 12\}$ denotes the active edge index and $\text{\_mc\_verts}$ is the edge-to-vertex mapping [S1, unofficial].

**Parameters:**
- `tri_table`: Standard Marching Cubes table. Not given in the sources. [S1, unofficial]
- `_mc_verts`: Mapping from edge index to vertex index. Not given in the sources. [S1, unofficial]

**Edge Cases and Pitfalls:**
- Edge indices of $-1$ or $0$ must be handled explicitly to avoid invalid vertex lookups [S1, unofficial].
- If an edge index is not present in `_mc_verts`, it should be mapped to $0$ or a null value [S1, unofficial].
- Precision issues are minimal as this is a discrete lookup process [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_connectivity_table(tri_table, _mc_verts):
    """
    Generate a connectivity table from Marching Cubes tri_table.
    
    Args:
        tri_table: List of 256 cases, each case is a list of 18 integers (edge indices).
        _mc_verts: Dictionary or array mapping edge index (1-12) to vertex index.
        
    Returns:
        connectivity_table: List of 256 cases, each case is a list of 18 integers (vertex indices).
    """
    connectivity_table = []
    
    for case in tri_table:
        vertex_indices = []
        for edge_idx in case:
            if edge_idx <= 0 or edge_idx not in _mc_verts:
                vertex_indices.append(0)
            else:
                vertex_indices.append(_mc_verts[edge_idx])
        connectivity_table.append(vertex_indices)
    
    return connectivity_table
```

## Subtopics

### [Marching Cubes with Connectivity](23733-marching-cubes-with-connectivity.md)
Marching Cubes with Connectivity extends the standard Marching Cubes algorithm by explicitly computing and outputting adjacency relationships between mesh primitives (vertices, edges, and faces) during the surface extraction pass. While standard Marching Cubes produces a list of triangles, this method resolves topological ambiguities and generates adjacency arrays (vertex-to-edge, edge-to-face, face-to-vertex) in a single pass, ensuring a manifold mesh structure. Trade-offs include higher memory usage for adjacency storage versus the benefit of immediate neighborhood queries [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per voxel, as it involves a fixed-size lookup for each of the 256 cases [G].
- **Memory Complexity:** $O(1)$ per voxel, storing 18 vertex indices per case [G].
- **Strengths:** Simple, fast, and deterministic [G].
- **Limitations:** Requires a pre-computed `_mc_verts` mapping. Does not handle topological ambiguities [G].

## Background
Connectivity Table Generation is a standard step in the Marching Cubes algorithm, originally described by Lorensen and Cline in 1987 [G]. It is widely used in medical imaging and scientific visualization for surface extraction from volumetric data [G].

## Sources
[S1] JuliaGeometry/Meshing.jl, https://github.com/JuliaGeometry/Meshing.jl, fetched 2026-10-27 (unofficial)
