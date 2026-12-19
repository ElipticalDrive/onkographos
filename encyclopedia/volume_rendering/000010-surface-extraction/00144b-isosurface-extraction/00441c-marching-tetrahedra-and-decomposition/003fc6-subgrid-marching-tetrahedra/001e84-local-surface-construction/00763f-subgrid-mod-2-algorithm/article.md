# Subgrid Mod 2 Algorithm
## Overview
The Subgrid Mod 2 Algorithm is an ablation of Subgrid Marching Tetrahedra that restricts output to at most one intersection per edge, mimicking the connectivity of classic Marching Tetrahedra while utilizing exact input intersection locations to improve the accuracy of primal vertex positions [S1]. It solves the problem of vertex placement in isosurface extraction by averaging multiple true intersection points along an edge, thereby reducing geometric error compared to classic methods, though it cannot resolve complex topologies like multiple discs per tetrahedron [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A tetrahedral grid where each edge $i$ has a known set of true intersection locations with the zero set of the scalar field [S1]. Let $L_i = \{l_{i,1}, l_{i,2}, \dots, l_{i,n_i}\}$ be the list of intersection locations along edge $i$, where $n_i$ is the count of intersections [S1].
*   **Output:** A mesh with connectivity identical to classic Marching Tetrahedra, where each edge contains at most one vertex [S1]. The position of this vertex is the aggregated intersection location [S1].

**Data Structures:**
*   For each edge $i$ in the tetrahedral mesh, store the list of intersection coordinates $L_i$ and the intersection count $n_i$ [S1].
*   Compute the parity $p_i = n_i \bmod 2$ for each edge [S1].

**Steps:**
1.  **Determine Parity:** For each edge $i$, calculate the number of intersections $n_i$ [S1]. Compute the parity bit $p_i = n_i \bmod 2$ [S1]. This parity determines if the endpoints of edge $i$ lie on different sides of the closed surface $S$, which is sufficient for detecting sign changes as in marching tetrahedra [S1].
2.  **Aggregate Intersection Location:** Calculate the aggregated intersection location $v_i$ for edge $i$ by averaging all true intersection positions found on that edge [S1]:
    $$ v_i = \frac{1}{n_i} \sum_{j=1}^{n_i} l_{i,j} $$
    If $n_i = 0$, no vertex is placed on this edge [S1]. If $n_i = 1$, then $v_i = l_{i,1}$, which is the exact location of the zero set [S1].
3.  **Construct Mesh Connectivity:** Use the parity bits $p_i$ to determine the connectivity of the mesh within each tetrahedron, exactly as in classic Marching Tetrahedra [S1]. If an edge has $p_i = 1$, it contributes a vertex to the mesh; if $p_i = 0$, it does not [S1]. The resulting mesh has the same connectivity as classic Marching Tetrahedra [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def subgrid_mod_2(tetrahedra, vertex_signs, edge_intersections):
    """
    tetrahedra: List of tuples, each containing 4 vertex indices (v0, v1, v2, v3).
    vertex_signs: Dict or array mapping vertex index to +1 or -1.
    edge_intersections: Dict mapping edge tuple (min(v_i, v_j), max(v_i, v_j)) to a list of floats.
    
    Returns:
    vertices: List of 3D points.
    triangles: List of tuples of 3 vertex indices into vertices.
    """
    # Precompute edge parities and aggregated vertex positions
    edge_vertices = {}
    
    for edge, locations in edge_intersections.items():
        n_i = len(locations)
        if n_i == 0:
            continue
        
        parity = n_i % 2
        
        # Aggregate intersection location by averaging all true positions
        avg_location = sum(locations) / n_i
        
        # Only place a vertex if parity indicates a sign change (odd number of intersections)
        if parity == 1:
            edge_vertices[edge] = avg_location
            
    # Map edges to vertex indices
    vertices_list = []
    vertex_map = {}
    
    for edge, pos in edge_vertices.items():
        idx = len(vertices_list)
        vertices_list.append(pos)
        vertex_map[edge] = idx
        
    # Standard 16-case Marching Tetrahedra lookup table [G]
    # Maps a 4-bit vertex sign mask to a list of triangles (each triangle is 3 edge indices 0-5)
    MT_LOOKUP = {
        0: [], 1: [[0]], 2: [[1]], 3: [[0, 1]], 4: [[2]], 5: [[0, 2]], 6: [[1, 2]], 7: [[0, 1, 2]],
        8: [[3]], 9: [[0, 3]], 10: [[1, 3]], 11: [[0, 1, 3]], 12: [[2, 3]], 13: [[0, 2, 3]], 14: [[1, 2, 3]], 15: [[0, 1, 2], [0, 2, 3]]
    }
    
    # Edge ordering for a tetrahedron (v0,v1,v2,v3):
    # 0:(0,1), 1:(0,2), 2:(0,3), 3:(1,2), 4:(1,3), 5:(2,3)
    TET_EDGES = [
        (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)
    ]
    
    triangles_list = []
    
    for tet in tetrahedra:
        # Compute 4-bit mask from vertex signs (standard MT step)
        mask = 0
        for i in range(4):
            if vertex_signs[tet[i]] < 0:
                mask |= (1 << i)
        
        # Retrieve triangle edge indices from the classic lookup table
        tri_edges = MT_LOOKUP.get(mask, [])
        
        for tri in tri_edges:
            v_indices = []
            for edge_idx in tri:
                edge = TET_EDGES[edge_idx]
                edge_key = (min(tet[edge[0]], tet[edge[1]]), max(tet[edge[0]], tet[edge[1]]))
                if edge_key in vertex_map:
                    v_indices.append(vertex_map[edge_key])
            
            if len(v_indices) == 3:
                triangles_list.append(tuple(v_indices))
                
    return vertices_list, triangles_list
```

**Parameters:**
*   Not given in the sources.

**Edge Cases and Pitfalls:**
*   If $n_i = 0$, no vertex is placed on this edge [S1].
*   If $n_i > 0$ but parity is 0 (even number of intersections), no vertex is placed, even though intersections exist [S1]. Limiting output to at most one intersection per edge results in the same mesh connectivity as classic Marching Tetrahedra [S1].
*   Averaging multiple intersections improves primal vertex position accuracy compared to classic methods, but precision issues in floating-point arithmetic may introduce small errors [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** In a $100^3$ grid comparison, Subgrid Mod 2 has slightly better geometric quality than Marching Tetrahedra [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Improves the accuracy of primal vertex positions compared to classic Marching Tetrahedra by using exact intersection locations [S1].
*   **Limitations:** Cannot produce more than one disc per tetrahedron, producing much more distortion than the full Subgrid Marching Tetrahedra algorithm [S1]. The error profile is much closer to classic Marching Tetrahedra than to Subgrid Marching Tetrahedra [S1].
*   **When to use:** When the mesh connectivity of classic Marching Tetrahedra is desired, but improved vertex accuracy is needed [S1].
*   **When not:** When complex topologies requiring multiple discs per tetrahedron are present [S1].

## Background
The Subgrid Mod 2 Algorithm was introduced as an ablation study in the paper "Subgrid Marching Tetrahedra" to investigate the importance of using all intersections along each edge versus just their parity [S1].

## Sources
[S1] Subgrid Marching Tetrahedra, https://arxiv.org/abs/2606.00454v1, fetched 2026-10-26
