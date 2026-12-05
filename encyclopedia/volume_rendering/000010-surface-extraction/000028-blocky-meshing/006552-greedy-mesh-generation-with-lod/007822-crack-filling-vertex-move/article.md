# Crack Filling: Vertex Move

Also called: Vertex Move

## Overview
Crack Filling: Vertex Move eliminates visual cracks at boundaries between adjacent terrain meshes of different levels of detail (LOD) during surface extraction [S1, unofficial]. It resolves geometric discontinuity by moving vertices in the higher-detail mesh to the adjacent edge in the lower-detail mesh, then connecting the two meshes with a zero-area triangle [S1, unofficial]. Unlike [Crack Filling: Exact Triangle](23902-crack-filling-exact-triangle.md), which preserves original geometry but causes shading discontinuities, this method merges boundaries by moving vertices, though it introduces normal vector mismatches [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Higher-LOD mesh ($M_H$), lower-LOD mesh ($M_L$), and the boundary edge in $M_L$ adjacent to the crack [S1, unofficial].
- Output: Modified $M_H$ with the crack filled [S1, unofficial].

**Data Structures:**
- Vertices are stored as 3D coordinates $(x, y, z)$ [G].
- Normals are stored as unit vectors $(n_x, n_y, n_z)$ [G].
- Triangles are defined by indices into the vertex array [G].

**Steps:**
1. Identify the boundary edge in $M_L$ that corresponds to the gap in $M_H$ [S1, unofficial].
2. Locate the vertex $v_H$ in $M_H$ adjacent to the crack that requires adjustment [S1, unofficial].
3. Move $v_H$ to the position of the adjacent edge in $M_L$ [S1, unofficial].
4. Connect the two meshes with a zero-area triangle using the moved vertex and the vertices of the lower-LOD edge [S1, unofficial].
5. Update the normal vectors for the affected vertices [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def crack_fill_vertex_move(mesh_high, mesh_low, boundary_edge_indices, boundary_vertex_index):
    # boundary_edge_indices: indices of the two vertices in mesh_low defining the adjacent edge
    # boundary_vertex_index: index of the vertex in mesh_high adjacent to the crack
    v_l1 = mesh_low.vertices[boundary_edge_indices[0]]
    v_l2 = mesh_low.vertices[boundary_edge_indices[1]]
    
    # Move the vertex in the higher level of detail to the adjacent edge in the lower level of detail
    mesh_high.vertices[boundary_vertex_index] = v_l1
    
    # Connect the two meshes with a zero-area triangle
    mesh_high.triangles.append([boundary_vertex_index, boundary_edge_indices[0], boundary_edge_indices[1]])
    
    # Update the normal vectors for the affected vertices
    update_normals(mesh_high, [boundary_vertex_index, boundary_edge_indices[0], boundary_edge_indices[1]])
```

**Pitfalls:**
- The density of normal vector data is higher on one side of the crack, creating a mismatch in interpolated normal vectors and a visible seam [S1, unofficial].

## Subtopics

### Crack Filling: Flange
Crack Filling: Flange attaches extra triangles to the higher-detail mesh that extend outward from the mesh as well as downward to hide the crack [S1, unofficial]. Unlike Vertex Move, it does not alter vertex positions, but the triangles belonging to a flange penetrate the terrain surface, causing depth buffer artifacts when additive lighting passes are rendered [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Effectively closes geometric gaps by merging boundaries [S1, unofficial].
- **Limitations:** The density of normal vector data is higher on one side of the crack, creating a mismatch in interpolated normal vectors and a visible seam [S1, unofficial].
- **When to use:** Not given in the sources.

## Background
Originated in voxel-based terrain rendering systems, specifically described in Eric Lengyel's work on voxel-based terrain for real-time virtual simulations [S1, unofficial]. The method is part of a family of crack-filling techniques designed to handle LOD transitions in greedy meshing [S1, unofficial].

## Sources
[S1] Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
