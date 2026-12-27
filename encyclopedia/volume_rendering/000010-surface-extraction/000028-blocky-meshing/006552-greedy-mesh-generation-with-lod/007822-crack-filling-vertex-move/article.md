# Crack Filling: Vertex Move

Also called: Vertex Move

## Overview
Crack Filling: Vertex Move resolves geometric discontinuities at boundaries between adjacent terrain meshes of different levels of detail (LOD) during surface extraction [S1, unofficial]. It resolves the gap by moving vertices in the higher-detail mesh to the adjacent edge in the lower-detail mesh, then connecting the two meshes with a zero-area triangle [S1, unofficial]. Unlike [Crack Filling: Exact Triangle](23902-crack-filling-exact-triangle.md), which preserves the original geometry of both LODs but introduces severe shading discontinuities due to horizontal triangle normals, this method merges boundaries by altering vertex positions, though it introduces normal vector mismatches [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Higher-LOD mesh ($M_H$), lower-LOD mesh ($M_L$), and the boundary edge in $M_L$ adjacent to the crack [S1, unofficial].
- Output: Modified $M_H$ with the crack filled [S1, unofficial].

**Data Structures:**
- Vertices are stored as 3D coordinates $(x, y, z)$ [G].
- Normals are stored as unit vectors $(n_x, n_y, n_z)$ [G].
- Triangles are defined by indices into the vertex array [G].

**Steps:**
1. Move vertices in the higher level of detail to the adjacent edge in the lower level of detail [S1, unofficial].
2. Connect the two meshes with a zero-area triangle [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
Not given in the sources.

**Pitfalls:**
- The density of normal vector data is higher on one side of the crack, creating a mismatch in interpolated normal vectors and a visible seam [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def crack_fill_vertex_move(mesh_high, mesh_low, boundary_edge_indices, boundary_vertex_index):
    # boundary_edge_indices: indices of the two vertices in mesh_low defining the adjacent edge
    # boundary_vertex_index: index of the vertex in mesh_high adjacent to the crack
    v_l1 = mesh_low.vertices[boundary_edge_indices[0]]
    
    # Move the vertex in the higher level of detail to the adjacent edge in the lower level of detail
    mesh_high.vertices[boundary_vertex_index] = v_l1
    
    # Connect the two meshes with a zero-area triangle
    mesh_high.triangles.append([boundary_vertex_index, boundary_edge_indices[0], boundary_edge_indices[1]])
    
    # Update normals; sources do not specify the exact method
```

## Subtopics

### [Crack Filling: Exact Triangle](23902-crack-filling-exact-triangle.md)
Fills cracks at boundaries between adjacent terrain meshes of different levels of detail (LOD) by inserting a single triangle that connects existing vertices from both meshes. Unlike Vertex Move, which alters vertex positions to merge boundaries, this method preserves the original geometry of both LODs but creates serious difficulties for texturing and shading because the new triangle’s normal vector points horizontally in stark contrast to the surrounding triangles. When to choose it: Not given in the sources. [Crack Filling: Exact Triangle](23902-crack-filling-exact-triangle.md)

### Crack Filling: Flange
Attaches extra triangles to the higher-detail mesh that extend outward from the mesh as well as downward to hide the crack [S1, unofficial]. Unlike Vertex Move, it covers the crack by adding geometry rather than moving existing vertices, but the triangles belonging to a flange penetrate the terrain surface, causing depth buffer artifacts when additive lighting passes are rendered [S1, unofficial]. When to choose it: Not given in the sources.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** The density of normal vector data is higher on one side of the crack, creating a mismatch in interpolated normal vectors and a visible seam [S1, unofficial].
- **When to use:** Not given in the sources.

## Background
Described in the context of voxel-based terrain rendering for real-time virtual simulations [S1, unofficial].

## Sources
[S1] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
