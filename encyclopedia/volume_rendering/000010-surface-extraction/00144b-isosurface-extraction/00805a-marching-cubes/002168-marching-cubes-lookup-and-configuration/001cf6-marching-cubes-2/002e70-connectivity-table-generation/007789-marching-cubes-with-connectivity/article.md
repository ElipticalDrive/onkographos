# Marching Cubes with Connectivity

Also called: Connectivity-aware Marching Cubes, Marching Cubes with Adjacency Arrays

## Overview
Marching Cubes with Connectivity extends the standard Marching Cubes algorithm by explicitly computing and outputting adjacency relationships between mesh primitives (vertices, edges, and faces) during the surface extraction pass [S1]. While standard Marching Cubes produces a list of triangles, this method resolves topological ambiguities and generates adjacency arrays (vertex-to-edge, edge-to-face, face-to-vertex) in a single pass, ensuring a manifold mesh structure [S1]. Trade-offs include higher memory usage for adjacency storage versus the benefit of immediate neighborhood queries [G].

## How it works
**Inputs:**
- A 3D scalar field defined on a voxel grid [G].
- A scalar threshold value for isosurface extraction [G].

**Outputs:**
- A list of vertex positions [S1].
- A list of triangle indices (vertex references) [S1].
- Adjacency arrays: `vertex_to_edge`, `edge_to_face`, `face_to_vertex` [S1].

**Data Structures:**
The method relies on a predefined **Connectivity Table** with 256 entries, one for each possible 8-bit configuration index derived from the voxel corner signs [S1]. Each entry contains edge intersection flags indicating which of the 12 cube edges are intersected by the isosurface, and adjacency pointers defining how the resulting triangles share vertices and edges [S1].

The vertex and edge configurations use a hierarchical indexing scheme [S1]. Primary positions are denoted $P_0$ through $P_8$ [S1]. Neighbor counts or connectivity indices are denoted $N_{18}$ and $N_{26}$ [S1]. Specific edge/face connectivity cases within the 256 configurations are identified by subscripts such as $P_{2b-1}$, $P_{3c-2}$, and $P_{4g-8}$ [S1].

**Algorithm Steps:**
1. **Voxel Iteration:** Iterate through every voxel in the input grid [G].
2. **Configuration Index:** Compute the 8-bit configuration index $I$ by comparing the scalar field values at the 8 voxel corners against the threshold [S1].
3. **Table Lookup:** Retrieve the connectivity entry for index $I$ from the 256-entry table [S1].
4. **Vertex Generation:** For each intersected edge, compute the intersection point using linear interpolation and assign a unique global vertex ID [G].
5. **Triangle Generation:** Construct triangles based on the connectivity entry [S1].
6. **Adjacency Update:** Simultaneously update the adjacency arrays to record incident edges for vertices and incident faces for edges [S1].
7. **Ambiguity Resolution:** For ambiguous cases, the connectivity table explicitly resolves the topology to prevent non-manifold edges or holes [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_cubes_with_connectivity(grid, threshold):
    vertices = []
    triangles = []
    vertex_to_edge = {}
    edge_to_face = {}
    face_to_vertex = {}
    
    # Standard 12 edge corner mappings for a cube [G]
    EDGE_CORNERS = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    
    # Precomputed connectivity table: 256 entries [S1]
    # Each entry: {'edges': [edge_indices], 'triangles': [[v0, v1, v2], ...]}
    # Table content is predefined based on topology [G]
    conn_table = [...] 
    
    for z in range(grid.depth - 1):
        for y in range(grid.height - 1):
            for x in range(grid.width - 1):
                # 1. Compute configuration index
                corner_vals = [
                    grid[x, y, z], grid[x+1, y, z], grid[x+1, y+1, z], grid[x, y+1, z],
                    grid[x, y, z+1], grid[x+1, y, z+1], grid[x+1, y+1, z+1], grid[x, y+1, z+1]
                ]
                config_index = 0
                for i, val in enumerate(corner_vals):
                    if val >= threshold:
                        config_index |= (1 << i)
                
                # 2. Lookup connectivity
                entry = conn_table[config_index]
                
                # 3. Generate vertices and track local indices
                local_vertices = []
                for edge_idx in entry['edges']:
                    c0, c1 = EDGE_CORNERS[edge_idx]
                    # Compute corner positions assuming unit spacing
                    pos_map = [
                        (x, y, z), (x+1, y, z), (x+1, y+1, z), (x, y+1, z),
                        (x, y, z+1), (x+1, y, z+1), (x+1, y+1, z+1), (x, y+1, z+1)
                    ]
                    v0_pos = pos_map[c0]
                    v1_pos = pos_map[c1]
                    val0 = corner_vals[c0]
                    val1 = corner_vals[c1]
                    
                    if val0 == val1:
                        continue
                    t = (threshold - val0) / (val1 - val0)
                    pt = (v0_pos[0] + t*(v1_pos[0]-v0_pos[0]),
                          v0_pos[1] + t*(v1_pos[1]-v0_pos[1]),
                          v0_pos[2] + t*(v1_pos[2]-v0_pos[2]))
                        
                    v_id = len(vertices)
                    vertices.append(pt)
                    local_vertices.append(v_id)
                    
                    # Use corner indices to uniquely identify the geometric edge
                    e_id = (min(c0, c1), max(c0, c1))
                    vertex_to_edge.setdefault(v_id, []).append(e_id)

                # 4. Create triangles and update adjacencies
                for tri_verts in entry['triangles']:
                    g_v0 = local_vertices[tri_verts[0]]
                    g_v1 = local_vertices[tri_verts[1]]
                    g_v2 = local_vertices[tri_verts[2]]
                    
                    f_id = len(triangles)
                    triangles.append((g_v0, g_v1, g_v2))
                    face_to_vertex[f_id] = (g_v0, g_v1, g_v2)
                    
                    edges = [(g_v0, g_v1), (g_v1, g_v2), (g_v2, g_v0)]
                    for e in edges:
                        e_id = (min(e[0], e[1]), max(e[0], e[1]))
                        edge_to_face.setdefault(e_id, []).append(f_id)

    return vertices, triangles, vertex_to_edge, edge_to_face, face_to_vertex
```

**Parameters:**
- **Connectivity Table Size:** 256 entries [S1].
- **Threshold:** Scalar value for isosurface extraction [G].

**Edge Cases and Pitfalls:**
- **Ambiguous Cases:** Configurations 10, 26, 115, and 121 are topologically ambiguous; the vertex signs alone do not uniquely determine the surface topology [S1].
- **Precision:** Linear interpolation assumes linear variation within the voxel [G].
- **Boundaries:** Voxels on the grid boundary have fewer neighbors; the algorithm must handle missing corners or clamp indices appropriately [G].

## Subtopics

### Standard Marching Cubes
Produces only vertices and triangles without explicit adjacency data. Use when memory is constrained and neighborhood queries are not needed. [Link](5782-marching-cubes.md)

### Dual Contouring
Uses a dual grid and optimization to preserve sharp features. Use when feature preservation is critical over topological simplicity. [Link](5784-dual-contouring.md)

## Operating characteristics
- **Time Complexity:** $O(V)$, where $V$ is the number of voxels. The constant overhead per voxel includes table lookup and adjacency updates [S1].
- **Memory Complexity:** $O(F + E + V)$, where $F$, $E$, and $V$ are the number of faces, edges, and vertices in the output mesh, respectively. This accounts for the storage of adjacency arrays [S1].
- **Strengths:** Provides immediate access to mesh topology, enabling efficient downstream operations like smoothing or subdivision [G]. Resolves ambiguities deterministically [S1].
- **Limitations:** Higher memory usage due to adjacency arrays [G]. Slightly higher computational overhead per voxel compared to standard Marching Cubes due to adjacency bookkeeping [G].
- **When to Use:** When the mesh topology is required for subsequent processing steps that rely on neighborhood relationships [G].
- **When Not to Use:** When only a visual representation is needed and memory is extremely limited [G].

## Background
The method is described in [S1]. It builds upon the foundational Marching Cubes algorithm by adding explicit connectivity information to the output, addressing the need for manifold meshes in applications requiring topological consistency [G].

## Sources
[S1] Marching cubes method with connectivity, https://doi.org/10.1109/icip.1999.819613, fetched 2026-10-26
