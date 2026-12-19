# Octree Mesh Construction


## Overview
Octree Mesh Construction generates an isotopic triangular mesh from an implicit function defined over an octree structure [S1]. It solves the problem of surface extraction in sparse or hierarchical domains by placing vertices at edge midpoints and connecting them into closed chains per cell, ensuring topological correctness (isotopy) regardless of the octree's irregular subdivision [S1]. The method adapts resolution locally via octree subdivision and requires careful vertex connection to maintain isotopy [S1].

## How it works
**Inputs:** An octree where each leaf cell $C$ has an associated scalar function $F$ and gradient $\nabla F$ [S1]. The octree must be balanced such that for every leaf, either the function value range $\Box F(C)$ does not contain zero, or the squared gradient norm $\langle \Box \nabla F(C), \Box \nabla F(C) \rangle > 0$ [S1].
**Outputs:** A triangular mesh representing the isosurface $F(x)=0$ [S1].

**Data Structures:**
*   **Octree Node:** Contains bounding box, subdivision status, and references to children [G].
*   **Edge Vertices:** A vertex is placed at the geometric center of any octree edge where the scalar function signs differ at the two endpoints [S1].
*   **Face Segments:** Pairs of vertices on the same face are connected by line segments [S1].
*   **Cell Chains:** Closed loops of segments on the boundary of each cell [S1].

**Steps:**
1.  **Balance Octree:** Ensure the octree satisfies the isotopy condition: $0 \notin \Box F(C) \quad \vee \quad \langle \Box \nabla F(C), \Box \nabla F(C) \rangle > 0$ for all leaves $C$ [S1].
2.  **Place Vertices:** For every edge of the octree, if the function signs at the endpoints are opposite, create a vertex at the edge's center [S1].
3.  **Connect Face Segments:** For each face of the octree, identify pairs of vertices lying on that face and connect them with segments [S1].
4.  **Form Cell Chains:** For each cell, the segments on its boundary form one or more closed chains [S1].
5.  **Triangulate Chains:**
    *   If a cell contains two nested loops, connect them with triangles to form an annulus [S1].
    *   In all other cases (single loop), close the loop with triangles to form a topological disk [S1].
    *   *Note:* For top and bottom faces, the connection order does not affect isotopy if a vertical parametrizable direction is assumed [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_octree_mesh(octree_leaves, octree_edges, octree_faces, octree_cells):
    # Step 1: Ensure isotopy condition is met
    for leaf in octree_leaves:
        f_range = leaf.function_range
        grad_norm_sq = dot(leaf.gradient_range, leaf.gradient_range)
        if 0 in f_range and grad_norm_sq <= 0:
            raise ValueError("Isotopy condition violated")

    vertices = {}
    segments = []

    # Step 2: Place vertices at edge centers with sign change
    for edge in octree_edges:
        if edge.sign_start != edge.sign_end:
            center = (edge.node_start.position + edge.node_end.position) / 2.0
            vertices[edge.key] = center

    # Step 3: Connect vertices pairwise on faces
    for face in octree_faces:
        face_vertex_keys = [e.key for e in face.edges if e.key in vertices]
        if len(face_vertex_keys) < 2:
            continue
        for i in range(0, len(face_vertex_keys) - 1, 2):
            segments.append((vertices[face_vertex_keys[i]], vertices[face_vertex_keys[i+1]]))

    # Step 4 & 5: Form chains and triangulate per cell
    mesh_triangles = []
    for cell in octree_cells:
        cell_segments = [s for s in segments if s[0] in cell.boundary_edges and s[1] in cell.boundary_edges]
        chains = form_closed_chains(cell_segments)

        if len(chains) == 2:
            mesh_triangles.extend(triangulate_annulus(chains[0], chains[1]))
        else:
            for chain in chains:
                mesh_triangles.extend(triangulate_disk(chain))

    return mesh_triangles

def form_closed_chains(segments):
    # [G] Build adjacency graph from segments and extract cycles
    adj = {}
    for v1, v2 in segments:
        adj.setdefault(v1, []).append(v2)
        adj.setdefault(v2, []).append(v1)
    chains = []
    visited = set()
    for start in adj:
        if start in visited:
            continue
        chain = []
        curr = start
        while curr not in visited:
            visited.add(curr)
            chain.append(curr)
            neighbors = adj.get(curr, [])
            if not neighbors:
                break
            curr = neighbors[0]
        if len(chain) > 2:
            chains.append(chain)
    return chains

def triangulate_disk(chain):
    # [G] Fan triangulation from the first vertex
    triangles = []
    v0 = chain[0]
    for i in range(1, len(chain) - 1):
        triangles.append((v0, chain[i], chain[i+1]))
    return triangles

def triangulate_annulus(inner, outer):
    # [G] Connect corresponding vertices of two concentric loops
    triangles = []
    for i in range(len(inner)):
        j = (i + 1) % len(inner)
        k = (i + 1) % len(outer)
        triangles.append((inner[i], outer[i], outer[k]))
        triangles.append((inner[i], inner[j], outer[k]))
    return triangles
```

## Subtopics

### Octree-based Dual Contouring
Generates a mesh from noise data using an octree structure instead of a uniform voxel grid, intended for procedural terrain generation with LOD swapping [S2, unofficial]. It builds the octree recursively and then generates the mesh by allocating vertex and index buffers [S2, unofficial]. Unlike the isotopic method, it uses Dual Contouring principles [S2, unofficial].
*   **When to choose:** When procedural terrain generation with LOD swapping is required and Dual Contouring is preferred over isotopic marching [S2, unofficial].
*   **Pitfall:** Cannot generate meshes at different LOD levels without regenerating the octree, because the simplification function is controlled by resolution `res` during build [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Maintains isotopic topology even with irregular octree subdivision [S1]. Adapts to sparse data [G].
*   **Limitations:** Requires careful vertex connection to maintain isotopy [S1].
*   **When to use:** When topological correctness is critical in hierarchical/volumetric data [S1].
*   **When not:** When simple uniform grid extraction is sufficient and performance is paramount [G].

## Background
Introduced in the isotopic approximation framework for implicit curves and surfaces [S1]. The method ensures that the generated mesh is topologically equivalent to the implicit surface, even when the underlying grid is an irregular octree [S1]. It builds on the concept of placing vertices at edge midpoints and forming closed chains [S1].

## Sources
[S1] Isotopic approximation of implicit curves and surfaces, https://doi.org/10.1145/1057432.1057465, fetched 2026-10-29
[S2] DMeville/Unity-Fast-Dual-Contouring, https://github.com/DMeville/Unity-Fast-Dual-Contouring, fetched 2026-10-26 (unofficial)
