# Octree Mesh Construction


## Overview
Octree Mesh Construction generates an isotopic triangular mesh from an implicit function defined over an octree structure [S1]. It solves the problem of surface extraction in sparse or hierarchical domains by placing vertices at edge midpoints and connecting them into closed chains per cell, ensuring topological correctness regardless of the octree's irregular subdivision [S1]. The method adapts resolution locally via octree subdivision and requires careful vertex connection to maintain isotopy [S1].

## How it works
**Inputs:** An octree where each leaf cell $C$ has an associated scalar function $F$ and gradient $\nabla F$ [S1]. The octree must satisfy the isotopy precondition during subdivision: $0 \notin \Box F(C) \quad \vee \quad \langle \Box \nabla F(C), \Box \nabla F(C) \rangle > 0$ for all leaves $C$ [S1].
**Outputs:** A triangular mesh representing the isosurface $F(x)=0$ [S1].

**Data Structures:**
*   **Octree Node:** Contains bounding box, subdivision status, and references to children [G].
*   **Edge Vertices:** A vertex is placed at the geometric center of any octree edge where the scalar function signs differ at the two endpoints [S1].
*   **Face Segments:** Pairs of vertices on the same face are connected by line segments [S1].
*   **Cell Chains:** Closed loops of segments on the boundary of each cell [S1].

**Steps:**
1.  **Balance Octree:** After subdivision satisfies the isotopy precondition, balance the octree to ensure uniform leaf depth constraints [S1].
2.  **Place Vertices:** For every edge of the octree, if the function signs at the endpoints are opposite, create a vertex at the edge's center [S1].
3.  **Connect Face Segments:** For each face of the octree, connect these vertices pairwise with segments [S1].
4.  **Form Cell Chains:** For each cell, the segments on its boundary form one or more closed chains [S1].
5.  **Triangulate Chains:**
    *   If a cell contains two nested loops, connect them with triangles to form an annulus [S1].
    *   In all other cases (single loop), close the loop with triangles to form a topological disk [S1].
    *   *Note:* For top and bottom faces, the connection order does not affect isotopy if a vertical parametrizable direction is assumed [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_octree_mesh(octree_cells):
    # Step 1: Precondition - octree must be balanced such that
    # for every leaf C: 0 not in Box F(C) or ||Box grad F(C)||^2 > 0 [S1]
    # (Assumed satisfied by input octree construction)

    # Step 2: Place vertices at edge centers with opposite signs
    edge_to_vertex = {}  # Maps edge index to vertex index
    vertex_positions = []  # List of (x, y, z)
    vertex_id_counter = 0

    for cell in octree_cells:
        for edge in cell.edges:
            if edge.sign_start != edge.sign_end:
                mid = (edge.p_start + edge.p_end) / 2.0
                edge_to_vertex[edge.idx] = vertex_id_counter
                vertex_positions.append(mid)
                vertex_id_counter += 1

    # Step 3: Connect vertices pairwise on faces
    # The evidence states: "for each face of the octree we connect these vertices pairwise with segments" [S1]
    adjacency = {v: [] for v in range(vertex_id_counter)}

    for cell in octree_cells:
        for face in cell.faces:
            face_vertices = [edge_to_vertex[e.idx] for e in face.edges if e.idx in edge_to_vertex]
            # Connect vertices pairwise along the face perimeter [S1]
            # (If the source does not specify the pairing rule for 4 vertices, we connect adjacent vertices in the face's vertex list) [G]
            for i in range(len(face_vertices) - 1):
                v1, v2 = face_vertices[i], face_vertices[i+1]
                adjacency[v1].append(v2)
                adjacency[v2].append(v1)

    # Step 4 & 5: Form chains and triangulate per cell
    triangles = []
    for cell in octree_cells:
        # Collect vertices on this cell's boundary
        cell_vertices = set()
        for edge in cell.edges:
            if edge.idx in edge_to_vertex:
                cell_vertices.add(edge_to_vertex[edge.idx])

        # Extract cycles from the boundary graph
        visited = set()
        for start_v in cell_vertices:
            if start_v in visited:
                continue
            cycle = []
            curr = start_v
            prev = None
            while True:
                visited.add(curr)
                cycle.append(curr)
                # Move to next unvisited neighbor
                next_v = None
                for neighbor in adjacency[curr]:
                    if neighbor != prev:
                        next_v = neighbor
                        break
                if next_v is None or next_v == start_v:
                    break
                prev = curr
                curr = next_v

            if len(cycle) < 3:
                continue

            # Step 5: Triangulate
            # The source specifies handling two nested loops as an annulus, but does not provide the detection algorithm [G]
            # For a single loop, we construct a topological disk [S1]
            triangles.extend(triangulate_disk(cycle))

    return triangles, vertex_positions

def triangulate_disk(chain):
    triangles = []
    v0 = chain[0]
    for i in range(1, len(chain) - 1):
        triangles.append((v0, chain[i], chain[i+1]))
    return triangles
```

## Subtopics

### Octree-based Dual Contouring
Generates a mesh from noise data using an octree structure instead of a uniform voxel grid, intended for procedural terrain generation with LOD swapping [S2, unofficial]. It builds the octree recursively and then generates the mesh by allocating vertex and index buffers [S2, unofficial]. Unlike the isotopic method, it uses Dual Contouring principles [S2, unofficial].
*   **Steps:** Build the octree with `root = BuildOctree(glm::ivec3(-octreeSize / 2) + glm::ivec3(x, y, z), octreeSize, res)` [S2, unofficial]. Generate mesh from octree with `GenerateMeshFromOctree(root, verticies, indicies, vertexData)` [S2, unofficial]. Allocate and copy index buffer with `*indexBufferLength = indicies.size(); auto indexBufferSize = (*indexBufferLength) * sizeof(int); *indexBufferData = static_cast<int*>(malloc(indexBufferSize)); memcpy(*indexBufferData, indicies.data(), indexBufferSize)` [S2, unofficial]. Allocate and copy vertex buffer with `*vertexBufferLength = vertexData.size(); auto vertexBufferSize = (*vertexBufferLength) * sizeof(float); *vertexBufferData = static_cast<float*>(malloc(vertexBufferSize)); memcpy(*vertexBufferData, vertexData.data(), vertexBufferSize)` [S2, unofficial].
*   **Parameters:** `octreeSize` defines the bounding box dimensions of the octree along each axis [S2, unofficial]. `x, y, z` are integer offsets applied to the octree root position [S2, unofficial].
*   **Pitfall:** Cannot generate meshes at different LOD levels without regenerating the octree, because `BuildOctree` internally calls a simplification function controlled by `res` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Maintains isotopic topology even with irregular octree subdivision [S1]. Adapts to sparse data [S1].
*   **Limitations:** Requires careful vertex connection to maintain isotopy [S1].

## Background
Introduced in the isotopic approximation framework for implicit curves and surfaces [S1]. The method ensures that the generated mesh is topologically equivalent to the implicit surface, even when the underlying grid is an irregular octree [S1]. It builds on the concept of placing vertices at edge midpoints and forming closed chains [S1].

## Sources
[S1] Isotopic approximation of implicit curves and surfaces, https://doi.org/10.1145/1057432.1057465, fetched 2026-10-29
[S2] DMeville/Unity-Fast-Dual-Contouring, https://github.com/DMeville/Unity-Fast-Dual-Contouring, fetched 2026-10-26 (unofficial)
