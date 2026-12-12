# Marching Cubes with Disjoint Patch Decomposition

Also called: Disjoint patch MC, MC with edge grouping

## Overview
Marching Cubes with Disjoint Patch Decomposition is a topologically correct isosurface extraction method that resolves the ambiguity of the standard 256-case lookup table by decomposing the cube's interior into disjoint surface patches [S1, unofficial]. Unlike standard Marching Cubes, which fails to guarantee manifold connectivity in the 8 ambiguous cases, this method uses a graph-based coloring scheme on the cube's edge connectivity to ensure that the resulting surface is a valid manifold without non-manifold edges [S1, unofficial]. It sets itself apart from siblings like [Hermite Dual Marching Cubes](2197-hermite-dual-marching-cubes.md) by operating on a tetrahedral decomposition of the cube with face and cube centers, and from [Marching Cubes Ambiguity Resolution](22821-marching-cubes-ambiguity-resolution.md) by explicitly grouping edges into disjoint components via transitive closure [S1, unofficial].

## How it works
The method processes each voxel cube independently [S1, unofficial]. It defines a local coordinate system with 15 reference points: 8 vertices, 6 face centers, and 1 cube center [S1, unofficial]. It decomposes the cube into tetrahedra to define edge connectivity, determines which edges are cut by the isosurface, and then groups the uncut edges into connected components to resolve topological ambiguities [S1, unofficial]. Finally, it assigns disjoint patch IDs to the cut edges to generate the surface geometry [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `vals`: Array of 15 scalar values corresponding to the 15 points in the cube (8 vertices, 6 face centers, 1 center) [S1, unofficial].
- `theta`: The isovalue threshold. Default is 0.7 [S1, unofficial].
- `case_id`: The 8-bit vertex sign pattern (0-255) derived from the 8 cube vertices [S1, unofficial].

**Outputs:**
- `edgeGroup`: A 24-bit integer encoding the patch assignment for the 6 cube edges. Each 4-bit field represents one edge. Values 0-2 represent distinct disjoint patches; value 3 represents an uncut/ambiguous edge [S1, unofficial].
- `points_by_patch`: A dictionary mapping patch IDs to lists of 3D intersection points [S1, unofficial].

### Data Structures
1.  **Point Indices (15 total):**
    -   Indices 0-7: Cube vertices [S1, unofficial].
    -   Indices 8-13: Face centers (one per face) [S1, unofficial].
    -   Index 14: Cube center [S1, unofficial].
2.  **Face Definition (`cubefaces`):**
    -   `cubefaces[6][4]` defines the 4 vertices for each of the 6 faces [S1, unofficial].
    -   Face 0: `{0, 2, 6, 4}`
    -   Face 1: `{1, 5, 7, 3}`
    -   Face 2: `{0, 4, 5, 1}`
    -   Face 3: `{2, 3, 7, 6}`
    -   Face 4: `{0, 1, 3, 2}`
    -   Face 5: `{4, 6, 7, 5}` [S1, unofficial].
3.  **Edge Map:**
    -   A mapping from unique edge indices (defined by vertex pairs) to sequential IDs $0 \dots N-1$ [S1, unofficial].
    -   Edge ID calculation: $\text{edge\_id} = \min(u, v) \times 100 + \max(u, v)$, where $u, v$ are point indices [S1, unofficial].
4.  **Adjacency Graph:**
    -   An adjacency list representing connectivity between the mapped edge IDs [S1, unofficial].
5.  **Edge Group (`edgeGroup[256]`):**
    -   A lookup table of 256 unsigned integers [S1, unofficial].
    -   Each integer encodes the 6 cube edges [S1, unofficial].
    -   Bits 0-3: Edge 0 patch ID.
    -   Bits 4-7: Edge 1 patch ID.
    -   ...
    -   Bits 20-23: Edge 5 patch ID.
    -   Encoding: 4 bits per edge. Values 0-2 are patch IDs; 3 is uncut [S1, unofficial].

### Numbered Steps

1.  **Define Tetrahedra for Connectivity:**
    Decompose the cube into tetrahedra to establish which edges are connected within the volume [S1, unofficial]. For each face $f$ (0-5), create 4 tetrahedra using the face vertices, the face center ($8+f$), and the cube center (14) [S1, unofficial].
    For $j = 0 \dots 3$:
    $$ \text{Tet} = \{ \text{cubefaces}[f][(j+1)\&3], \text{cubefaces}[f][j], 8+f, 14 \} $$ [S1, unofficial].

2.  **Build Edge Map:**
    Iterate over all edges of all tetrahedra [S1, unofficial]. An edge is defined by a pair of point indices $(u, v)$ [S1, unofficial].
    Compute a unique integer ID for each edge:
    $$ \text{edge\_id} = \min(u, v) \times 100 + \max(u, v) $$ [S1, unofficial].
    Map each unique `edge_id` to a sequential index $k \in \{0, \dots, N-1\}$ [S1, unofficial].

3.  **Build Graph of Edges:**
    Construct an adjacency graph where nodes are the mapped edge indices [S1, unofficial].
    For each tetrahedron, iterate over all pairs of its 6 edges [S1, unofficial]. The 6 edges of a tetrahedron with vertices $A,B,C,D$ are defined by index pairs $(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)$ corresponding to vertex indices $i[6]=\{0,0,0,1,1,2\}$ and $j[6]=\{1,2,3,2,3,3\}$ [S1, unofficial].
    For each pair of edges $(k, ks)$ with $ks > k$ in the same tetrahedron, add an undirected edge between their mapped indices in the adjacency list `graph` [S1, unofficial].

4.  **Compute Scalar Values:**
    For the current cube case, determine the scalar value for all 15 points [S1, unofficial]:
    -   Vertices 0-7: Value is 0 or 1 based on the case bits (sign of the field relative to `theta`) [S1, unofficial].
    -   Face centers 8-13: Average of the 4 vertex values of the corresponding face [S1, unofficial].
    -   Cube center 14: Average of the 8 vertex values [S1, unofficial].

5.  **Mark Edges:**
    For each of the 6 cube edges encoded in the lookup table, determine if it is cut by the isosurface [S1, unofficial].
    Let $u, v$ be the vertex indices of a cube edge.
    $$ \text{cut} = (\text{vals}[u] > \theta) \oplus (\text{vals}[v] > \theta) $$ [S1, unofficial].
    -   If `cut` is true, mark the edge as 0 (cut) [S1, unofficial].
    -   If `cut` is false, mark the edge as -1 (uncut/ambiguous) [S1, unofficial].

6.  **Compute Connected Components of Uncut Edges:**
    Build an adjacency matrix $A$ for the uncut edges [S1, unofficial]. $A(u, v) = 1$ if both $u$ and $v$ are uncut edges (-1) and are connected in the `graph` (from Step 3) [S1, unofficial].
    Compute the transitive closure of $A$ by iterating:
    $$ A = \text{sign}(A \times A) $$ [S1, unofficial].
    until convergence [S1, unofficial]. This identifies all uncut edges that are topologically connected within the ambiguous regions [S1, unofficial].

7.  **Color Cut Edges into Disjoint Patches:**
    Initialize all cut edges (marked 0) as uncolored [S1, unofficial].
    Iterate through all cut edges [S1, unofficial]. If an edge is uncolored:
    -   Assign a new color ID (patch ID) starting from 0 [S1, unofficial].
    -   Propagate this color ID to all other cut edges connected to it in the graph, using the transitive closure matrix $A$ to determine connectivity [S1, unofficial].
    -   Increment the color ID for the next uncolored cut edge [S1, unofficial].
    -   Note: The maximum number of disjoint patches is small (typically 2-3 per cube) [G].

8.  **Generate Lookup Code:**
    Construct the 24-bit integer for `edgeGroup[case_id]` [S1, unofficial].
    For each of the 6 cube edges (index $i = 0 \dots 5$):
    -   Retrieve the patch mark $mkid$ (from Step 7, or -1 if uncut) [S1, unofficial].
    -   Map $mkid$ to a 4-bit value:
        $$ \text{val} = \begin{cases} 3 & \text{if } mkid = -1 \\ mkid - 1 & \text{if } mkid \ge 0 \end{cases} $$ [S1, unofficial].
    -   Pack `val` into bits $4i \dots 4i+3$ of the integer [S1, unofficial].

9.  **Generate Geometry (Post-Processing):**
    Using the `edgeGroup` code and the scalar values, generate the surface points [S1, unofficial].
    For each cube edge $i$ (0-5):
    -   Extract `patchid` from the code: `(code >> (2 * i)) & 3` [S1, unofficial].
    -   Identify the two vertices $v_1, v_2$ of the edge [S1, unofficial].
    -   If `patchid` == 3, the edge is uncut; skip [S1, unofficial].
    -   Otherwise, calculate the intersection point:
        $$ w = \frac{\theta - \text{vals}[v_1]}{\text{vals}[v_2] - \text{vals}[v_1]} $$ [S1, unofficial].
        $$ \text{point} = \text{lerp}(v_1, v_2, w) $$ [S1, unofficial].
    -   Accumulate the point into a buffer associated with `patchid` [S1, unofficial].
    -   After processing all edges, average the points for each patch ID to produce a single representative point per patch (or use the list to form triangles/quads depending on the specific mesh output format) [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_cubes_disjoint_patch(vals, theta, case_id):
    """
    vals: list of 15 floats (0-7 vertices, 8-13 face centers, 14 cube center)
    theta: float, isovalue
    case_id: int, 0-255
    Returns: edge_group (int), points_by_patch (dict: int -> list of points)
    """
    
    # 1. Define Face Vertices
    cubefaces = [
        [0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1],
        [2, 3, 7, 6], [0, 1, 3, 2], [4, 6, 7, 5]
    ]
    
    # 2. Build Edge Map and Graph
    edge_map = {}
    next_id = 0
    graph = {}
    
    def get_edge_id(u, v):
        key = (min(u, v), max(u, v))
        if key not in edge_map:
            edge_map[key] = next_id
            graph[next_id] = set()
            next_id += 1
        return edge_map[key]
        
    for f in range(6):
        face_verts = cubefaces[f]
        face_center = 8 + f
        cube_center = 14
        for j in range(4):
            v0 = face_verts[(j + 1) & 3]
            v1 = face_verts[j]
            v2 = face_center
            v3 = cube_center
            tet_verts = [v0, v1, v2, v3]
            tet_edge_indices = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
            
            mapped_edges = [get_edge_id(tet_verts[i], tet_verts[j]) for i, j in tet_edge_indices]
            
            for k in range(6):
                for ks in range(k + 1, 6):
                    u = mapped_edges[k]
                    v = mapped_edges[ks]
                    graph[u].add(v)
                    graph[v].add(u)
                    
    # 3. Compute Scalar Values for Face Centers and Cube Center
    for f in range(6):
        face_verts = cubefaces[f]
        vals[8 + f] = sum(vals[v] for v in face_verts) / 4.0
    vals[14] = sum(vals[v] for v in range(8)) / 8.0
    
    # 4. Mark the 6 cube edges encoded in the lookup table
    cube_edges = [
        (0, 1), (1, 3), (3, 2), (2, 0), # Face 4
        (4, 5), (5, 7)                   # First 2 edges of Face 5
    ]
    edge_marks = []
    for u, v in cube_edges:
        cut = (vals[u] > theta) != (vals[v] > theta)
        edge_marks.append(0 if cut else -1)
        
    # 5. Compute Transitive Closure of Uncut Edges
    n_edges = len(edge_map)
    adj = [[0] * n_edges for _ in range(n_edges)]
    for u in range(n_edges):
        for v in graph[u]:
            if edge_marks[u] == -1 and edge_marks[v] == -1:
                adj[u][v] = 1
                
    for k in range(n_edges):
        for i in range(n_edges):
            if adj[i][k]:
                for j in range(n_edges):
                    adj[i][j] = max(adj[i][j], adj[i][k] * adj[k][j])
                    
    # 6. Color Cut Edges into Disjoint Patches
    edge_patches = [-1] * len(cube_edges)
    patch_id = 0
    visited = [False] * len(cube_edges)
    
    for i in range(len(cube_edges)):
        if edge_marks[i] == 0 and not visited[i]:
            current_patch = patch_id
            patch_id += 1
            stack = [i]
            visited[i] = True
            edge_patches[i] = current_patch
            
            while stack:
                curr = stack.pop()
                curr_mapped = get_edge_id(*cube_edges[curr])
                for neighbor_mapped in graph[curr_mapped]:
                    for j in range(len(cube_edges)):
                        if get_edge_id(*cube_edges[j]) == neighbor_mapped:
                            if edge_marks[j] == 0 and not visited[j]:
                                visited[j] = True
                                edge_patches[j] = current_patch
                                stack.append(j)
                            break
                            
    # 7. Generate Lookup Code
    edge_group = 0
    for i in range(6):
        mkid = edge_patches[i]
        val = 3 if mkid == -1 else mkid - 1
        edge_group |= (val << (4 * i))
        
    # 8. Generate Points
    points_by_patch = {}
    for i in range(6):
        mkid = edge_patches[i]
        if mkid == 3:
            continue
        u, v = cube_edges[i]
        w = (theta - vals[u]) / (vals[v] - vals[u])
        point = lerp(vals[u], vals[v], w)
        if mkid not in points_by_patch:
            points_by_patch[mkid] = []
        points_by_patch[mkid].append(point)
        
    return edge_group, points_by_patch

def lerp(v1, v2, w):
    return v1 + w * (v2 - v1)
```

### Parameters
-   `theta`: The isovalue threshold. Default value is 0.7 [S1, unofficial].

### Edge Cases and Pitfalls
-   **Precision:** Floating-point comparisons for `vals[u] > theta` must be consistent. Use strict inequality as defined [S1, unofficial].
-   **Boundaries:** The method assumes a single cube. Boundary conditions must be handled by the caller (e.g., clamping or padding) [G].
-   **Degenerate Input:** If `vals[u] == vals[v]`, the edge is uncut (-1). If `vals[u] == theta`, the edge is uncut [S1, unofficial].
-   **Non-Manifold Geometry:** The disjoint patch decomposition ensures manifold connectivity within the cube. However, connectivity between cubes must be handled by the global mesh structure [G].

## Subtopics

### [Ambiguous Face Handling with Connected Components](6727-ambiguous-face-handling-with-connected-components.md)
This method handles ambiguous faces in contouring to avoid non-manifold edges by selecting specific connected components (white vs. blue) based on the number of ambiguous faces per cell. It prevents non-manifold geometry by choosing white components when only one ambiguous face exists per cell, and blue components when a cell contains three ambiguous faces with multiple blue components.

### [Mesh Extraction](14720-mesh-extraction.md)
Mesh Extraction converts the Patch-Grid implicit representation into a valid triangle mesh by restricting surface generation to specific grid cells. It sets itself apart from standard Marching Cubes by applying the algorithm only to cells containing a single surface patch or to a subdivided merge grid for intersecting regions, thereby ensuring validity through patch and merge loss constraints.

## Operating characteristics
-   **Time Complexity:** $O(1)$ per cube, as the number of vertices, faces, and edges is constant (15 points, 6 faces, 12 edges). The graph operations are bounded by a small constant [G].
-   **Memory Complexity:** $O(1)$ per cube for local data structures. The `edgeGroup` lookup table is 256 integers (1 KB) [S1, unofficial].
-   **Measured Performance:** Not given in the sources.
-   **Scaling:** Scales linearly with the number of voxels [G].
-   **Strengths:** Guarantees topological correctness (manifold surface) in all 256 cases, including the 8 ambiguous ones. No need for post-processing to fix non-manifold edges [S1, unofficial].
-   **Limitations:** More complex implementation than standard Marching Cubes. Requires building and traversing a small graph per cube [G].
-   **When to use:** When topological correctness is critical, such as in medical imaging or scientific visualization where manifold meshes are required for further processing (e.g., finite element analysis) [G].
-   **When not to use:** When performance is the primary concern and approximate topology is acceptable [G].

## Background
The method originates from the work on resolving the ambiguities in the Marching Cubes algorithm [S1, unofficial]. The standard 256-case lookup table fails to guarantee a consistent manifold in 8 specific cases where the isosurface passes through the cube center or ambiguous faces [S1, unofficial]. The disjoint patch decomposition approach uses graph-based coloring to resolve these ambiguities by ensuring that the surface patches are topologically correct [S1, unofficial]. It is used in various 3D reconstruction and volume rendering applications where manifold meshes are required [G].

## Sources
[S1] uranix/mcubes, https://github.com/uranix/mcubes, fetched 2026-10-27 (unofficial)
