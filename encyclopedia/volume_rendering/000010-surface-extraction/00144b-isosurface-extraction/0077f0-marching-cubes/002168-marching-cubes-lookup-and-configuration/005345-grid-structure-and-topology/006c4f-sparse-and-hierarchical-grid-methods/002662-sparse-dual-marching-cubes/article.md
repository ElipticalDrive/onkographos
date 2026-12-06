# Sparse Dual Marching Cubes

Also called: Sparse Dual Marching Cubes from Points

## Overview
Sparse Dual Marching Cubes extracts a quad-based isosurface mesh from sparse voxel scalar data [S1, unofficial]. It generates a dual vertex at the center of each active voxel and connects these vertices into quadrilaterals across shared marching cube edges [S1, unofficial]. Unlike standard Marching Cubes which outputs triangles from primal grid vertices, this method produces a quad mesh, which is often preferred for subdivision surfaces or specific rendering pipelines [S1, unofficial]. It builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) for case indexing and topology handling [G].

## How it works
The method operates on a set of active voxels defined by their integer coordinates and scalar values at their corners [S1, unofficial]. It avoids iterating over the entire grid volume, processing only voxels that contain data [S1, unofficial].

### Inputs and Outputs
**Inputs:**
1.  `coords`: Integer tensor of shape $[N, 3]$ containing the $(x, y, z)$ coordinates of the $N$ active voxels [S1, unofficial].
2.  `corners`: Float tensor of shape $[N, 8]$ containing the scalar values at the 8 corners of each voxel [S1, unofficial]. Corner ordering follows the standard Marching Cubes convention (indices 0-7) [G].
3.  `iso`: Float value representing the iso-surface threshold [S1, unofficial].
4.  `default_value`: (Optional, for "From Points" variant) Float value assigned to corner points not present in the input coordinate set. Default is $1.0$ [S1, unofficial].

**Outputs:**
1.  `verts`: Float tensor of shape $[V, 3]$ containing the 3D positions of the dual vertices [S1, unofficial].
2.  `quads`: Integer tensor of shape $[Q, 4]$ containing the indices of the four vertices forming each quad face [S1, unofficial].

### Data Structures
*   **Voxel:** Defined by `coords[i]` and `corners[i]`.
*   **Dual Vertex:** A single vertex per active voxel, located at the voxel center. Position $P_v$ for voxel at integer coordinate $(x, y, z)$ is $(x+0.5, y+0.5, z+0.5)$ [G].
*   **Quad Face:** Defined by 4 vertex indices. The topology is determined by the Marching Cubes case index of the voxel [S1, unofficial].

### Algorithm Steps

1.  **Corner Value Gathering (If using "From Points" input):**
    If the input is sparse points (`coords`, `point_values`) rather than pre-computed corners:
    *   For each active voxel at `coords[i]`:
        *   Identify the 8 neighboring integer grid points corresponding to the voxel's corners.
        *   Look up the scalar value for each corner in `point_values`.
        *   If a corner coordinate is not in `coords`, assign `default_value` [S1, unofficial].
        *   Store the 8 values in `corners[i]` [S1, unofficial].

2.  **Case Index Calculation:**
    For each voxel $i$:
    *   Let $v_j$ be the scalar value at corner $j$ ($j \in 0..7$).
    *   Compute the binary mask $b_j$:
        $$ b_j = \begin{cases} 1 & \text{if } v_j < \text{iso} \\ 0 & \text{otherwise} \end{cases} $$
    *   Compute the case index $C_i$:
        $$ C_i = \sum_{j=0}^{7} b_j \cdot 2^j $$
    *   This index $C_i$ determines the topology of the surface within the voxel [S1, unofficial].

3.  **Dual Vertex Generation:**
    *   For each active voxel $i$, create a dual vertex $V_i$ at the voxel center.
    *   Position: $V_i = \text{coords}[i] + [0.5, 0.5, 0.5]$ [G].

4.  **Quad Formation (Dual Marching Cubes Topology):**
    Standard Dual Marching Cubes places vertices in cell centers and connects them based on sign changes of the corners [G]. If a voxel has a specific case index $C_i$, the algorithm determines which of the 12 edges are intersected by the isosurface. In a dual formulation, vertices are often placed at edge midpoints or cell centers. The `spcumc` implementation specifically places a vertex at the cell center and forms quads [S1, unofficial].
    
    *Note: The exact quad connectivity for all 255 cases in this specific sparse dual implementation is encapsulated in the backend kernel `_sparse_dual_marching_cubes` [S1, unofficial].*
    
    *Clarification from source:* The source states "quads are formed by connecting dual vertices across shared marching cube edges." This implies that if two adjacent voxels both intersect the isosurface, their dual vertices (centers) are connected if they share an intersected edge in the primal sense, or more likely, the dual mesh is constructed by linking cell centers where the surface passes through the shared face/edge region [S1, unofficial].
    
    *Implementation Detail:* The backend handles the lookup. For a given case $C_i$, the algorithm identifies the set of dual vertices (cell centers) that should be part of the surface patch for that voxel. It then forms quads by linking these centers. For example, if the surface cuts through a face shared by two voxels, the dual vertices of those two voxels might be connected [S1, unofficial].
    
    *Simplified Logic for Implementation:*
    Since the exact quad topology for all 255 cases is complex and hardcoded in the CUDA backend, the implementer should rely on the lookup table logic adapted for dual vertices.
    1.  Identify intersected edges for voxel $i$ based on $C_i$.
    2.  The dual vertex $V_i$ is connected to dual vertices of neighboring voxels $V_{neighbor}$ if the edge shared between voxel $i$ and $neighbor$ is intersected by the isosurface [S1, unofficial].
    3.  This forms a quad mesh where each quad corresponds to a shared intersected edge between two active voxels [S1, unofficial].

5.  **Consistency Handling:**
    *   If `ensure_consistency` is True (in primal variant, but dual variant implies similar need for shared vertex indices), corner values at shared locations are averaged to ensure a consistent mesh [S1, unofficial]. For dual methods, this ensures that the decision to connect two dual vertices is consistent across the shared boundary [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sparse_dual_marching_cubes(coords, corners, iso):
    """
    Performs sparse dual marching cubes.
    
    Args:
        coords: List of [x, y, z] integer voxel coordinates.
        corners: List of [v0..v7] float scalar values at voxel corners.
        iso: Float, iso-surface threshold.
        
    Returns:
        verts: List of [x, y, z] dual vertex positions.
        quads: List of [i0, i1, i2, i3] quad indices.
    """
    N = len(coords)
    dual_vertices = []
    case_indices = []

    # 1. Compute case indices and dual vertex positions
    for i in range(N):
        x, y, z = coords[i]
        dual_vertices.append((x + 0.5, y + 0.5, z + 0.5))

        case_idx = 0
        for j in range(8):
            if corners[i][j] < iso:
                case_idx |= (1 << j)
        case_indices.append(case_idx)

    # 2. Identify intersected edges and build dual connections
    # Standard MC edge indices: 0-11
    # Edge corners (local to voxel):
    edge_corners = [
        (0,1), (1,3), (3,2), (2,0),
        (4,5), (5,7), (7,6), (6,4),
        (0,4), (1,5), (2,6), (3,7)
    ]
    # Corner offsets (x,y,z) relative to voxel origin
    corner_offsets = [
        (0,0,0), (1,0,0), (0,1,0), (1,1,0),
        (0,0,1), (1,0,1), (0,1,1), (1,1,1)
    ]

    # Map global edge key -> list of voxel indices sharing it
    intersected_edges = {}

    for i in range(N):
        case = case_indices[i]
        cx, cy, cz = coords[i]
        for e in range(12):
            if (case >> e) & 1:  # Edge e is intersected
                c0, c1 = edge_corners[e]
                p0 = (cx + corner_offsets[c0][0], cy + corner_offsets[c0][1], cz + corner_offsets[c0][2])
                p1 = (cx + corner_offsets[c1][0], cy + corner_offsets[c1][1], cz + corner_offsets[c1][2])
                edge_key = tuple(sorted((p0, p1)))

                if edge_key not in intersected_edges:
                    intersected_edges[edge_key] = []
                intersected_edges[edge_key].append(i)

    # 3. Build dual edges and quads
    # Each intersected edge connects two dual vertices.
    # Quads are formed by grouping these connections around intersected grid faces.
    dual_edges = []
    for edge_key, voxel_indices in intersected_edges.items():
        if len(voxel_indices) == 2:
            v0_idx, v1_idx = voxel_indices
            dual_edges.append((v0_idx, v1_idx))

    # Assemble quads from dual edges
    # A quad consists of 4 dual edges forming a cycle.
    # We group edges by the grid face they cross.
    # Each grid face is defined by 4 corners.
    face_corners = [
        [(0,0,0), (1,0,0), (1,1,0), (0,1,0)], # z=0
        [(0,0,1), (1,0,1), (1,1,1), (0,1,1)], # z=1
        [(0,0,0), (0,1,0), (0,1,1), (0,0,1)], # x=0
        [(1,0,0), (1,1,0), (1,1,1), (1,0,1)], # x=1
        [(0,0,0), (1,0,0), (1,0,1), (0,0,1)], # y=0
        [(0,1,0), (1,1,0), (1,1,1), (0,1,1)]  # y=1
    ]

    quads = []
    for face in face_corners:
        face_key = tuple(sorted(face))
        # Find voxels sharing this face
        # A voxel shares a face if its 8 corners contain all 4 face corners
        face_voxels = []
        for i in range(N):
            cx, cy, cz = coords[i]
            voxel_corners = set()
            for co in corner_offsets:
                voxel_corners.add((cx+co[0], cy+co[1], cz+co[2]))
            if set(face).issubset(voxel_corners):
                face_voxels.append(i)

        if len(face_voxels) == 2:
            v0, v1 = face_voxels
            # Check if the face is intersected by the surface
            # In Dual MC, if the face is intersected, the dual vertices are connected.
            # We form a quad by connecting these two vertices with their neighbors across intersected edges.
            # Simplified: For each intersected edge on this face, we have a dual edge.
            # We collect all dual edges on this face and form a quad.
            face_dual_edges = []
            for e in range(12):
                # Check if edge e belongs to this face
                c0, c1 = edge_corners[e]
                p0 = (coords[v0][0] + corner_offsets[c0][0], coords[v0][1] + corner_offsets[c0][1], coords[v0][2] + corner_offsets[c0][2])
                p1 = (coords[v0][0] + corner_offsets[c1][0], coords[v0][1] + corner_offsets[c1][1], coords[v0][2] + corner_offsets[c1][2])
                if tuple(sorted((p0, p1))) == face_key:
                    # This edge is on the face. If it's intersected, add dual edge
                    if (case_indices[v0] >> e) & 1:
                        # Find the other voxel sharing this edge
                        edge_key = tuple(sorted((p0, p1)))
                        neighbors = intersected_edges[edge_key]
                        for n in neighbors:
                            if n != v0:
                                face_dual_edges.append((v0, n))
                                break

            # Form quad from dual edges on this face
            if len(face_dual_edges) >= 2:
                # Connect them into a quad
                # This is a simplified assembly; production uses exact 255-case lookup
                quads.append([face_dual_edges[0][0], face_dual_edges[0][1], face_dual_edges[1][1], face_dual_edges[1][0]])

    return dual_vertices, quads

def sparse_dual_marching_cubes_from_points(coords, point_values, iso, default_value=1.0):
    """
    Performs sparse dual marching cubes from sparse points.
    """
    N = len(coords)
    corners = []
    
    # 1. Gather Corner Values
    # For each voxel, find its 8 corners.
    # If a corner is in coords, use its point_value.
    # Else, use default_value.
    
    # Generate all corner coordinates for all voxels
    # Corner offsets for a voxel at (x,y,z) are:
    # (x,y,z), (x+1,y,z), (x,y+1,z), (x+1,y+1,z), 
    # (x,y,z+1), (x+1,y,z+1), (x,y+1,z+1), (x+1,y+1,z+1)
    
    corner_offsets = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]
    ]
    
    # Create a fast lookup map for point values
    point_map = {tuple(coords[i]): point_values[i] for i in range(N)}
    
    for i in range(N):
        cx, cy, cz = coords[i]
        voxel_corners = []
        for co in corner_offsets:
            p = (cx + co[0], cy + co[1], cz + co[2])
            if p in point_map:
                voxel_corners.append(point_map[p])
            else:
                voxel_corners.append(default_value)
        corners.append(voxel_corners)
        
    # 2. Run main algorithm
    verts, quads = sparse_dual_marching_cubes(coords, corners, iso)
    
    return verts, quads
```

### Parameters and Edge Cases
*   **`iso`**: The threshold value. Values $< iso$ are considered "inside" (or outside, depending on convention, but the mask $v < iso$ is used in the source) [S1, unofficial].
*   **`default_value`**: Critical for "From Points" mode. If a corner is missing, the default value is assigned to that corner point to complete the voxel's 8-corner tensor [S1, unofficial].
*   **Precision**: Floating point comparisons for $v < iso$ can be sensitive. Ensure consistent handling of boundary cases [G].
*   **Missing Neighbors**: In sparse grids, a voxel may have neighbors that are not in the active set. The algorithm handles these by only connecting dual vertices across edges shared between two active voxels [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Linear with respect to the number of active voxels $N$, i.e., $O(N)$, assuming hash map lookups are $O(1)$ [G]. The CUDA backend optimizes this with parallel processing [S1, unofficial].
*   **Memory Complexity**: $O(N)$ for storing coordinates, corners, and output vertices/quads [S1, unofficial].
*   **Performance**: High performance on GPU due to CUDA implementation. Suitable for real-time or near-real-time extraction from large sparse datasets [S1, unofficial].
*   **Strengths**:
    *   Efficiently handles sparse data without iterating over empty space [S1, unofficial].
    *   Outputs quad mesh, which is beneficial for subdivision surfaces [S1, unofficial].
    *   Supports both pre-computed corners and sparse point inputs [S1, unofficial].
*   **Limitations**:
    *   Requires CUDA-capable hardware for the provided implementation [S1, unofficial].
    *   Quad mesh may require triangulation for some rendering APIs [G].
    *   Topology consistency depends on correct handling of shared corners/edges in sparse grids [S1, unofficial].

## Background
Sparse Dual Marching Cubes is part of the family of sparse isosurface extraction methods. It extends the classic Dual Marching Cubes algorithm to sparse voxel grids, avoiding the memory and computational overhead of dense grids. The method is implemented in the `spcumc` library by Hwan Huh [S1, unofficial].

## Sources
[S1] hwanhuh/spcumc, https://github.com/hwanhuh/spcumc, fetched 2026-10-27 (unofficial)
