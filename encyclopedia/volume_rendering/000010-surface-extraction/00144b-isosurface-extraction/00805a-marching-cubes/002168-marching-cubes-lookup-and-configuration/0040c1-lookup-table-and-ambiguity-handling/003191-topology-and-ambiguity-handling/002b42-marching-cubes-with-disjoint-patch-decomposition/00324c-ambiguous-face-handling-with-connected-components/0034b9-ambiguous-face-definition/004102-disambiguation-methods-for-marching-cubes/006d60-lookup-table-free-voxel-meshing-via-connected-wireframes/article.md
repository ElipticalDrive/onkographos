# Lookup-table-free voxel meshing via connected wireframes

Also called: Connected wireframe triangulation, Generalized Transvoxel alternative

## Overview
This method extracts an isosurface from a scalar volume by constructing connected components of inside vertices and edge segments, then triangulating the resulting non-planar polygons, thereby eliminating the need for Marching Cubes lookup tables [S1, unofficial]. It differs from sibling methods like [Ambiguous Face Interpolant (Red Path)](14165-ambiguous-face-interpolant-red-path.md) and [Marching Cubes with Trilinear Topology Resolution](22799-marching-cubes-with-trilinear-topology-resolution.md) by resolving topological ambiguities through a local face-center interiorness test followed by global connectivity analysis of inside wireframes, rather than relying on fixed lookup tables or local interpolant adjustments [S1, unofficial].

## How it works
The algorithm operates in four pipeline stages: [A] scalar function evaluation, [B] voxel grid generation, [C] cut point extraction, and [D] mesh triangulation [S1, unofficial].

### Inputs and Outputs
*   **Input:** A scalar field function $f(x, y, z)$ and a grid of evaluation points (voxels) with spacing $\Delta$.
*   **Output:** A triangulated surface mesh.

### Data Structures
The core intermediate structure is the **weave**, which represents the intersection of the isosurface with the voxel lattice edges [S1, unofficial].

1.  **Fibers:** For a block of $N \times N \times N$ cells (e.g., $16 \times 16 \times 16$), there are $3 \times (N+1) \times (N+1)$ fibers running parallel to the X, Y, and Z axes through the nodes [S1, unofficial].
2.  **Segments:** Each fiber contains a series of segments marking volume entry and exit points; crossing points must be consistent across adjacent cells [S1, unofficial].
3.  **Weave Layout:** The weave is stored as a flat list of tuples `(fibre-index, endpoint, normal)` [S1, unofficial].
    *   `fibre-index`: Identifies the specific fiber.
    *   `endpoint`: The 3D coordinate of the segment endpoint (mesh vertex).
    *   `normal`: The surface normal at the endpoint, packed into 3 bytes [S1, unofficial].
    *   This packing results in lower memory usage than the original 3D voxel volume [S1, unofficial].

### Algorithm Steps

1.  **Evaluate Scalar Field:** Compute $f(x, y, z)$ on the space grid (Stage B) [S1, unofficial].
2.  **Resolve Ambiguities:** For any face with ambiguous topology (where vertices alternate inside/outside), test the interiorness function at the center of the quad [S1, unofficial].
    *   If the center is **outside**, use topology configuration (a) [S1, unofficial].
    *   If the center is **inside**, use topology configuration (b) [S1, unofficial].
    *   This prevents long thin channels from fragmenting into disconnected pockets [S1, unofficial].
3.  **Construct Wireframes (Stage C):**
    *   Identify vertices and edge segments that are "inside" the volume (where $f(x,y,z) \le 0$ relative to the isovalue) [S1, unofficial].
    *   Paint these elements "green" to define connected components of wires with cut ends [S1, unofficial].
    *   Use a `cut face traversing function` to link polyhedron edges (e.g., using a foreright/backleft linking strategy) to ensure consistent crossing points [S1, unofficial].
4.  **Extract Polygon Vertices:**
    *   For each connected wire component, extract the endpoints of the segments [S1, unofficial].
    *   These endpoints form the vertices of a non-planar polygon [S1, unofficial].
    *   Ensure vertices are ordered correctly along the wire path [S1, unofficial].
    *   Allocate and index these vertices upfront to avoid runtime recalculation of normals [S1, unofficial].
5.  **Triangulate Non-Planar Polygons:**
    *   Triangulate each polygon formed by the wire endpoints [S1, unofficial].
    *   Select diagonal cuts that align with face normals to ensure better folding behavior [S1, unofficial].
    *   For a simple 4-point polygon, choose the diagonal indicated by the normals [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mesh_volume(f, grid_points, grid_spacing, threshold=0.0):
    # Stage B: Evaluate scalar field on grid nodes
    values = {p: f(p) for p in grid_points}
    is_inside = {p: values[p] <= threshold for p in grid_points}

    # Build fibers: lines of nodes parallel to X, Y, Z axes
    fibers = []
    for axis in range(3):
        for coord in product_except_axis(grid_points, axis):
            nodes = sorted_along_axis(grid_points, axis, coord)
            fibers.append({'axis': axis, 'nodes': nodes})

    # Stage C: Construct weave - identify inside segments and link components
    components = []
    used_segments = set()
    for fiber in fibers:
        for i in range(len(fiber['nodes']) - 1):
            p1, p2 = fiber['nodes'][i], fiber['nodes'][i+1]
            seg = tuple(sorted([p1, p2]))
            if seg in used_segments: continue
            if is_inside[p1] and is_inside[p2]:
                used_segments.add(seg)
                comp = bfs_connected_inside(seg, is_inside, fibers)
                components.append(comp)

    # Extract endpoints of each wire component
    mesh_vertices = []
    mesh_indices = []
    vertex_to_idx = {}

    for comp in components:
        # Endpoints are nodes in the component connected to an outside node or boundary
        endpoints = []
        for seg in comp:
            for p in seg:
                if not is_inside[p] or is_boundary(p):
                    endpoints.append(p)
        # Order endpoints along the wire path
        ordered = order_wire_path(endpoints, comp)
        # Triangulate non-planar polygon
        triangles = triangulate_polygon(ordered)
        for tri in triangles:
            for idx in tri:
                if ordered[idx] not in vertex_to_idx:
                    vertex_to_idx[ordered[idx]] = len(mesh_vertices)
                    mesh_vertices.append(ordered[idx])
            mesh_indices.append(vertex_to_idx[ordered[tri[0]]])
            mesh_indices.append(vertex_to_idx[ordered[tri[1]]])
            mesh_indices.append(vertex_to_idx[ordered[tri[2]]])

    # Resolve ambiguous faces by testing face center
    resolve_ambiguous_faces(values, grid_points, threshold, mesh_vertices, mesh_indices)

    return mesh_vertices, mesh_indices

def bfs_connected_inside(start_seg, is_inside, fibers):
    queue = [start_seg]
    comp = []
    visited = {start_seg}
    while queue:
        curr = queue.pop(0)
        comp.append(curr)
        for fiber in fibers:
            for i in range(len(fiber['nodes']) - 1):
                p1, p2 = fiber['nodes'][i], fiber['nodes'][i+1]
                next_seg = tuple(sorted([p1, p2]))
                if next_seg not in visited and is_inside[p1] and is_inside[p2]:
                    if p1 in curr or p2 in curr:
                        visited.add(next_seg)
                        queue.append(next_seg)
    return comp

def order_wire_path(endpoints, comp):
    if not endpoints: return []
    path = [endpoints[0]]
    current = endpoints[0]
    while len(path) < len(endpoints):
        next_node = None
        for seg in comp:
            if current in seg:
                for p in seg:
                    if p != current and p in endpoints:
                        next_node = p
                        break
            if next_node: break
        if next_node is None: break
        path.append(next_node)
        current = next_node
    return path

def triangulate_polygon(vertices):
    if len(vertices) < 3: return []
    if len(vertices) == 4:
        n1 = cross(vertices[1]-vertices[0], vertices[2]-vertices[0])
        n2 = cross(vertices[2]-vertices[0], vertices[3]-vertices[0])
        if dot(n1, n2) > 0: return [(0, 1, 2), (0, 2, 3)]
        else: return [(0, 1, 3), (1, 2, 3)]
    return [(0, i, i+1) for i in range(1, len(vertices)-1)]

def resolve_ambiguous_faces(values, grid_points, threshold, mesh_vertices, mesh_indices):
    ambiguous = find_alternating_faces(grid_points, threshold)
    for face in ambiguous:
        center = mean(face.vertices)
        if values[center] > threshold:
            apply_topology_a(face)
        else:
            apply_topology_b(face)
```

### Edge Cases and Pitfalls
*   **Boundary Ambiguity:** A full voxel meeting a half-voxel diagonally on only one edge creates topological ambiguity requiring specialized handling [S1, unofficial].
*   **Fragmentation:** Without ambiguity resolution (testing the face center), long thin channels may fragment into disconnected pockets [S1, unofficial].
*   **Vertex Ordering:** Incorrect ordering of polygon vertices during extraction leads to invalid triangulation [S1, unofficial].

## Operating characteristics
*   **Memory:** The weave structure (packed as `(fibre-index, endpoint, normal)`) uses less memory than the original 3D voxel volume, as it only encodes the surface [S1, unofficial].
*   **Flexibility:** Eliminates lookup tables, enabling direct support for non-cubic or subdividing lattices without topology redefinition [S1, unofficial].
*   **Editability:** Editing targets Stage C (cut points) rather than Stage B (voxel values), allowing for complex shapes (e.g., tubes around lattice lines) and reducing memory overhead [S1, unofficial].
*   **Complexity:** The cut face traversing function is concise (~10 lines) when using a foreright/backleft linking strategy [S1, unofficial].

## Background
This approach was developed as an alternative to Marching Cubes and Transvoxel, particularly for 2.5D voxel-type surface meshing in 3-axis CNC simulation [S1, unofficial]. The author, goatchurchprime, proposed it in a GitHub issue discussion regarding Zylann's Godot Voxel plugin, suggesting that lookup tables are a "red herring" and that a general-purpose algorithm based on connected wireframes is more robust for subdividing lattices [S1, unofficial].

## Sources
[S1] Generalized alternative implementation to transvoxel, https://github.com/Zylann/godot_voxel/issues/144, fetched 2026-10-28 (unofficial)
