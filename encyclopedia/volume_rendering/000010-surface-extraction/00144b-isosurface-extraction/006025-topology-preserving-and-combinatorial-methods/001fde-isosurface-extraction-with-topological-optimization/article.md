# Isosurface Extraction with Topological Optimization

Also called: Topological Optimization for Marching Cubes

## Overview
This method extracts a two-manifold triangle mesh from a discretized scalar field by globally optimizing topological and combinatorial measures—specifically triangle count, genus, and number of shells—rather than relying on local disambiguation rules [S1]. It differs from local criteria (e.g., preferred polarity or tetrahedra decomposition) which cannot control global properties like genus, and from [Dual Contouring and Surface Nets](6319-dual-contouring-and-surface-nets.md) by prioritizing topological consistency over geometric vertex error minimization [G].

## How it works
**Inputs:** A regular, axis-aligned 3D lattice of nodes with binary classification (black/white) based on a scalar field threshold or voxelization [S1].
**Outputs:** A two-manifold triangle mesh $M$ approximating the isosurface [S1].

**Data Structures:**
1.  **Lattice:** Nodes labeled black (inside/on boundary) or white (outside) [S1].
2.  **Cube:** Spans the interstice between 8 lattice nodes, having 12 edges [S1].
3.  **X-face Graph:** Captures global topological properties of ambiguous faces [S1].
4.  **Merge Tree:** Tracks equivalence classes of loops to manage connectivity decisions [S1].

**Definitions:**
*   **Border Edge:** An edge of the mesh $M$ lying on a face of a cube, connecting two vertices where the isosurface crosses the face [S1].
*   **X-face:** A cube face with alternating black and white corners (e.g., B-W-B-W) [S1]. It contains two mesh vertices and two possible border edges, creating a selection ambiguity [S1].
*   **X-cube:** A cube with no X-faces but containing more than one loop [S1]. The only Marching Cubes configuration leading to an X-cube has four black corners and four white corners arranged in a checkerboard pattern [S1].
*   **Loop:** A simple cycle of border edges bounding a sheet within a cube [S1]. A cube can have 0–4 loops [S1].
*   **Sheet:** A connected component of triangles within a cube, bounded by one or more loops [S1].

**Algorithm Steps:**

1.  **Classification:** Classify every lattice node as black (value $\ge$ threshold) or white (value $<$ threshold) [S1].
2.  **Vertex Placement:** Place isosurface vertices at the midpoints of lattice edges joining a black node and a white node [S1]. Vertices may be adjusted along the edge for geometric criteria if no self-intersection occurs, but midpoints are the standard topological choice [S1].
3.  **Identify X-faces:** Scan all cube faces and identify faces with alternating black/white corners [S1]. These faces have two possible border edges [S1].
4.  **Identify X-cubes:** Identify cubes that have no X-faces but contain more than one loop [S1]. This occurs in the specific symmetric configuration of 4 black/4 white corners [S1].
5.  **Global Decision on X-faces:** Use the X-face graph to decide how to "slash" each X-face (select one of the two border edges) to optimize the target measure (e.g., minimize genus) [S1]. Decisions must be consistent between neighboring cubes sharing the face [S1].
6.  **Global Decision on X-cubes:** Use the Merge Tree to decide whether to connect loops within each X-cube into a single sheet (annulus) or keep them as separate sheets (disks) [S1].
7.  **Triangulation:** For each cube, generate triangles for each sheet based on the chosen border edges and loop connections [S1]. Triangles must lie entirely within a single cube [S1].
8.  **Exclusion:** Exclude any triangles that lie on a face of a cube (i.e., have all vertices on the same face) to ensure topological validity and freedom of vertex sliding [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_isosurface(nodes, threshold, bounds):
    """
    nodes: dict mapping (x,y,z) to scalar value
    threshold: float
    bounds: tuple (min_x, min_y, min_z, max_x, max_y, max_z)
    Returns: list of triangles (each triangle is a tuple of 3 vertex positions)
    """
    # Step 1: Classification
    grid = {coord: 1 if val >= threshold else 0 for coord, val in nodes.items()}
    
    # Step 2: Vertex Placement
    edge_vertices = {}
    for coord, val in grid.items():
        if val == 1:
            for axis in range(3):
                neighbor = list(coord)
                neighbor[axis] += 1
                neighbor = tuple(neighbor)
                if neighbor in grid and grid[neighbor] == 0:
                    mid = tuple((c1 + c2) / 2.0 for c1, c2 in zip(coord, neighbor))
                    edge_key = (min(coord, neighbor), max(coord, neighbor))
                    edge_vertices[edge_key] = mid

    # Step 3 & 4: Identify X-faces and X-cubes
    x_faces = []
    x_cubes = []
    min_x, min_y, min_z, max_x, max_y, max_z = bounds

    for x in range(min_x, max_x):
        for y in range(min_y, max_y):
            for z in range(min_z, max_z):
                cube_min = (x, y, z)
                corners = [(x+dx, y+dy, z+dz) for dx in (0,1) for dy in (0,1) for dz in (0,1)]
                colors = [grid[c] for c in corners]
                
                cube_x_faces = []
                # Iterate over 6 faces
                for axis in range(3):
                    for fixed in (0, 1):
                        face_coords = []
                        for dx in (0,1):
                            for dy in (0,1):
                                pt = list(cube_min)
                                pt[axis] = fixed
                                pt[(axis+1)%3] = dx
                                pt[(axis+2)%3] = dy
                                face_coords.append(tuple(pt))
                        face_colors = [grid[c] for c in face_coords]
                        
                        # Check for alternating pattern (B-W-B-W or W-B-W-B)
                        if face_colors[0] != face_colors[1] and face_colors[1] != face_colors[2] and face_colors[2] != face_colors[3] and face_colors[0] == face_colors[2] and face_colors[1] == face_colors[3]:
                            edges = []
                            for i in range(4):
                                j = (i + 1) % 4
                                if face_colors[i] != face_colors[j]:
                                    edges.append((face_coords[i], face_coords[j]))
                            cube_x_faces.append((tuple(face_coords), edges[0], edges[1]))
                            x_faces.append((tuple(face_coords), edges[0], edges[1]))
                
                if len(cube_x_faces) == 0:
                    # Determine loops assuming default slash
                    loops = chain_border_edges_for_cube(cube_min, colors, edge_vertices)
                    if len(loops) > 1:
                        x_cubes.append(cube_min)

    # Step 5: Global Decision on X-faces
    # The sources describe using an X-face graph to optimize slash choices [S1].
    # Exact solver algorithm is not provided in the sources.
    slash_choices = {} # Placeholder for X-face graph optimization
    
    # Step 6: Global Decision on X-cubes
    # The sources describe using a Merge Tree to optimize loop connections [S1].
    # Exact solver algorithm is not provided in the sources.
    connect_choices = {} # Placeholder for Merge Tree optimization

    # Step 7 & 8: Triangulation and Exclusion
    triangles = []
    for x in range(min_x, max_x):
        for y in range(min_y, max_y):
            for z in range(min_z, max_z):
                cube_min = (x, y, z)
                corners = [(x+dx, y+dy, z+dz) for dx in (0,1) for dy in (0,1) for dz in (0,1)]
                colors = [grid[c] for c in corners]
                
                # Determine border edges based on global choices
                border_edges = get_border_edges_for_cube(cube_min, colors, slash_choices, connect_choices)
                loops = chain_border_edges(border_edges)
                
                for loop in loops:
                    if len(loop) < 3:
                        continue
                    for i in range(1, len(loop) - 1):
                        t = (loop[0], loop[i], loop[i+1])
                        # Step 8: Exclude triangles on a face
                        if is_on_face(t, cube_min):
                            continue
                        triangles.append(t)
    return triangles

def chain_border_edges_for_cube(cube_min, colors, edge_vertices):
    # Simplified loop chaining for pseudocode completeness
    edges = []
    for axis in range(3):
        for fixed in (0, 1):
            for dx in (0,1):
                for dy in (0,1):
                    pt1 = list(cube_min)
                    pt1[axis] = fixed
                    pt1[(axis+1)%3] = dx
                    pt1[(axis+2)%3] = dy
                    pt2 = list(pt1)
                    pt2[(axis+1)%3] = (dx + 1) % 2
                    edge_key = (min(tuple(pt1), tuple(pt2)), max(tuple(pt1), tuple(pt2)))
                    if edge_key in edge_vertices:
                        edges.append((tuple(pt1), tuple(pt2)))
    return [edges] if edges else []

def get_border_edges_for_cube(cube_min, colors, slash_choices, connect_choices):
    # Applies global decisions to resolve ambiguities
    # In a real implementation, this modifies edge selection based on slash_choices and connect_choices
    return chain_border_edges_for_cube(cube_min, colors, edge_vertices)

def chain_border_edges(border_edges):
    if not border_edges:
        return []
    visited = set()
    loops = []
    for start_edge in border_edges:
        if start_edge in visited:
            continue
        loop = [start_edge[0]]
        current = start_edge[0]
        visited.add(start_edge)
        visited.add((start_edge[1], start_edge[0]))
        while True:
            found_next = False
            for e in border_edges:
                if e[0] == current and e not in visited and (e[1], e[0]) not in visited:
                    loop.append(e[1])
                    current = e[1]
                    visited.add(e)
                    visited.add((e[1], e[0]))
                    found_next = True
                    break
            if not found_next:
                break
        if len(loop) > 2:
            loops.append(loop)
    return loops

def is_on_face(triangle, cube_min):
    faces = [
        [(cube_min[0], cube_min[1], cube_min[2]), (cube_min[0]+1, cube_min[1], cube_min[2]), (cube_min[0]+1, cube_min[1]+1, cube_min[2]), (cube_min[0], cube_min[1]+1, cube_min[2])],
        [(cube_min[0], cube_min[1], cube_min[2]+1), (cube_min[0]+1, cube_min[1], cube_min[2]+1), (cube_min[0]+1, cube_min[1]+1, cube_min[2]+1), (cube_min[0], cube_min[1]+1, cube_min[2]+1)],
        [(cube_min[0], cube_min[1], cube_min[2]), (cube_min[0]+1, cube_min[1], cube_min[2]), (cube_min[0]+1, cube_min[1], cube_min[2]+1), (cube_min[0], cube_min[1], cube_min[2]+1)],
        [(cube_min[0], cube_min[1]+1, cube_min[2]), (cube_min[0]+1, cube_min[1]+1, cube_min[2]), (cube_min[0]+1, cube_min[1]+1, cube_min[2]+1), (cube_min[0], cube_min[1]+1, cube_min[2]+1)],
        [(cube_min[0], cube_min[1], cube_min[2]), (cube_min[0], cube_min[1]+1, cube_min[2]), (cube_min[0], cube_min[1]+1, cube_min[2]+1), (cube_min[0], cube_min[1], cube_min[2]+1)],
        [(cube_min[0]+1, cube_min[1], cube_min[2]), (cube_min[0]+1, cube_min[1]+1, cube_min[2]), (cube_min[0]+1, cube_min[1]+1, cube_min[2]+1), (cube_min[0]+1, cube_min[1], cube_min[2]+1)]
    ]
    for face in faces:
        if all(v in face for v in triangle):
            return True
    return False
```

## Subtopics

### [Volume-Based Topology Simplification via Augmented Reeb Graph](9674-volume-based-topology-simplification-via-augmented-reeb-grap.md)
Removes topological noise (handles) by sweeping through the volume and encoding topology in an augmented Reeb graph. Chosen when out-of-core processing or less dense graph representation is needed compared to polygon-by-polygon methods.

## Operating characteristics
**Time and Memory Complexity:** Described as "very efficient" using auxiliary data structures (X-face graph, Merge Tree) and efficient implementations [S1]. Not given in the sources.
**Measured Performance:** Not given in the sources.
**Strengths:** Guarantees a two-manifold mesh; controls global topological properties (genus, triangle count, number of shells) which local methods cannot [S1].
**Limitations:** Requires global data structures (X-face graph, Merge Tree) which may increase memory overhead compared to purely local look-up tables [S1].
**When to Use:** When topological correctness and minimization of genus/triangle count are critical, and the scalar field can be binarized [S1].
**When Not to Use:** When precise geometric vertex placement is more important than topological optimization, or when the scalar field cannot be reliably thresholded [S1].

## Background
Originated in the paper "Optimizing the topological and combinatorial complexity of isosurfaces" [S1]. It addresses the limitations of local disambiguation methods (like standard Marching Cubes) which produce ambiguous results on X-faces and X-cubes without considering global topology [S1]. The method introduces the X-face graph and Merge Tree to capture global properties and enable optimization [S1].

## Sources
[S1] Optimizing the topological and combinatorial complexity of isosurfaces, https://doi.org/10.1016/j.cad.2004.09.013, fetched 2026-10-30
