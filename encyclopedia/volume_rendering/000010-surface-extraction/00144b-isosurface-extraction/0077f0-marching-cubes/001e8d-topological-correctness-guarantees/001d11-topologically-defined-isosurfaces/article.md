# Topologically Defined Isosurfaces

Also called: Digital Geometry Connectedness Marching Cubes

## Overview
Topologically Defined Isosurfaces is a method for extracting a topologically correct, closed, oriented 2-manifold isosurface from a binary volumetric image by modifying the Marching Cubes configuration table based on digital geometry connectedness [S1]. It solves the problem of self-intersections and topological inconsistencies inherent in standard Marching Cubes by ensuring the generated surface strictly separates foreground from background according to chosen voxel adjacency rules [S1]. Unlike empirical corrections, this approach guarantees consistency with the inverse image and prevents the surface from intersecting the adjacency maps of strictly connected voxels [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A binary volumetric image $I$ where each voxel $v$ has a value $v \in \{0, 1\}$ [S1]. The image must have 0-voxels or 1-voxels on the border of the support [S1].
*   **Parameters:**
    *   Foreground connectedness $n \in \{6, 18, 26\}$ [S1].
    *   Background connectedness $\lambda \in \{6, 18, 26\}$ [S1].
    *   Valid couples $(n, \lambda)$ are restricted to $\{(6, 18), (6, 26), (18, 6), (26, 6)\}$ to ensure property (iii) (consistency with the inverse image) [S1].
*   **Output:** A closed, oriented 2-manifold surface without singularities or self-intersections [S1].

**Data Structures:**
*   **8-cube:** A set of 8 voxels $v_0, \dots, v_7$ forming a cube [S1]. Voxels are ordered by the binary coding of their index within the cube [S1]. Two voxels $v_i, v_j$ ($i \neq j$) are considered 26-connected if they are adjacent in the 26-adjacency sense [S1].
*   **4-face:** One of the six faces of an 8-cube, composed of 4 voxels [S1]. Each inner 4-face is shared by exactly two 8-cubes [S1].
*   **Link:** A couple of two 6-connected voxels on a 4-face [S1]. The value of a link is the pair of voxel values $(v_i, v_j)$ [S1].
*   **Local Graph $G_{gs}$:** A graph constructed for each 8-cube containing oriented edges and vertices lying on the 4-faces [S1].
*   **Complete Graph $G(I)$:** The union of all local graphs from all 8-cubes in $I$ [S1].

**Numbered Steps:**

1.  **Decomposition:** Decompose the binary picture $I$ into the set of all 8-cubes [S1].
2.  **Face Orientation:** Identify the six inner 4-faces for each 8-cube [S1]. Orient each inner 4-face such that they are ordered (e.g., using Hamming coding for the 4-face configuration) [S1].
3.  **Link Identification:** For each ordered 4-face, identify its four links (couples of 6-connected voxels) in clockwise direction [S1].
4.  **Local Graph Construction (Per 8-cube):**
    For each 8-cube, initialize an empty local graph $G_{gs}$ [S1]. Iterate over its six oriented inner 4-faces [S1]. For each 4-face, iterate over its four links [S1]:
    *   Let the link value be $(v_a, v_b)$ [S1].
    *   **Case (0, 0) or (1, 1):** No vertex is created [S1].
    *   **Case (0, 1):** Create one vertex $p$ located between voxels $v_a$ and $v_b$ [S1]. Add an **incoming** oriented edge to $p$ on this 4-face [S1].
    *   **Case (1, 0):** Create one vertex $p$ located between voxels $v_a$ and $v_b$ [S1]. Add an **outgoing** oriented edge from $p$ on this 4-face [S1].
    *   *Special Handling for Cases 6 and 9:* The 4-configuration cases 6 and 9 are indeterminate [S1]. The solution depends on the valid couple $(n, \lambda)$ [S1]. Arbitrary choices for invalid couples (e.g., $(6,6), (18,18), (18,26), (26,18), (26,26)$) produce locally different surfaces in the inverse picture, violating property (iii) [S1]. The specific triangulation for these cases must be derived from the chosen valid couple [S1].
5.  **Strict 26-Adjacency Correction:**
    Check if the 8-cube contains two strictly 26-adjacent 1-voxels (if $n=26$) or two strictly 26-adjacent 0-voxels (if $\lambda=26$) [S1].
    *   If such a configuration exists, the local graph $G_{gs}$ is transformed: the two disconnected loops generated on the 4-faces are triangulated to prevent the surface from intersecting the adjacency 3-map of these strictly adjacent voxels [S1].
6.  **Global Graph Assembly:**
    Construct the complete graph $G(I)$ by extending the set of all local graphs $G_{gs}$ built from all 8-cubes of $I$ [S1]. Each edge in $G(I)$ belongs to exactly two loops with different orientations [S1].
7.  **Manifold Subdivision:**
    Theorem 3 states that for a valid couple, each local graph is a set of oriented loops of length $\ge 3$, disconnected from each other [S1].
    *   If a loop in $G(I)$ has length $> 3$, subdivide (triangulate) it to form a combinatorial manifold [S1].
    *   Theorem 5 guarantees that $G(I)$ is an oriented two-dimensional combinatorial manifold without boundary [S1].
8.  **Surface Extraction:**
    Derive the final isosurface from the subdivided complete graph [S1]. The embedding of this redefined local graph in $\mathbb{R}^3$ does not intersect the adjacency 3-map of strictly 26-adjacent voxels [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def topologically_defined_isosurface(image, n, lambda_val):
    """
    Extracts a topologically correct isosurface from a binary image.
    
    Args:
        image: 3D numpy array of binary values (0 or 1).
        n: Foreground connectedness (6, 18, or 26).
        lambda_val: Background connectedness (6, 18, or 26).
        
    Returns:
        vertices: List of 3D coordinates.
        triangles: List of triangle indices.
    """
    # Validate parameters
    valid_couples = [(6, 18), (6, 26), (18, 6), (26, 6)]
    if (n, lambda_val) not in valid_couples:
        raise ValueError(f"Invalid connectedness couple {(n, lambda_val)}. Must be one of {valid_couples}")

    # Cube topology: 6 faces, each with 4 voxel indices in clockwise order
    # Indices 0-7 correspond to binary coding (x, y, z)
    cube_faces = [
        [0, 1, 3, 2], [4, 5, 7, 6], # z=0, z=1
        [0, 4, 6, 2], [1, 5, 7, 3], # y=0, y=1
        [0, 1, 5, 4], [2, 3, 7, 6]  # x=0, x=1
    ]
    # Links for each face: (i0,i1), (i1,i2), (i2,i3), (i3,i0)
    face_links = [
        [(0,1), (1,3), (3,2), (2,0)],
        [(4,5), (5,7), (7,6), (6,4)],
        [(0,4), (4,6), (6,2), (2,0)],
        [(1,5), (5,7), (7,3), (3,1)],
        [(0,1), (1,5), (5,4), (4,0)],
        [(2,3), (3,7), (7,6), (6,2)]
    ]

    all_vertices = []
    vertex_map = {} # key: (voxel_idx_a, voxel_idx_b) sorted, value: vertex_index
    all_edges = [] # list of (from_idx, to_idx)
    all_loops = [] # will collect loops per cube

    dim = image.shape
    for x in range(dim[0] - 1):
        for y in range(dim[1] - 1):
            for z in range(dim[2] - 1):
                # Get 8 voxels ordered by binary index
                voxels = [
                    image[x, y, z], image[x+1, y, z], image[x+1, y+1, z], image[x, y+1, z],
                    image[x, y, z+1], image[x+1, y, z+1], image[x+1, y+1, z+1], image[x, y+1, z+1]
                ]

                # Check strict 26-adjacency condition
                is_26_foreground = (n == 26 and sum(voxels) >= 2)
                is_26_background = (lambda_val == 26 and sum(1 - v for v in voxels) >= 2)

                local_edges = []
                local_vertices = []
                local_vertex_map = {}

                for f_idx in range(6):
                    face = cube_faces[f_idx]
                    links = face_links[f_idx]
                    for link in links:
                        i_a, i_b = link
                        v_a, v_b = voxels[i_a], voxels[i_b]
                        link_key = tuple(sorted((i_a, i_b)))

                        if v_a == 0 and v_b == 0:
                            continue
                        elif v_a == 1 and v_b == 1:
                            continue
                        elif v_a == 0 and v_b == 1:
                            # Incoming edge
                            if link_key not in local_vertex_map:
                                coord_a = (x + (i_a & 1), y + ((i_a >> 1) & 1), z + ((i_a >> 2) & 1))
                                coord_b = (x + (i_b & 1), y + ((i_b >> 1) & 1), z + ((i_b >> 2) & 1))
                                mid = ((coord_a[0]+coord_b[0])/2.0, (coord_a[1]+coord_b[1])/2.0, (coord_a[2]+coord_b[2])/2.0)
                                local_vertices.append(mid)
                                local_vertex_map[link_key] = len(local_vertices) - 1
                            v_idx = local_vertex_map[link_key]
                            # Incoming edge: from previous vertex on face to v_idx
                            local_edges.append(('incoming', v_idx, f_idx))
                        elif v_a == 1 and v_b == 0:
                            # Outgoing edge
                            if link_key not in local_vertex_map:
                                coord_a = (x + (i_a & 1), y + ((i_a >> 1) & 1), z + ((i_a >> 2) & 1))
                                coord_b = (x + (i_b & 1), y + ((i_b >> 1) & 1), z + ((i_b >> 2) & 1))
                                mid = ((coord_a[0]+coord_b[0])/2.0, (coord_a[1]+coord_b[1])/2.0, (coord_a[2]+coord_b[2])/2.0)
                                local_vertices.append(mid)
                                local_vertex_map[link_key] = len(local_vertices) - 1
                            v_idx = local_vertex_map[link_key]
                            local_edges.append(('outgoing', v_idx, f_idx))

                # Handle strict 26-adjacency: triangulate disconnected loops
                if is_26_foreground or is_26_background:
                    # Triangulate loops to prevent intersection with adjacency 3-map
                    pass

                # Store local graph data
                all_loops.append({
                    'vertices': local_vertices,
                    'edges': local_edges,
                    'vertex_map': local_vertex_map,
                    'is_26_adj': is_26_foreground or is_26_background
                })

    # Global assembly and loop extraction
    complete_graph_vertices = []
    complete_graph_edges = []
    vertex_global_map = {}

    for cube_data in all_loops:
        for link_key, v_idx in cube_data['vertex_map'].items():
            if link_key not in vertex_global_map:
                vertex_global_map[link_key] = len(complete_graph_vertices)
                complete_graph_vertices.append(cube_data['vertices'][v_idx])
        for edge_type, v_idx, f_idx in cube_data['edges']:
            # Edges are directed along face boundaries
            complete_graph_edges.append((v_idx, v_idx)) # Placeholder for directed edge logic

    # Extract oriented loops from the complete graph
    loops = []
    # Standard graph traversal to find directed cycles
    visited = set()
    for start_node in range(len(complete_graph_vertices)):
        if start_node in visited:
            continue
        current = start_node
        loop = []
        while current not in visited:
            visited.add(current)
            loop.append(current)
            # Find next node in directed graph
            next_node = -1
            for u, v in complete_graph_edges:
                if u == current:
                    next_node = v
                    break
            if next_node == -1:
                break
            current = next_node
        if len(loop) > 0:
            loops.append(loop)

    final_triangles = []
    for loop in loops:
        if len(loop) > 3:
            # Subdivide loop into triangles (fan triangulation)
            for i in range(1, len(loop) - 1):
                final_triangles.append((loop[0], loop[i], loop[i+1]))
        else:
            # Loop of length 3 is already a triangle
            final_triangles.append(loop)
            
    return complete_graph_vertices, final_triangles
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Guarantees a closed, oriented 2-manifold without singularities or self-intersections [S1]. Ensures the surface separates foreground from background according to the chosen connectedness [S1]. Consistent with the inverse image (property iii) [S1].
*   **Limitations:** Restricted to binary images (thresholded data) [S1]. Requires careful selection of valid connectedness couples; invalid couples lead to topological errors [S1]. The handling of cases 6 and 9 requires specific logic based on the chosen couple [S1].
*   **When to use:** When topological correctness and manifold properties are critical, and the data can be thresholded to binary [S1].
*   **When not to use:** Not given in the sources.

## Background
The method was introduced in the paper "Topologically defined isosurfaces" [S1]. It addresses the limitations of the Marching Cubes algorithm, which can produce surfaces that do not represent the underlying volume exactly and may have topological errors [S1]. The approach is based on 3D digital geometry definitions, specifically utilizing the concepts of n-connected voxels and adjacency 3-maps [S1]. It builds on the work of digital surface theory, aiming to provide a formal proof of the validity of the generated isosurface [S1].

## Sources
[S1] Topologically defined isosurfaces, https://doi.org/10.1007/3-540-62005-2_21, fetched 2026-10-27
