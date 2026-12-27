# Discrete Surface Extraction via Oriented Graphs

Also called: Combinatorial 2-manifold extraction, Combinatorial Iso-surface Construction, Iso-graph method, Local construction on 8-cube, Oriented loop extraction

## Overview
Discrete Surface Extraction via Oriented Graphs is a method for extracting an iso-surface from a discrete 3D image by constructing a local graph on 8-cubes (voxels) and embedding oriented loops from this graph into $\mathbb{R}^3$ [S1, unofficial]. It solves the topological consistency problem of Marching Cubes by using connectivity couples $(t, u)$ to resolve ambiguous configurations, ensuring the result is a valid 2-combinatorial manifold without boundary [S1, unofficial]. Unlike Marching Cubes, which uses lookup tables for triangles, this method builds a graph of oriented loops and then triangulates them, resolving ambiguities (cases 6 and 9) using connectivity couples rather than arbitrary choices [S1, unofficial].

## How it works
**Inputs:** A binary 3D image $I$ (voxels $v_k \in \{0, 1\}$), a valid connectivity couple $(t, u)$, and an iso-application $g$ [S1, unofficial].
**Outputs:** A triangulated 2-manifold embedded in $\mathbb{R}^3$ [S1, unofficial].

**Data Structures:**
*   **Voxel Indexing:** In an 8-cube $C_8$, voxels $v_k$ ($k=0..7$) are indexed by binary code $zyx$ [S1, unofficial].
*   **Adjacency:** Voxels are 6-adjacent if indices differ by 1 bit, 18-adjacent if by 1 or 2 bits, and 26-adjacent if by 1, 2, or 3 bits [S1, unofficial].
*   **Surfel:** An ordered pair of 6-adjacent voxels $(v_k, v_l)$ [S1, unofficial]. Its value is the tuple $(v_k, v_l)$ [S1, unofficial].
*   **4-Face:** An ordered 4-tuple of voxels forming a face of the 8-cube, viewed counter-clockwise from the interior [S1, unofficial]. The six faces are designated bottom, top, right, left, front, and back [S1, unofficial].
*   **Local Graph $G_{t,u}(C_8)$:** Composed of vertices (separators) and oriented arcs (1-arcs and optionally 0-arcs) [S1, unofficial].
*   **Global $\kappa\lambda$-iso-graph:** The union of all local graphs [S1, unofficial]. Vertices and arcs are fused if identical (ignoring orientation) [S1, unofficial]. It retains only the arcs, not their orientation [S1, unofficial].

**Steps:**

1.  **Define Connectivity Couple:** Select a valid couple $(t, u)$ from $\{(6, 18), (6, 26), (18, 6), (26, 6)\}$ [S1, unofficial]. Invalid couples like $(6, 6)$ or $(26, 26)$ induce locally different surfaces on the negative image [S1, unofficial].

2.  **Construct Local Graphs:** For each 8-cube $C_8$ in $I$:
    a. Identify the six ordered 4-faces [S1, unofficial]. Each 4-face induces four oriented surfels [S1, unofficial].
    b. Apply construction rules to each oriented surfel $(v_k, v_l)$:
        *   If value is $(0, 0)$ or $(1, 1)$: No vertex is created between the voxels [S1, unofficial].
        *   If value is $(0, 1)$: Create a vertex $\{v_k, v_l\}$ between the voxels [S1, unofficial]. An oriented arc enters this vertex (rentrant) [S1, unofficial].
        *   If value is $(1, 0)$: Create a vertex $\{v_k, v_l\}$ between the voxels [S1, unofficial]. An oriented arc leaves this vertex (sortant) [S1, unofficial].
    c. These created arcs are called 1-arcs [S1, unofficial]. Map the vertices (separators) into $\mathbb{R}^3$ using the iso-application $g$, which maps a pair of 6-adjacent voxels $\{u, v\}$ to the segment $\{u, v\}$ in $\mathbb{R}^3$ [S1, unofficial]. The 1-arcs are mapped to open segments included in the 4-face of the 8-cube [S1, unofficial]. For valid couples, these segments are disjoint from the $t-1$-skeleton of the front and $u-1$-skeleton of the back [S1, unofficial].
    d. **Handle 26-strict configurations:** If $C_8$ forms a '26-strict' configuration of 1-voxels (or 0-voxels) and $t=26$ (or $u=26$), add six non-oriented '0-arcs' between specific vertices [S1, unofficial]. The 0-arcs connect vertex $c_i$ to $d_j$ if $i \neq j$ [S1, unofficial].

3.  **Form Oriented Loops:** Arrange the oriented arcs of the local graph into a unique set of disjoint oriented loops [S1, unofficial].
    *   Each oriented 1-arc is adjacent to exactly one loop [S1, unofficial].
    *   Each loop has length $> 3$ (unless modified by 0-arcs) [S1, unofficial].
    *   **Special Case (26-strict):** If a 26-strict configuration exists with valid $t=26$ (or $u=26$), the initial loops from 1-arcs are rearranged by adding 0-arcs [S1, unofficial]. This results in six loops of length 3: $\{c_x; c_y; d_z\}$, $\{c_y; c_z; d_x\}$, $\{c_z; c_x; d_y\}$, $\{d_x; d_z; c_y\}$, $\{d_z; d_y; c_x\}$, $\{d_y; d_x; c_z\}$ [S1, unofficial].
    *   The resulting object is a 2-combinatorial manifold without boundary [S1, unofficial]. The $g$-complex is proper (no self-intersections) [S1, unofficial].

4.  **Triangulate:** Define a subdivision of an oriented loop as a set of oriented loops of length 3 that triangulate the original loop [S1, unofficial].
    *   The subdivision must be 'normal' (no loop formed by 3 vertices of the same 4-face) [S1, unofficial].
    *   The subdivision must be 'g-proper' (the $g$-complex is proper) [S1, unofficial].
    *   Triangulate the oriented loops to embed the 2-manifold into $\mathbb{R}^3$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_surface(image, connectivity_pair, iso_app):
    """
    Extracts an iso-surface using Discrete Surface Extraction via Oriented Graphs.
    
    Args:
        image: 3D binary array (0 or 1).
        connectivity_pair: Tuple (t, u) from {(6, 18), (6, 26), (18, 6), (26, 6)}.
        iso_app: Function mapping two 6-adjacent voxel coordinates to R3 segment.
        
    Returns:
        List of triangles representing the surface.
    """
    global_vertices = {}  # Maps vertex_id to R3 position
    global_edges = []     # List of directed edges (u, v)
    
    # Step 1 & 2: Construct Local Graphs and Global Graph
    for each 8-cube C8 in image:
        local_edges = []
        
        # Identify 6 ordered 4-faces of C8
        faces = get_ordered_4_faces(C8)
        
        for face in faces:
            # Each face induces 4 oriented surfels
            surfels = get_oriented_surfels(face)
            
            for surfel in surfels:
                vk, vl = surfel.voxels
                val = (image[vk], image[vl])
                
                if val == (0, 0) or val == (1, 1):
                    continue  # No vertex created [S1, unofficial]
                
                # Create vertex (separator)
                vertex_id = get_vertex_id(vk, vl)
                
                # Map to R3 using iso-application g [S1, unofficial]
                pos = iso_app(vk, vl)
                global_vertices[vertex_id] = pos
                
                # Determine arc direction based on surfel value [S1, unofficial]
                if val == (0, 1):
                    # Arc enters vertex (rentrant)
                    local_edges.append((vl, vertex_id))
                elif val == (1, 0):
                    # Arc leaves vertex (sortant)
                    local_edges.append((vertex_id, vk))

        # Handle 26-strict configurations [S1, unofficial]
        if is_26_strict(C8) and connectivity_pair[0] == 26:
            add_0_arcs(local_edges, local_vertices)
        elif is_26_strict(C8, background=True) and connectivity_pair[1] == 26:
            add_0_arcs(local_edges, local_vertices)

        # Fuse into global graph [S1, unofficial]
        global_edges.extend(local_edges)

    # Step 3: Form Oriented Loops [S1, unofficial]
    loops = form_loops(global_edges)

    # Step 4: Triangulate [S1, unofficial]
    triangles = triangulate_loops(loops, global_vertices)
    
    return triangles

def get_ordered_4_faces(C8):
    # Returns the 6 ordered 4-faces: bottom, top, right, left, front, back [S1, unofficial]
    # Each face is a list of 4 voxel indices ordered counter-clockwise from interior [G]
    return [
        [C8[0,0,0], C8[0,0,1], C8[0,1,1], C8[0,1,0]], # bottom
        [C8[1,1,1], C8[1,1,0], C8[1,0,0], C8[1,0,1]], # top
        [C8[0,0,0], C8[1,0,0], C8[1,0,1], C8[0,0,1]], # left
        [C8[0,1,1], C8[1,1,1], C8[1,1,0], C8[0,1,0]], # right
        [C8[0,0,1], C8[1,0,1], C8[1,1,1], C8[0,1,1]], # front
        [C8[0,0,0], C8[1,0,0], C8[1,1,0], C8[0,1,0]]  # back
    ]

def get_oriented_surfels(face):
    # Returns 4 oriented surfels from a 4-face [S1, unofficial]
    return [(face[i], face[(i+1)%4]) for i in range(4)]

def get_vertex_id(vk, vl):
    # Returns a unique ID for the separator between vk and vl [G]
    return tuple(sorted((vk, vl)))

def is_26_strict(C8, background=False):
    # Checks if C8 forms a 26-strict configuration of 1-voxels (or 0-voxels) [S1, unofficial]
    target = 0 if background else 1
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dz in [-1, 0, 1]:
                if dx == 0 and dy == 0 and dz == 0: continue
                if C8[dx+1, dy+1, dz+1] != target: return False
    return True

def add_0_arcs(arcs, vertices):
    # Adds six non-oriented 0-arcs connecting ci to dj if i != j [S1, unofficial]
    # This rearranges initial loops into six loops of length 3 [S1, unofficial]
    # Sources do not specify exact indexing of ci and dj [Comment]
    pass

def form_loops(global_edges):
    # Arranges oriented arcs into a unique set of disjoint oriented loops [S1, unofficial]
    # Each oriented 1-arc is adjacent to exactly one loop [S1, unofficial]
    # Each loop has length > 3 unless modified by 0-arcs [S1, unofficial]
    adj = {}
    for u, v in global_edges:
        adj.setdefault(u, []).append(v)
    visited = set()
    loops = []
    for start_node in adj:
        if start_node in visited: continue
        loop = []
        current = start_node
        while current not in visited:
            visited.add(current)
            loop.append(current)
            current = adj[current][0]
        loops.append(loop)
    return loops

def triangulate_loops(loops, vertices):
    # Subdivides oriented loops into triangles [S1, unofficial]
    # Subdivision must be 'normal' (no loop formed by 3 vertices of same 4-face) [S1, unofficial]
    # Subdivision must be 'g-proper' (g-complex is proper) [S1, unofficial]
    triangles = []
    for loop in loops:
        # Triangulate loop by fan or ear clipping [G]
        # Must satisfy 'normal' and 'g-proper' constraints [S1, unofficial]
        for i in range(1, len(loop) - 1):
            triangles.append((loop[0], loop[i], loop[i+1]))
    return triangles
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels, as it processes each 8-cube locally and then forms global loops [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of interface voxels (separators) and arcs [S1, unofficial].
*   **Strengths:** Guarantees topological correctness (2-manifold without boundary) by construction [S1, unofficial]. Resolves ambiguous configurations (cases 6 and 9) deterministically using connectivity couples [S1, unofficial].
*   **Limitations:** The result depends on the chosen connectivity couple $(t, u)$ [S1, unofficial]. The method is more complex to implement than Marching Cubes due to graph construction and loop formation [S1, unofficial].
*   **When to use:** When topological correctness is critical and ambiguous configurations are present [S1, unofficial].
*   **When not to use:** When performance is the primary concern and topological errors are acceptable (Marching Cubes is faster and simpler) [S1, unofficial].

## Background
The method was proposed by [S1, unofficial] in the thesis "Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable" (2000) [S1, unofficial]. It is based on the theory of discrete surfaces and connectivity couples [S1, unofficial]. It addresses the limitations of Marching Cubes, specifically the topological ambiguities in cases 6 and 9, by providing a combinatorial framework that ensures a valid 2-manifold [S1, unofficial].

## Sources
[S1] Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable, https://theses.hal.science/tel-00004892v1, fetched 2026-10-26 (unofficial)
