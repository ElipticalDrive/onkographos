# Dual Contouring on Octree

Also called: Dual Contouring on Signed Octrees, Dual Contouring with Octree, Dual Contouring: Seams & LOD for Chunked Terrain, Signed Octree Dual Contouring

## Overview
Dual Contouring on Octree is a surface extraction method that produces crack-free polygonal meshes from signed octrees by constructing vertices at cell boundaries via Quadratic Error Function (QEF) minimization and generating triangles along minimal edges [S1, S5, unofficial]. Unlike Marching Cubes, which requires Transvoxel to patch cracks between cells at different subdivision depths, this method operates directly on leaf nodes of varying sizes, preserving sharp features and providing Level of Detail (LOD) for free without seam-stitching [S1, unofficial]. It differs from sibling methods like [Isomesh Octree Build and Clustering](4984-isomesh-octree-build-and-clustering.md) by enforcing a single vertex per leaf cell via QEF, whereas clustering variants allow multiple vertices per cell to reduce polygon count in flat regions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A signed octree where each leaf node contains Hermite data (intersection point and normal) derived from a scalar field, a corner encoding bitmask indicating the sign of the scalar field at the cell's 8 corners, and a QEF solution (vertex position).
*   **Output:** A triangle mesh (vertex positions, normals, and index buffer).

**Data Structures:**
The octree node (`Octree<T>`) contains:
*   `bounds`: A `Cuboid` defining the 3D bounding box (min/max coordinates).
*   `children`: An array of 8 child `Octree<T>` pointers, `null` if the node is a leaf.
*   `data`: A `NodeData` struct (or `OctreeDrawInfo`) containing:
    *   `vertex`: `Vector3` (3D float position, solution to QEF).
    *   `normal`: `Vector3` (surface normal at vertex).
    *   `cornerEncoding`: `int` (bitmask of 8 bits; bit $i$ is 1 if corner $i$ is inside the isosurface, 0 if outside).
    *   `index`: `int` (mesh vertex index, initialized to -1).
    *   `size`: `float` (diagonal length of node bounds).

**Hardcoded Lookup Tables:**
Connectivity is defined by integer arrays mapping cell/face/edge indices to child indices and directions:
*   `edgevmap` (12x2): Maps edge indices to the two corner vertex indices they connect.
*   `cellProcFaceMask` (12x3): Maps cell face indices to two child indices and a direction.
*   `cellProcEdgeMask` (6x5): Maps cell edge indices to four child indices and a direction.
*   `faceProcFaceMask` (3x4x3): Maps face-level children to sub-children and directions.
*   `faceProcEdgeMask` (3x4x6): Maps face-level children to sub-edges and directions.
*   `edgeProcEdgeMask` (3x2x5): Maps edge-level children to sub-children and directions.
*   `processEdgeMask` (3x4): Maps edge directions to global edge indices.

**Algorithm Steps:**

1.  **Build Octree:** Recursively subdivide the domain. For each leaf, sample the scalar field to determine corner signs, construct the QEF from Hermite data on intersected edges, and solve for the vertex position [S2, S4, unofficial]. Mark nodes as leaves based on error thresholds or depth limits [S1, unofficial].
2.  **Generate Vertex Indices:** Traverse the octree. For every leaf node, assign a unique index to `data.index`, and append `data.vertex` and `data.normal` to the global vertex and normal lists [S3, unofficial].
3.  **Contour Cells:** Call `ContourCellProc(root)`.
    *   If the node is a leaf, return.
    *   Recursively call `ContourCellProc` on all 8 children.
    *   For each of the 12 faces of the cell, fetch the two adjacent child nodes using `cellProcFaceMask[i]` and call `ContourFaceProc`.
    *   For each of the 6 edges of the cell, fetch the four adjacent child nodes using `cellProcEdgeMask[i]` and call `ContourEdgeProc`.
4.  **Contour Faces:** `ContourFaceProc(nodes, direction)`:
    *   If either node is `null`, return.
    *   If both nodes are leaves, return (edge processing handles the boundary).
    *   For each of the 4 adjacent sub-faces, fetch the 2 adjacent sub-child nodes using `faceProcFaceMask` and recursively call `ContourFaceProc`.
    *   For each of the 4 adjacent sub-edges, fetch the 4 edge nodes using `faceProcEdgeMask` and the `orders` table, then recursively call `ContourEdgeProc`.
5.  **Contour Edges:** `ContourEdgeProc(nodes, direction)`:
    *   If any node is `null`, return.
    *   If all 4 nodes are leaves (or pseudo-nodes), call `ContourProcessEdge`.
    *   Otherwise, for each of the 2 adjacent sub-edges, fetch the 4 edge nodes using `edgeProcEdgeMask` and recursively call `ContourEdgeProc`.
6.  **Process Edge (Triangle Generation):** `ContourProcessEdge(nodes, direction)`:
    *   Initialize `ptrs` array of size 4 to -1.
    *   Initialize `signChange` array of size 4 to false.
    *   Initialize `minSize` to infinity, `minIndex` to 0, `flip` to false.
    *   Loop $i$ from 0 to 3:
        *   Get `data` from `nodes[i]`.
        *   Get `edge` index from `processEdgeMask[direction, i]`.
        *   Get `encoding` from `data.cornerEncoding`.
        *   Compute corner bits: $c0Sign = ((encoding \gg edgevmap[edge, 0]) \& 1) > 0$, $c1Sign = ((encoding \gg edgevmap[edge, 1]) \& 1) > 0$.
        *   `signChange[i] = c0Sign != c1Sign`.
        *   If `data.size < minSize`, update `minSize = data.size`, `minIndex = i`, and `flip = c0Sign`.
        *   If `data.index == -1`, set `data.index = vertices.Count`, add `data.vertex` to vertices, and add `data.normal` to normals.
        *   Set `ptrs[i] = data.index`.
    *   If `signChange[minIndex]` is true:
        *   If `flip` is true, add triangles `(ptrs[0], ptrs[1], ptrs[3])` and `(ptrs[0], ptrs[3], ptrs[2])`.
        *   Else, add triangles `(ptrs[0], ptrs[3], ptrs[1])` and `(ptrs[0], ptrs[2], ptrs[3])`.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ContourCellProc(node, vertices, normals, indices):
    if node is None:
        return
    if node.is_leaf():
        return
    
    # Process children
    for i in range(8):
        ContourCellProc(node.children[i], vertices, normals, indices)
        
    # Process faces
    for i in range(12):
        c = cellProcFaceMask[i]
        nodes = [node.children[c[0]], node.children[c[1]]]
        ContourFaceProc(nodes, c[2], vertices, normals, indices)
        
    # Process edges
    for i in range(6):
        c = cellProcEdgeMask[i]
        nodes = [node.children[c[0]], node.children[c[1]], node.children[c[2]], node.children[c[3]]]
        ContourEdgeProc(nodes, c[4], vertices, normals, indices)

def ContourFaceProc(nodes, direction, vertices, normals, indices):
    if nodes[0] is None or nodes[1] is None:
        return
    if nodes[0].is_leaf() and nodes[1].is_leaf():
        return
        
    # Recurse on sub-faces
    for i in range(4):
        c = faceProcFaceMask[direction, i]
        # Determine which parent node provides which child
        # Note: orders table logic from source [S3, unofficial] handles node selection
        face_nodes = []
        for j in range(2):
            if nodes[j].is_leaf():
                face_nodes.append(nodes[j])
            else:
                face_nodes.append(nodes[j].children[c[j]])
        ContourFaceProc(face_nodes, c[2], vertices, normals, indices)
        
    # Recurse on sub-edges
    orders = [[0, 0, 1, 1], [0, 1, 0, 1]]
    for i in range(4):
        c = faceProcEdgeMask[direction, i]
        edge_nodes = []
        for j in range(4):
            parent_idx = orders[c[0], j]
            child_idx = c[j+1]
            if nodes[parent_idx].is_leaf():
                edge_nodes.append(nodes[parent_idx])
            else:
                edge_nodes.append(nodes[parent_idx].children[child_idx])
        ContourEdgeProc(edge_nodes, c[5], vertices, normals, indices)

def ContourEdgeProc(nodes, direction, vertices, normals, indices):
    if any(n is None for n in nodes):
        return
    if all(n.is_leaf() or n.is_pseudo() for n in nodes):
        ContourProcessEdge(nodes, direction, vertices, normals, indices)
        return
        
    # Recurse on sub-edges
    for i in range(2):
        c = edgeProcEdgeMask[direction, i]
        edge_nodes = []
        for j in range(4):
            child_idx = c[j+1]
            # Logic to select from parent nodes based on edgeProcEdgeMask structure
            # Simplified: assume c maps to specific children of the 4 input nodes
            # In practice, edgeProcEdgeMask[direction][i] contains indices into the 4 input nodes' children
            # For implementation, one must map the 4 input nodes to the 2 sub-edges
            # Source [S5, unofficial] implies mutual recursion on pairs of edge-adjacent children
            # Here we assume a helper to extract the 4 relevant children
            edge_nodes.append(get_child_for_subedge(nodes, direction, i, j))
        ContourEdgeProc(edge_nodes, direction, vertices, normals, indices)

def ContourProcessEdge(nodes, direction, vertices, normals, indices):
    MAX_VERTS_PER_MESH = 30000
    if len(vertices) + 4 > MAX_VERTS_PER_MESH:
        flush_mesh(vertices, normals, indices) # Implementation detail [G]
        
    ptrs = [-1, -1, -1, -1]
    sign_change = [False, False, False, False]
    min_size = float('inf')
    min_index = 0
    flip = False
    
    for i in range(4):
        data = nodes[i].data
        edge_idx = processEdgeMask[direction, i]
        encoding = data.corner_encoding
        
        c0_sign = (encoding >> edgevmap[edge_idx, 0]) & 1
        c1_sign = (encoding >> edgevmap[edge_idx, 1]) & 1
        sign_change[i] = c0_sign != c1_sign
        
        if data.size < min_size:
            min_size = data.size
            min_index = i
            flip = c0_sign
            
        if data.index == -1:
            data.index = len(vertices)
            vertices.append(data.vertex)
            normals.append(data.normal)
            
        ptrs[i] = data.index
        
    if sign_change[min_index]:
        if flip:
            indices.extend([ptrs[0], ptrs[1], ptrs[3]])
            indices.extend([ptrs[0], ptrs[3], ptrs[2]])
        else:
            indices.extend([ptrs[0], ptrs[3], ptrs[1]])
            indices.extend([ptrs[0], ptrs[2], ptrs[3]])
```

**Parameters:**
*   `MAX_VERTS_PER_MESH`: Integer constant, typically 30,000, used to trigger mesh buffer flushing [S2, unofficial].
*   `simplificationTolerance`: Float threshold for collapsing clusterable nodes; typical values around $1.0$ for standard models [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Duplicate Vertices:** Prevented by checking `data.index == -1` before adding to the vertex list; existing indices are reused [S2, unofficial].
*   **Buffer Overflow:** Checked by `vertices.Count + 4 > MAX_VERTS_PER_MESH` before processing an edge [S2, unofficial].
*   **Triangle Winding:** Depends on the `flip` boolean, determined by whether the first corner bit at the minimum-size node equals `MATERIAL_AIR` (0). Incorrect logic inverts normals [S3, unofficial].
*   **Pseudo-Nodes:** Treated identically to leaf nodes during traversal [S3, unofficial].

## Subtopics

### [Adaptive Contouring via Octree Vertex Clustering](2142-adaptive-contouring-via-octree-vertex-clustering.md)
Adaptive Contouring via Octree Vertex Clustering constructs multi-resolution iso-surfaces by clustering vertices of child cells in an octree into a single vertex in a topologically safe manner. It allows an arbitrary number of vertices per cell to significantly reduce polygon count in flat regions, addressing the restrictive single-vertex-per-cell limitation of standard Dual Contouring. Unlike its siblings, it explicitly builds a "vertex tree" to manage hierarchical simplification and uses QEF minimization to determine the position of clustered vertices.

### [Adaptive Dual Contouring](3664-adaptive-dual-contouring.md)
Adaptive Dual Contouring (ADC) extracts a manifold mesh from a scalar density function by constructing an adaptive octree, computing a vertex position for each leaf node via a Quadratic Error Function (QEF) solver, and generating a mesh from these constrained vertices. It differs from standard Dual Contouring by replacing the uniform grid with an octree to avoid storing homogeneous cubes, and by simplifying the octree structure itself: interior nodes are collapsed into pseudo-leaves if the QEF residual of the merged children is below a tolerance, thereby reducing tessellation in flat or low-curvature regions. Unlike [Adaptive Contouring via Octree Vertex Clustering](2142-adaptive-contouring-via-octree-vertex-clustering.md) which clusters existing vertices, ADC generates vertices directly from QEF minimization during traversal.

### [Kdtree-based Iso-surface Extraction](3816-kdtree-based-iso-surface-extraction.md)
Kdtree-based Iso-surface Extraction extracts iso-surfaces from scalar fields using a hierarchical K-d tree built upon an octree, applying Quadratic Error Function (QEF) optimization and clusterability checks for vertex simplification. It differs from sibling methods by explicitly constructing a K-d tree to guide traversal and subdivision, while supporting a fallback octree-only mode for standard extraction.

### [Mesh Extraction from K-D Tree](4607-mesh-extraction-from-k-d-tree.md)
This method extracts a triangle mesh from a `RectilinearGrid` hierarchy by traversing the tree, generating vertex indices, and performing contouring operations on cells, faces, and edges. It processes the grid nodes directly without requiring a separate uniform grid or octree build.

### [Intersection-Free Dual Contouring](5313-intersection-free-dual-contouring.md)
Intersection-Free Dual Contouring is a surface extraction variant that prevents self-intersecting triangles in the resulting mesh, addressing a fundamental flaw in the original Dual Contouring algorithm where complex topology or high curvature can cause generated triangles to intersect. It distinguishes itself from standard Dual Contouring by performing pairwise intersection tests on the generated mesh and applying local tessellation or vertex splitting to resolve conflicts, ensuring a manifold, intersection-free output.

### [Vertex Clustering for Adaptive DC](5567-vertex-clustering-for-adaptive-dc.md)
Vertex Clustering for Adaptive DC is a modified dual contouring algorithm that employs topology-preserving simplification to maintain disconnected surface components within octree cells during isosurface extraction. Unlike standard adaptive dual contouring which may merge distinct components or fail to preserve topology under simplification, this method uses an enhanced cell representation to ensure that multiple disconnected contour patches are handled separately, improving adaptivity for complex geometries. It differs from later manifold-preserving variants by allowing multiple components per cell but lacking the strict 2-manifold guarantees of those successors.

### [Octree Construction for Dual Contouring](5913-octree-construction-for-dual-contouring.md)
This method constructs the spatial hierarchy required for Dual Contouring by recursively subdividing a volume into an octree, pruning branches that do not intersect the isosurface. It differs from sibling methods like [Mesh Extraction from K-D Tree](4607-mesh-extraction-from-k-d-tree.md) by using a fixed-depth hierarchical grid structure rather than a binary spatial partition, and from [Isomesh Octree Build and Clustering](4984-isomesh-octree-build-and-clustering.md) by focusing on single-vertex-per-leaf extraction logic rather than clustering [G]. It solves the problem of efficiently identifying which voxels contain surface geometry to minimize memory usage and processing time for sparse volumes [G].

### [Minimal Edge Dual Contouring Rule](23389-minimal-edge-dual-contouring-rule.md)
The Minimal Edge Dual Contouring Rule is a polygon generation method for extracting isosurfaces from simplified signed octrees that eliminates the need for extra subdivision and crack repair. It solves the problem of topological inconsistencies by restricting polygon generation to "minimal edges"—leaf cube edges that do not properly contain an edge of a neighboring leaf. Unlike the Perry/Frisken rule, which enumerates edges and then searches for containing cubes via neighbor walking, this method uses recursive functions to directly enumerate the sets of cubes containing a common minimal edge.

### Seam Generation for Adjacent Chunks
Seam Generation for Adjacent Chunks generates mesh vertices and indices along the boundary between two adjacent octree chunks to eliminate seams common in dual contouring implementations [S7, unofficial]. It initializes a `borderChildren` array and iterates over both chunks, fetching coordinates and edge indices from a 4D `edgeIndexLookup` array (shape [6][2][4][4]) to dispatch to `FaceProc` functions with correct winding/normal consistency [S7, unofficial].

### Peixoto and de Moura Discretization
Peixoto and de Moura Discretization complements the original DC algorithm with two discretization methods: Non-Compact Dual Simplification (NDS) and the Sewing Octree, designed to operate on polygonal surfaces generated by octree-based adaptive dual contouring [S8]. NDS focuses on preserving the simplified topology of non-compact surfaces; the sewing octree scheme combines two or more octrees that share faces or edges and contain portions of the surface polygonalized with dual contouring [S8]. The procedure guarantees that the resulting surface has the same topology as the original surface [S8].

## Operating characteristics
*   **Time Complexity:** Linear relative to the size of the octree, as there is one call to `faceProc` for each square/cube and one call to `edgeProc` for each edge in the quadtree/octree [S5, unofficial].
*   **Memory Complexity:** Proportional to the number of octree nodes and leaf vertices. The octree structure itself scales with the volume resolution and depth limit [S2, unofficial].
*   **Measured Performance:** For the Stanford Dragon model, the octree method produced 35,836 triangles, while a k-d tree method produced 22,608 triangles under an error threshold of $1.0$ [S4, unofficial]. Uniform grids produced 309,962 triangles for the same model [S4, unofficial].
*   **Strengths:** Produces crack-free surfaces on any octree grid by construction; operates directly on leaf nodes of differing size; preserves features (edges, corners) for arbitrary geometry; provides LOD for free without Transvoxel [S1, unofficial].
*   **Limitations:** Transitional areas where a single coarse cube is face-adjacent to four fine cubes generate triangles instead of quads [S5, unofficial]. Minimal edges in the middle of the shared coarse face are contained by only three cubes, requiring specific handling [S5, unofficial].
*   **When to Use:** Real-time destructible voxel terrain, chunked terrain with LOD, arbitrary geometry where sharp features must be preserved [S1, unofficial].
*   **When Not to Use:** When minimal polygon count is critical compared to feature preservation (k-d tree may be better) [S4, unofficial].

## Background
Dual Contouring on Octree originates from the work of Ju, Roberts, and Thirion (2001) on Dual Contouring, which introduced the QEF-based vertex placement and the minimal edge rule for signed octrees to ensure manifold, crack-free meshes [S5, unofficial]. It is used in real-time destructible-voxel implementations, such as GPU dual contouring in Unity, which utilize classic octree LOD without meshlets [S1, unofficial]. The method is an alternative to Marching Cubes, which requires Transvoxel to patch cracks between adjacent cells at different depths [S1, unofficial].

## Sources
[S1] research(render,world): LOD strategy for terraformable planet terrain, https://github.com/lobinuxsoft/kooch/issues/614, fetched 2026-10-26 (unofficial)
[S2] nivshalomlom/Dual-contouring, https://github.com/nivshalomlom/Dual-contouring, fetched 2026-10-26 (unofficial)
[S3] Alan-Baylis/DualContouring-3, https://github.com/Alan-Baylis/DualContouring-3, fetched 2026-10-26 (unofficial)
[S4] Danielmelody/KdtreeISO, https://github.com/Danielmelody/KdtreeISO, fetched 2026-10-27 (unofficial)
[S5] Dual Contouring, https://web.archive.org/web/20060906091758id_/http://www.cs.wustl.edu/%7Etaoju/research/dualContour.pdf, fetched 2026-10-29 (unofficial)
[S6] 3D Isosurfacing, https://doc.cgal.org/latest/Isosurfacing_3/index.html, fetched 2026-10-29
[S7] Tsarpf/procgen, https://github.com/Tsarpf/procgen, fetched 2026-10-26 (unofficial)
[S8] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
