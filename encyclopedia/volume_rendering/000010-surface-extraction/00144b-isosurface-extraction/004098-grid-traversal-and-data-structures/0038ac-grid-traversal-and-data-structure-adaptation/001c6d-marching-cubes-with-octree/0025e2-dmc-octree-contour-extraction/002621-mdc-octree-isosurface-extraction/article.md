# MDC Octree Isosurface Extraction

Also called: MDC, Multi-Dimensional Cell Octree

## Overview
MDC Octree Isosurface Extraction is an adaptive surface extraction algorithm that uses an octree data structure to recursively subdivide a 3D volume and generate a triangle mesh [S1, unofficial]. It processes cells, faces, and edges recursively, handling topology via vertex clustering and collapse logic to ensure manifold consistency [S1, unofficial]. It builds on [DMC Octree Contour Extraction](3661-dmc-octree-contour-extraction.md) by introducing a multi-dimensional cell approach that explicitly manages edge and face processing across octree boundaries to resolve ambiguities that simpler dual-contouring methods might miss [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field (implicitly defined by material values or sampled data), `root_size` (power of two), `global_pos` (world coordinates of root), `global_scale` (coordinate scaling factor), and `epsilon` (collapsibility threshold) [S1, unofficial].
*   **Output:** A triangle mesh (list of vertices and indices) representing the isosurface [S1, unofficial].

**Data Structures:**
*   **MDC_OctreeNode:**
    *   `m_vertices`: List of `MDC_Vertex` objects associated with this node.
    *   `vertexMask`: Bitmask indicating which vertices are present/active.
    *   `isSubdivided`: Boolean flag indicating if the node has children.
*   **MDC_Vertex:**
    *   `m_position`: 3D position vector.
    *   `m_normal`: 3D normal vector.
    *   `m_material`: Enum `Material` (Empty, Solid, Stone, Soil) [S1, unofficial].
    *   `m_error`: Scalar error value.
    *   `m_collapsible`: Boolean flag.
    *   `m_vertexIdx`: Index in the output mesh (or `kBadIndex`).
    *   `m_surfaceIdx`: Index used for clustering (Disjoint Set Union).
    *   `highestCollapsibleAncestor`: Pointer to the nearest ancestor vertex that is collapsible.
*   **Constants:**
    *   `kBadIndex`: `UINT32_MAX` [S1, unofficial].
    *   `kEdgeProcSharedEdge[D][i]`: Lookup table for shared edge indices for dimension `D` and node index `i` (where `D` is 0, 1, or 2, and `i` is 0..3) [S1, unofficial].
    *   `kMdcEdgeSetIndex[n][m]`: Lookup table mapping edge index `m` to vertex index in node `n`'s vertex list [S1, unofficial].
    *   `kCellEdgeEndpoint[myedge][0]`: Endpoint index of the edge within the cell [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Construct the `MDC_Octree` with `root_size`, `global_pos`, and `global_scale` [S1, unofficial].
    *   Validate that `root_size` is a power of two; throw an exception if not [S1, unofficial].

2.  **Vertex Collection (`addVerticesToMesh`):**
    *   Recursively traverse the octree.
    *   For each node, iterate through its vertices.
    *   If the node is a leaf, mark all its vertices as `collapsible = true`.
    *   If the node is not a leaf, mark a vertex as `collapsible = true` if its `m_error <= epsilon`.
    *   For each collapsible vertex:
        *   If it has no collapsible ancestor (i.e., `highestCollapsibleAncestor` is null or itself), add it to the mesh and assign a unique index.
        *   Otherwise, assign `kBadIndex` to `m_vertexIdx` [S1, unofficial].
    *   Recurse into children if the node is subdivided [S1, unofficial].

3.  **Cell Processing (`cellProc`):**
    *   If the current node is a leaf, return [S1, unofficial].
    *   Recursively process all 8 children [S1, unofficial].
    *   Call sub-face processing for dimensions 0, 1, and 2: `callSubFaceProc(0)`, `callSubFaceProc(1)`, `callSubFaceProc(2)` [S1, unofficial].
    *   Call sub-edge processing for dimensions 0, 1, and 2: `callSubEdgeProc(0)`, `callSubEdgeProc(1)`, `callSubEdgeProc(2)` [S1, unofficial].

4.  **Face Processing (`faceProc`):**
    *   For a given dimension `D`, identify the 2 nodes sharing the face [S1, unofficial].
    *   Resolve children if subdivided [S1, unofficial].
    *   If both nodes are leaves, return [S1, unofficial].
    *   Otherwise, call `callSubFaceProc(D)` [S1, unofficial].
    *   Recursively call `callSubEdgeProc` for dimensions `(D+1)%3` and `(D+2)%3` [S1, unofficial].

5.  **Edge Processing (`edgeProc`):**
    *   For a given dimension `D`, identify the 4 nodes sharing the edge [S1, unofficial].
    *   Resolve children if subdivided [S1, unofficial].
    *   If all 4 nodes are leaves, call `edgeProcLeaves(D)` [S1, unofficial].
    *   Otherwise, call `callSubEdgeProc(D)` [S1, unofficial].

6.  **Edge Processing Leaves (`edgeProcLeaves`):**
    *   For dimension `D`, get the shared edge index for each of the 4 nodes using `kEdgeProcSharedEdge[D][i]` [S1, unofficial].
    *   Get the vertex index for each node using `kMdcEdgeSetIndex[nodes[i]->vertexMask()][myedge]` [S1, unofficial].
    *   If any vertex index is invalid (negative or out of bounds), return [S1, unofficial].
    *   Get the `highestCollapsibleAncestor` for each of the 4 vertices [S1, unofficial].
    *   If any ancestor is null, return [S1, unofficial].
    *   Determine flip direction:
        *   Find the deepest node among the 4 [S1, unofficial].
        *   Check if the corner at `kCellEdgeEndpoint[myedge][0]` is `Material::Empty` [S1, unofficial].
        *   If so, set `flip = true`; otherwise `flip = false` [S1, unofficial].
    *   Add two triangles to the mesh using the vertex indices, respecting the `flip` flag [S1, unofficial].

7.  **Vertex Clustering (`clusterEdgeLeaves`):**
    *   For dimension `D`, get shared edge indices [S1, unofficial].
    *   Get the highest ancestor vertex for each of the 4 nodes [S1, unofficial].
    *   If a vertex's `m_surfaceIdx` is `kBadIndex`, add it to the vertices list and create a new set in the Disjoint Set Union (DSU) [S1, unofficial].
    *   Merge sets: `union(vertex[0], vertex[1])`, `union(vertex[2], vertex[3])`, `union(vertex[0], vertex[2])` [S1, unofficial].

8.  **Edge Clustering (`clusterEdge`):**
    *   For dimension `D`, take 4 nodes [S1, unofficial].
    *   Resolve children if subdivided [S1, unofficial].
    *   If all are leaves, call `clusterEdgeLeaves(D)` [S1, unofficial].
    *   Otherwise, call `callSubClusterEdge(D)` [S1, unofficial].

9.  **Face Clustering (`clusterFace`):**
    *   For dimension `D`, take 2 nodes [S1, unofficial].
    *   Resolve children if subdivided [S1, unofficial].
    *   If both are leaves, return [S1, unofficial].
    *   Otherwise, call `callSubClusterFace(D)` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
kBadIndex = 0xFFFFFFFF
# kEdgeProcSharedEdge[D][i] and kMdcEdgeSetIndex[mask][edge] are assumed to be global lookup tables
# kCellEdgeEndpoint[edge][0] is a global lookup table

class MDC_Vertex:
    def __init__(self, position, normal, material, error):
        self.m_position = position
        self.m_normal = normal
        self.m_material = material
        self.m_error = error
        self.m_collapsible = False
        self.m_vertexIdx = kBadIndex
        self.m_surfaceIdx = kBadIndex
        self.highestCollapsibleAncestor = None

class MDC_OctreeNode:
    def __init__(self, is_leaf=True):
        self.m_vertices = []
        self.vertexMask = 0
        self.isSubdivided = False
        self.children = [] if not is_leaf else None

def addVerticesToMesh(node, epsilon):
    # Mark collapsibility
    if node.isSubdivided:
        for v in node.m_vertices:
            if v.m_error <= epsilon:
                v.m_collapsible = True
                # Find highest collapsible ancestor
                # [G] Assuming parent traversal logic handles ancestor linking
                # In a recursive pass, we might need to pass down the current highest collapsible
                pass
    else:
        for v in node.m_vertices:
            v.m_collapsible = True

    # Assign indices
    for v in node.m_vertices:
        if v.m_collapsible and v.highestCollapsibleAncestor is None:
            v.m_vertexIdx = next_mesh_index() # Global counter
            v.highestCollapsibleAncestor = v
        else:
            v.m_vertexIdx = kBadIndex

    if node.isSubdivided:
        for child in node.children:
            addVerticesToMesh(child, epsilon)

def edgeProcLeaves(nodes, D):
    # nodes is a list of 4 MDC_OctreeNode objects
    edge_indices = []
    vertex_indices = []
    
    for i in range(4):
        myedge = kEdgeProcSharedEdge[D][i]
        # Get vertex index from node's vertex list
        # [G] Implementation detail: vertexMask and kMdcEdgeSetIndex map edge to vertex index in m_vertices
        v_idx = kMdcEdgeSetIndex[nodes[i].vertexMask][myedge]
        
        if v_idx < 0 or v_idx >= len(nodes[i].m_vertices):
            return # Invalid vertex index
        
        vertex_indices.append(nodes[i].m_vertices[v_idx])

    # Check ancestors
    ancestors = [v.highestCollapsibleAncestor for v in vertex_indices]
    if any(a is None for a in ancestors):
        return

    # Determine flip
    # Find deepest node (simplified: assume passed nodes are leaves, so depth is same)
    # [G] In recursive context, 'deepest' might refer to the node with the smallest size
    # Here we assume standard leaf processing where size is uniform
    deepest_node = nodes[0] 
    
    # Check corner material
    # [G] kCellEdgeEndpoint[myedge][0] gives the corner index in the cell
    # We need to determine the material at that corner. 
    # In MDC, this is often derived from the node's material or neighbor checks.
    # Assuming the node has a representative material or we check the scalar field.
    # The source says: "Check if the corner at ... is Material::Empty"
    # We assume nodes[i] has a way to query the material at the corner.
    # For simplicity, we assume the first node's material or a specific lookup.
    # [G] This is a gap: how to get material at specific corner? 
    # Likely, the octree nodes store material info or we sample the volume.
    # Let's assume a helper function getCornerMaterial(node, corner_idx)
    corner_idx = kCellEdgeEndpoint[myedge][0]
    is_empty = getCornerMaterial(deepest_node, corner_idx) == Material.Empty
    
    flip = is_empty

    # Add triangles
    v0, v1, v2, v3 = [a.m_vertexIdx for a in ancestors]
    
    if flip:
        # Flip winding
        addTriangle(v0, v2, v1)
        addTriangle(v0, v3, v2)
    else:
        addTriangle(v0, v1, v2)
        addTriangle(v0, v2, v3)

def callSubEdgeProc(D):
    # [G] This function handles non-leaf edge cases by recursing or calling sub-routines
    # The source mentions callSubEdgeProc(D) but doesn't detail its internal logic beyond
    # calling edgeProcLeaves if leaves.
    # We assume it recursively processes children or calls specific sub-face/edge logic.
    # For a complete implementation, this would involve traversing the octree structure
    # to find the relevant sub-nodes and calling edgeProc on them.
    pass

def cellProc(node):
    if node.isSubdivided == False:
        return
    
    # Process children
    for child in node.children:
        cellProc(child)
    
    # Process faces
    for D in range(3):
        callSubFaceProc(D)
        
    # Process edges
    for D in range(3):
        callSubEdgeProc(D)

def callSubFaceProc(D):
    # [G] Similar to callSubEdgeProc, this handles face processing for non-leaf nodes
    pass

def clusterEdgeLeaves(nodes, D):
    # Similar to edgeProcLeaves but for clustering
    vertex_indices = []
    for i in range(4):
        myedge = kEdgeProcSharedEdge[D][i]
        v_idx = kMdcEdgeSetIndex[nodes[i].vertexMask][myedge]
        if v_idx < 0 or v_idx >= len(nodes[i].m_vertices):
            return
        vertex_indices.append(nodes[i].m_vertices[v_idx])
        
    ancestors = [v.highestCollapsibleAncestor for v in vertex_indices]
    
    # Create DSU sets if needed
    for a in ancestors:
        if a.m_surfaceIdx == kBadIndex:
            a.m_surfaceIdx = next_dsu_index()
            dsu_make_set(a.m_surfaceIdx)
            
    # Merge sets
    dsu_union(ancestors[0].m_surfaceIdx, ancestors[1].m_surfaceIdx)
    dsu_union(ancestors[2].m_surfaceIdx, ancestors[3].m_surfaceIdx)
    dsu_union(ancestors[0].m_surfaceIdx, ancestors[2].m_surfaceIdx)

def clusterEdge(D):
    # [G] Placeholder for edge clustering logic
    pass

def clusterFace(D):
    # [G] Placeholder for face clustering logic
    pass
```

## Subtopics

### Manifold-Preserved Adaptive Contouring
An adaptive contouring approach to generate contour surfaces from solid models represented by Layered Depth-Normal Images (LDNI) sampled in three orthogonal directions [S2]. It builds an octree structure in a top-down manner, recursively subdividing cells based on topology and geometry criteria until the topology is simple and the geometry approximation error is less than a user-defined tolerance [S2]. It analyzes inside/outside configurations to overcome topology ambiguity and prevent non-manifold entities, exploiting two strategies to generate manifold-preserved mesh surfaces [S2]. The octree construction can be parallelized for multi-processor shared memory systems [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Adaptive subdivision implies complexity depends on the surface detail and `epsilon`.
*   **Memory Complexity:** Not given in the sources. Depends on the octree depth and vertex storage.
*   **Strengths:** Adaptive resolution allows for high detail where needed and coarser resolution elsewhere. Vertex clustering and collapse logic help maintain manifold topology.
*   **Limitations:** Requires careful handling of winding orders and edge cases (e.g., empty corners). Precision issues may arise with `epsilon` thresholds.
*   **When to use:** When extracting isosurfaces from volumetric data with varying levels of detail and when manifold consistency is critical.
*   **When not to use:** For simple, uniform grids where standard Marching Cubes is sufficient, or when real-time performance is critical and adaptive overhead is too high.

## Background
The MDC Octree Isosurface Extraction algorithm is part of the Isomesh library, released under the MIT license by Pavel Asyutchenko (sventeam@yandex.ru) in 2018 [S1, unofficial]. It is designed as a collection of isosurface extraction algorithms, providing an adaptive alternative to fixed-grid methods.

## Sources
[S1] Svenny/isomesh, https://github.com/Svenny/isomesh, fetched 2026-10-27 (unofficial)
[S2] Layered Depth-Normal Images for Complex Geometries: Part Two — Manifold-Preserved Adaptive Contouring, https://doi.org/10.1115/detc2008-49576, fetched 2026-10-26
