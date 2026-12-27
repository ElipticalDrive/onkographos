# Tet-AMR Preprocessing and GPU Data Structure Construction

Also called: GPU-friendly Tet-AMR representation, Tetrahedral Adaptive Mesh Refinement Preprocessing

## Overview
This method converts a VTK unstructured mesh (VTU) containing only the leaf nodes of a Tetrahedral Adaptive Mesh Refinement (Tet-AMR) hierarchy into a GPU-friendly data structure suitable for volume rendering [S1, unofficial]. It reconstructs the full AMR hierarchy, removes duplicate vertices, reorders elements for efficient traversal, computes vertex-centered scalars, and builds a coarse-mesh bounding volume hierarchy (BVH) [S1, unofficial]. It is distinguished from sibling methods by its specific reliance on Bey's red-refinement rule for hierarchy reconstruction and its explicit handling of neighbor IDs for multi-level face adjacency [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** VTU file containing only leaf-level tetrahedral elements of a Tet-AMR hierarchy [S1, unofficial].
*   **Output:** A `Render_Data` structure on the GPU containing coarse mesh geometry, refinement tree metadata, and scalar data buffers [S1, unofficial].

**Data Structures**
The core output is the `Render_Data` struct, which flattens the hierarchy into arrays [S1, unofficial]:
*   `num_coarse_elements`: Count of coarse tetrahedra.
*   `num_elements`: Total count of all elements (coarse + fine).
*   `coarse_index`: Array of `vec3i` storing triangular face indices for coarse tetrahedra, pointing to `coarse_vertex`.
*   `coarse_vertex`: Array of `vec3f` storing 3D coordinates of coarse mesh vertices.
*   `tree_root_ids`: Array of `uint64_t` storing the element ID of the root for each refinement tree.
*   `macrocell_values`: Array of `vec2f` storing minimum and maximum density values for each coarse element.
*   `child_counts`: Array of `uint64_t` storing the number of descendants for each element.
*   `neighbors`: Array of `uint64_t` storing neighbor IDs for each element face.
*   `cell_data`: Array of `float` storing per-cell scalar values.
*   `vertex_data`: Array of `float` storing per-vertex scalar values.

**Algorithm Steps**

1.  **Remove Duplicate Vertices**: The input VTU contains duplicate vertices [S1, unofficial]. Identify unique shared vertices and store them in a unique vertex buffer [S1, unofficial]. Create an index array mapping each element's original vertex references to these unique vertex IDs [S1, unofficial]. This reduces data size and enables index-based processing [S1, unofficial].
2.  **Reconstruct Hierarchy and Compute Child Counts**: Since the input contains only leaves, reconstruct the parent-child relationships to form complete refinement trees [S1, unofficial]. Calculate the `child_count` for each element, defined as the total number of its descendants [S1, unofficial]. Remove child elements from the working set and replace them with their parent, continuing until the root of each tree is generated [S1, unofficial].
3.  **Reorder Elements**: Reorder elements within each refinement tree using a preorder traversal [S1, unofficial]. This ensures that every element appears before its next sibling's descendants [S1, unofficial].
    *   **ID Assignment**: The first child of an element is the "Top Outer" child, assigned ID `parentID + 1` [S1, unofficial]. Subsequent children are assigned IDs offset by the previous sibling's `child_count` plus one [S1, unofficial].
    *   **Sibling Order**: The order of sibling pairs is Top → Left → Right → Back [S1, unofficial]. Within each pair, the Outer child is ordered before the Inner child [S1, unofficial].
    *   **Vertex Reordering**: Reorder the vertices of each child relative to its parent to ensure consistent vertex ordering and positive signed volume [S1, unofficial].
4.  **Define Child Geometry (Bey's Red-Refinement)**: Subdivide parent tetrahedra into eight children using Bey's red-refinement rule [S1, unofficial]. Define the parent vertices as Top (T), Left (L), Right (R), and Back (B) [S1, unofficial]. Compute midpoints:
    $$ TL = (T+L)/2 $$
    $$ TB = (T+B)/2 $$
    $$ TR = (T+R)/2 $$
    $$ LR = (L+R)/2 $$
    $$ LB = (L+B)/2 $$
    $$ RB = (R+B)/2 $$
    The eight children, each with one-eighth the volume of the parent, are defined as:
    *   Top Outer: $\{T, TL, TR, TB\}$
    *   Top Inner: $\{LB, TB, TR, TL\}$
    *   Left Outer: $\{L, TL, LB, LR\}$
    *   Left Inner: $\{TR, LR, LB, TL\}$
    *   Right Outer: $\{R, RB, TR, LR\}$
    *   Right Inner: $\{LB, LR, TR, RB\}$
    *   Back Outer: $\{B, RB, LB, TB\}$
    *   Back Inner: $\{TR, TB, LB, RB\}$ [S1, unofficial].
5.  **Compute Vertex-Centered Scalars**: Traverse all leaf-level elements [S1, unofficial]. For each vertex of an element, accumulate scalar contributions from the cell scalar [S1, unofficial]. Calculate the final vertex-centered scalar using inverse distance weighting, incorporating the scalars and centroid distances of neighboring cells [S1, unofficial]. Store these values in a flat 1D array indexed by unique vertex IDs [S1, unofficial].
6.  **Store Neighbor IDs**: For each element face, store a single neighbor ID corresponding to a neighbor at the same or a coarser level [S1, unofficial]. This handles cases where adjacent elements are refined to different levels [S1, unofficial]. Faces on the mesh boundary have a neighbor ID with all bits set to 1 [S1, unofficial].
7.  **Discard Fine Vertices**: Discard the vertex coordinates of non-coarse (fine) elements [S1, unofficial]. These vertices are generated on the fly during rendering traversal using the refinement rules, reducing memory usage [S1, unofficial].
8.  **Build Coarse-Mesh BVH**: Construct a hardware BVH for the coarse mesh faces [S1, unofficial]. Use the `coarse_index` (triangular faces of coarse tetrahedra) and `coarse_vertex` buffers to build this structure [S1, unofficial].
9.  **Assemble GPU Data Structure**: Populate the `Render_Data` struct with `tree_root_ids` (element IDs of the roots for each tree), `macrocell_values` (min/max density ranges for each coarse element), `cell_data` (per-cell scalar buffer), `vertex_data` (per-vertex scalar buffer), `child_counts`, and `neighbors` [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_tet_amr(vtu_data):
    # Step 1: Remove duplicate vertices
    unique_vertices = []
    vertex_map = {}
    vertex_counter = 0
    for elem in vtu_data.elements:
        new_indices = []
        for v_idx in elem.vertices:
            if v_idx not in vertex_map:
                vertex_map[v_idx] = vertex_counter
                unique_vertices.append(vtu_data.vertices[v_idx])
                vertex_counter += 1
            new_indices.append(vertex_map[v_idx])
        elem.vertex_indices = new_indices

    # Step 2: Reconstruct hierarchy and compute child counts
    # The sources describe accumulating descendant counts and replacing children with parents until roots are formed.
    child_counts = {}
    # [Comment: Sources do not provide the exact traversal algorithm for hierarchy reconstruction.]
    
    # Step 3: Reorder elements in preorder
    # Assign IDs based on preorder traversal: Top Outer first (parentID + 1), subsequent children offset by previous sibling's child_count + 1.
    # Sibling order: Top -> Left -> Right -> Back. Outer before Inner.
    # Reorder child vertices relative to parent for consistent ordering and positive signed volume.
    ordered_elements = []
    # [Comment: Sources do not provide the exact preorder traversal implementation.]

    # Step 4: Define child geometry (Bey's red-refinement)
    # Midpoints: TL=(T+L)/2, TB=(T+B)/2, TR=(T+R)/2, LR=(L+R)/2, LB=(L+B)/2, RB=(R+B)/2
    # Children: Top Outer={T,TL,TR,TB}, Top Inner={LB,TB,TR,TL}, Left Outer={L,TL,LB,LR}, Left Inner={TR,LR,LB,TL},
    # Right Outer={R,RB,TR,LR}, Right Inner={LB,LR,TR,RB}, Back Outer={B,RB,LB,TB}, Back Inner={TR,TB,LB,RB}
    # [Comment: Vertex reordering logic is implicit in the traversal step.]

    # Step 5: Compute vertex-centered scalars
    vertex_scalars = {}
    for elem in vtu_data.elements:
        cell_scalar = vtu_data.cell_data[elem.id]
        centroid = compute_centroid(elem.vertices, unique_vertices)
        for v_idx in elem.vertices:
            v_id = unique_vertices[v_idx].id
            v_pos = unique_vertices[v_idx].position
            dist = distance(v_pos, centroid)
            weight = 1.0 / (dist + 1e-9)
            if v_id not in vertex_scalars:
                vertex_scalars[v_id] = (0.0, 0.0)
            s, w = vertex_scalars[v_id]
            vertex_scalars[v_id] = (s + cell_scalar * weight, w + weight)
    final_scalars = [s / w for (s, w) in vertex_scalars.values()]

    # Step 6: Store neighbor IDs
    neighbor_ids = []
    for elem in ordered_elements:
        for face in elem.faces:
            # Find neighbor at same or coarser level
            # [Comment: Sources do not provide the exact neighbor lookup algorithm.]
            neighbor = find_neighbor(face, ordered_elements)
            if neighbor is None:
                neighbor_ids.append(0xFFFFFFFFFFFFFFFF)
            else:
                neighbor_ids.append(neighbor.id)

    # Step 7: Discard fine vertices
    coarse_elements = [e for e in ordered_elements if e.is_coarse]
    coarse_vertex_indices = [e.vertex_indices for e in coarse_elements]
    coarse_vertices = [unique_vertices[i] for indices in coarse_vertex_indices for i in indices]
    # Deduplicate coarse vertices for BVH
    coarse_vertex_map = {}
    coarse_vertices_unique = []
    for v in coarse_vertices:
        if v not in coarse_vertex_map:
            coarse_vertex_map[v] = len(coarse_vertices_unique)
            coarse_vertices_unique.append(v)
    coarse_vertex_indices_flat = [coarse_vertex_map[v] for v in coarse_vertices]

    # Step 8: Build coarse-mesh BVH
    coarse_faces = build_triangular_faces(coarse_elements, coarse_vertex_indices_flat)
    # [Comment: Sources do not provide the BVH construction algorithm.]
    coarse_bvh = build_bvh(coarse_faces, coarse_vertices_unique)

    # Step 9: Assemble GPU data structure
    render_data = Render_Data()
    render_data.num_coarse_elements = len(coarse_elements)
    render_data.num_elements = len(ordered_elements)
    render_data.coarse_index = coarse_faces
    render_data.coarse_vertex = coarse_vertices_unique
    render_data.tree_root_ids = [e.id for e in vtu_data.roots]
    render_data.macrocell_values = compute_macrocell_ranges(coarse_elements, vtu_data.cell_data)
    render_data.child_counts = child_counts
    render_data.neighbors = neighbor_ids
    render_data.cell_data = vtu_data.cell_data
    render_data.vertex_data = final_scalars
    return render_data, coarse_bvh

def compute_centroid(vertices, unique_vertices):
    return sum(unique_vertices[i].position for i in vertices) / len(vertices)

def distance(p1, p2):
    return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)**0.5

def build_triangular_faces(coarse_elements, coarse_vertex_indices):
    faces = []
    for elem in coarse_elements:
        for i in range(4):
            face_indices = [coarse_vertex_indices[elem.id][j] for j in range(4) if j != i]
            faces.append(face_indices)
    return faces

def compute_macrocell_ranges(coarse_elements, cell_data):
    ranges = []
    for elem in coarse_elements:
        min_val = cell_data[elem.id]
        max_val = cell_data[elem.id]
        ranges.append((min_val, max_val))
    return ranges

class Render_Data:
    def __init__(self):
        self.num_coarse_elements = 0
        self.num_elements = 0
        self.coarse_index = None
        self.coarse_vertex = None
        self.tree_root_ids = None
        self.macrocell_values = None
        self.child_counts = None
        self.neighbors = None
        self.cell_data = None
        self.vertex_data = None
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method originates from research on GPU-accelerated volume rendering of adaptive mesh refinement data, specifically addressing the challenges of rendering tetrahedral AMR meshes [S1, unofficial]. It builds on Bey's red-refinement rule for tetrahedral subdivision [S1, unofficial]. The approach was developed to decouple the backend AMR data structure from the frontend rendering application, using VTU as a generalized interface [S1, unofficial].

## Sources
[S1] Computers & Graphics - Bilkent CS, http://www.cs.bilkent.edu.tr/~gudukbay/publications/papers/journal_articles/Unalan_Et_Al_CAG_2026.pdf, fetched 2026-11-05 (unofficial)
