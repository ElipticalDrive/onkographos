# Convex Contouring with Decision Trees

Also called: Convex Contouring, Convex contouring of volumetric data

## Overview
Convex Contouring is a table-driven isosurface extraction technique that generates topologically consistent surfaces with a local convexity property, ensuring that the negative space inside each cell is convex [S1]. Unlike [Marching Cubes](18063-topology-preserving-and-combinatorial-methods.md) which may produce disconnected non-convex negative space, this method preserves convexity, enabling fast collision detection on the triangulated isosurface [S1]. It differs from [Dual Contouring and Surface Nets](6319-dual-contouring-and-surface-nets.md) by not optimizing vertex positions for geometric error but rather for topological consistency and combinatorial optimality via decision trees [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric grid where each cell contains scalar values at its vertices. The underlying implicit function is assumed to be trilinear inside each cell [S1].
*   **Output:** A two-manifold mesh representing the isosurface, composed of triangles whose vertices lie on the cell edges [S1].

**Data Structures:**
1.  **Composite Look-up Table:** A table indexed by the sign configuration of the cell corners (which side of the isosurface each corner lies on). Each entry contains a pre-computed **Decision Tree** [S1].
2.  **Decision Tree:** A binary tree structure where each internal node represents a "4-point test" and each leaf represents a specific triangulation of a patch [S1].
3.  **Patch Representation:** A patch is a connected component of the convex contour boundary. It is defined by a ring of linear convex contours on the cell faces [S1].

**Algorithm Steps:**

1.  **Determine Sign Configuration:** For each cell, determine the sign of the scalar value at each of the 8 corners relative to the isosurface threshold. This yields a sign configuration index [S1].
2.  **Retrieve Decision Tree:** Access the composite look-up table using the sign configuration index to retrieve the associated decision tree [S1].
3.  **Identify Patches:** Determine the boundary of the convex contour on the cell faces. Since the linear convex contour in a 2D square face is uniquely determined by the signs at its 4 corners, neighboring cells share the same contour on common faces, ensuring topological consistency [S1]. Identify connected components (patches) and holes within the patch boundary [S1].
4.  **Pre-triangulation (Filtering):** Eliminate triangulations that contain ineligible triangles. A triangle is ineligible if it lies completely to the back of all non-degenerate border triangles formed by the edges [S1]. This reduces the set $S$ of possible triangulations [S1].
5.  **Execute Decision Tree:** Walk down the retrieved decision tree to select the correct triangulation from the remaining set $S$.
    *   At each node, perform a **4-point test** on four distinct edge intersections $V_1, V_2, V_3, V_4$ [S1].
    *   Check if $V_4$ lies on the front-facing side of the triangle $(V_1, V_2, V_3)$ [S1].
    *   **If $V_4$ is on the front-facing side:** The inverted triangle $(V_1, V_3, V_2)$ does not belong to the convex contour. Additionally, triangles $(V_1, V_2, V_4)$, $(V_2, V_3, V_4)$, and $(V_3, V_1, V_4)$ do not satisfy the convex hull property. Traverse the outcome branch corresponding to this test result [S1].
    *   **If $V_4$ is NOT on the front-facing side:** Triangles $(V_1, V_2, V_3)$, $(V_1, V_4, V_2)$, $(V_2, V_4, V_3)$, and $(V_1, V_3, V_4)$ do not lie on the convex contour. Traverse the other outcome branch [S1].
    *   **Degenerate Case:** If all four vertices lie on the same plane, either choice can be made [S1].
    *   Continue until a leaf node is reached, which specifies the final triangulation for the patch [S1].
6.  **Generate Triangles:** Construct the triangles for the patch using the vertices specified by the leaf node. Fill the negative regions on the cell faces with triangles to complete the convex hull of the negative space [S1].

**Formulas:**
*   **Convex Hull of Negative Space:** The convex hull is formed by all negative cell corners and edge intersections [S1].
*   **Lower Bound on Decision Tree Depth:** The minimal depth $D$ of the decision tree is lower bounded by:
    $$ D \ge \log_2 N $$
    where $N$ is the total number of triangulations in the set $S$ after pre-triangulation [S1].

**Parameters:**
*   **Maximum Patch Length:** The maximum length of a patch in a cubic cell that cannot be pre-triangulated is 6 [S1].
*   **Max Tests:** Any patch can be triangulated within at most 5 point-face trials [S1].
*   **Average Tests:** On average, 1.88 tests are required to determine the triangulation of a patch [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def convex_contouring(cell_vertices, cell_values, threshold, lookup_table):
    """
    Extracts the isosurface for a single cell using Convex Contouring.
    """
    # Step 1: Determine sign configuration
    signs = [1 if v >= threshold else 0 for v in cell_values]
    sign_index = sum(s << i for i, s in enumerate(signs))
    
    # Step 2: Retrieve Decision Tree
    decision_tree = lookup_table[sign_index]
    
    # Step 3: Identify Patches and Edge Intersections
    edge_intersections = compute_edge_intersections(cell_vertices, cell_values, threshold)
    patches = identify_patches(edge_intersections, signs, cell_vertices)
    
    all_triangles = []
    
    for patch in patches:
        # Step 4: Pre-triangulation filtering is implicit in the decision tree structure
        # The decision tree only contains valid paths for the reduced set S
        
        # Step 5: Execute Decision Tree
        current_node = decision_tree.root
        triangulation = None
        
        while current_node is not None:
            if current_node.is_leaf:
                triangulation = current_node.triangulation
                break
            
            # Step 5a: 4-point test
            v1, v2, v3, v4 = current_node.test_vertices
            
            # Compute normal of triangle (v1, v2, v3)
            normal = cross_product(subtract(v2, v1), subtract(v3, v1))
            
            # Check if v4 is on the front-facing side
            dot_val = dot_product(normal, subtract(v4, v1))
            
            if dot_val > 0:
                # V4 is on the front-facing side
                current_node = current_node.outcome_branch
            else:
                # V4 is NOT on the front-facing side
                current_node = current_node.other_branch
        
        if triangulation is None:
            triangulation = current_node.triangulation
            
        # Step 6: Generate Triangles
        for tri_indices in triangulation:
            t_vertices = [patch.vertices[i] for i in tri_indices]
            all_triangles.append(t_vertices)
            
    return all_triangles

def compute_edge_intersections(vertices, values, threshold):
    intersections = {}
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    for i, (v1_idx, v2_idx) in enumerate(edges):
        val1 = values[v1_idx]
        val2 = values[v2_idx]
        if (val1 >= threshold) != (val2 >= threshold):
            denom = val2 - val1
            if abs(denom) > 1e-9:
                t = (threshold - val1) / denom
                pos = add(vertices[v1_idx], multiply(subtract(vertices[v2_idx], vertices[v1_idx]), t))
                intersections[i] = pos
    return intersections

def identify_patches(edge_intersections, signs, vertices):
    patches = []
    faces = [
        (0, 1, 2, 3), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (0, 3, 7, 4), (1, 2, 6, 5)
    ]
    face_contours = []
    for face in faces:
        contour_edges = []
        for j in range(4):
            v1_idx = face[j]
            v2_idx = face[(j + 1) % 4]
            if signs[v1_idx] != signs[v2_idx]:
                edge_idx = None
                for e_idx, (a, b) in enumerate([(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]):
                    if (a == v1_idx and b == v2_idx) or (a == v2_idx and b == v1_idx):
                        edge_idx = e_idx
                        break
                if edge_idx in edge_intersections:
                    contour_edges.append(edge_intersections[edge_idx])
        if len(contour_edges) == 2:
            face_contours.append(contour_edges)
        elif len(contour_edges) == 4:
            face_contours.append(contour_edges[:2])
            face_contours.append(contour_edges[2:])
            
    used = set()
    for contour in face_contours:
        if len(contour) < 2: continue
        patch_vertices = contour
        patches.append(type('Patch', (), {'vertices': patch_vertices, 'boundary': patch_vertices})())
    return patches

def cross_product(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def dot_product(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def add(a, b):
    return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]

def subtract(a, b):
    return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]

def multiply(a, s):
    return [a[0]*s, a[1]*s, a[2]*s]
```

## Subtopics

### [4-point test](1224-4-point-test.md)
The 4-point test is a geometric filtering method used in convex contouring to identify which triangles from a set of candidate triangulations belong to the convex contour of volumetric data. It solves the ambiguity of surface configuration by enforcing the convex hull property, ensuring that all edge intersections and negative corners lie on one side of any triangle in the contour.

### [Multi-resolution Convex Contouring](1287-multi-resolution-convex-contouring.md)
Multi-resolution Convex Contouring is a view-dependent surface extraction method that accelerates rendering by contouring volumetric data at varying grid resolutions based on the viewer's distance. It extends Convex Contouring with Decision Trees by introducing transition cells to maintain topological consistency across resolution boundaries, significantly reducing triangle count and processing time while preserving visual detail. Unlike uniform contouring, it trades off some implementation complexity for performance gains, though its speed is still largely dominated by the processing of regular cells.

### [Cluster Connection Tree Table](11800-cluster-connection-tree-table.md)
The Cluster Connection Tree Table is a data structure used in convex contouring to summarize the topological connections between clusters of isosurface points across adjacent slices. It serves as the bridge between 2D slice processing and 3D surface construction by explicitly tracking which clusters in slice $i$ connect to clusters in slice $i+1$. Unlike methods that infer connectivity implicitly, this table stores explicit bidirectional links (Head and Tail IDs) and a correlation metric to enable the construction of topologically consistent surfaces with local convexity properties.

## Operating characteristics
*   **Time Complexity:** The per-cell processing time is dominated by the decision tree traversal. The depth of the decision tree is bounded by $\log_2 N$, where $N$ is the number of triangulations. The maximum depth is 5, and the average number of tests is 1.88 [S1].
*   **Memory Complexity:** Requires storage for the composite look-up table containing the decision trees. The size depends on the number of sign configurations and the complexity of the resulting trees [S1].
*   **Measured Performance:** The implementation performs over 2 million point classifications per second [S1].
*   **Strengths:**
    *   Generates convex negative space inside each cell, enabling fast collision detection [S1].
    *   Topologically consistent due to shared face contours [S1].
    *   Tables are constructed algorithmically, minimizing errors compared to manual tables like Marching Cubes [S1].
    *   Fast execution due to small decision trees [S1].
*   **Limitations:**
    *   Assumes trilinear interpolation within cells [S1].
    *   Multi-resolution extension requires handling transition cells to avoid cracks [S1].
*   **When to use:** When fast collision detection is required, or when convexity of the negative space is beneficial. Also suitable for real-time applications due to high performance [S1].

## Background
Convex Contouring was introduced in a paper titled "Convex contouring of volumetric data" [S1]. The method addresses the limitations of Marching Cubes, such as disconnected non-convex negative space and the susceptibility of manually created tables to errors [S1]. It was developed to provide a fast, table-driven alternative that guarantees topological consistency and local convexity [S1]. The technique has been extended to support multi-resolution contouring on nested grids [S1].

## Sources
[S1] Convex contouring of volumetric data, https://doi.org/10.1007/s00371-003-0216-0, fetched 2026-10-28
