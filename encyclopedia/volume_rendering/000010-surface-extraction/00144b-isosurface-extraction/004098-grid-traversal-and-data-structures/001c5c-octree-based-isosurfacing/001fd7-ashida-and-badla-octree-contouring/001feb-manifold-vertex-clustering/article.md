# Manifold Vertex Clustering

Also called: Manifold Vertex Clustering Criterion, Octree-based simplification through manifold vertex clustering, Topology criterion for collapsible vertices, Topology-Constrained Clustering

## Overview
Manifold Vertex Clustering is a topological constraint applied to vertex clustering during isosurface extraction to ensure the simplified contour remains a closed 2-manifold [S1][S3, unofficial]. It solves the problem of non-manifold artifacts, such as edges shared by four polygons or vertices with non-disk-like neighborhoods, that arise when collapsing multiple finest-level vertices into a single representative vertex based solely on geometric error [S1][S3, unofficial]. It extends the adaptive contouring method by adding a topological constraint to the vertex clustering step [S1][S3, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- A set of vertices at the finest level of the octree, each associated with a Quadratic Error Function (QEF) derived from the dual contouring process [S2][S3, unofficial].
- A geometric threshold, a scalar value determining the maximum allowable QEF error for a vertex to be considered for clustering [S1][S2][S3, unofficial].

**Outputs:**
- A simplified octree where internal nodes are collapsed into leaf vertices [S2].
- A set of representative vertices for the simplified contour, guaranteed to form a 2-manifold if the criterion is satisfied for all collapses [S1][S3, unofficial].

### Data Structures
For each vertex $v$ in the clustering hierarchy (from finest level leaves up to the root), the algorithm maintains 13 scalar values [S1][S3, unofficial]:
1. $\chi(S_v)$: The Euler characteristic of the surface portion $S_v$ associated with $v$.
2. $e_i(S_v)$ for $i = 1, \dots, 12$: The number of intersections of the surface portion $S_v$ with the $i$-th edge of the octree cell $C_v$ [S1][S3, unofficial].

**Definitions:**
- $C_v$: The octree cell in which vertex $v$ was created by clustering [S1][S3, unofficial].
- $S_v$: The set of all polygons on the unsimplified surface (extracted at the finest level of the octree) incident on vertices that are clustered to form $v$ [S1][S3, unofficial]. Intuitively, $S_v$ is the one-ring neighborhood of $v$ on the unsimplified surface that gets collapsed to $v$ [S1][S3, unofficial].

### Algorithm Steps

#### 1. Base Case Computation (Leaf Cells)
For each vertex $v$ at the finest level of the octree (a leaf cell):
1. Identify the polygons dual to the edges associated with $v$ in the leaf cell [S1][S3, unofficial].
2. Set $\chi(S_v) = 1$ [S1][S3, unofficial].
3. For each of the 12 edges of the cell $C_v$: If the edge is associated with vertex $v$ (i.e., the polygon intersects this edge), set $e_i(S_v) = 1$ [S1][S3, unofficial]. Otherwise, set $e_i(S_v) = 0$ [S1][S3, unofficial].

#### 2. Recursive Computation (Internal Nodes)
When processing an internal node $v$ in the octree, which is formed by clustering a set of child vertices $\{v_k\}$ from the child cells of $C_v$:
1. **Compute Edge Intersections:** For each of the 12 edges $i$ of $C_v$, sum the intersections from the children:
   $$ e_i(S_v) = \sum_k e_i(S_{v_k}) $$
   where $e_i(S_{v_k})$ refers to the intersection count of child surface $S_{v_k}$ with the $i$-th edge of the parent cell $C_v$ [S1][S3, unofficial].
2. **Compute Euler Characteristic:** Calculate $\chi(S_v)$ using the inductive formula:
   $$ \chi(S_v) = \sum_k \chi(S_{v_k}) - \frac{\sum_k e(S_{v_k})}{4} $$
   where $e(S_{v_k})$ is the sum of intersections of $S_{v_k}$ along the internal edges of $C_v$ (edges shared between child cells) [S1][S3, unofficial].

#### 3. Manifold Criterion Check
A vertex $v$ is valid for clustering (i.e., the child vertices $\{v_k\}$ can be collapsed into $v$) if and only if both of the following conditions are met [S1][S3, unofficial]:
1. **Euler Characteristic Condition:** $\chi(S_v) = 1$ [S1][S3, unofficial]. This ensures that the portion of the surface $S_v$ being collapsed is topologically equivalent to an open disk (genus 0, single boundary) [S1][S3, unofficial]. If $\chi(S_v) \neq 1$, clustering may remove a surface component or result in a non-manifold vertex [S1][S3, unofficial].
2. **Edge Intersection Condition:** For each of the 6 faces of $C_v$, the sum of intersections of $S_v$ with the 4 edges of that face is either 0 or 2 [S1][S3, unofficial]. This ensures that the collapsing process only creates edges shared by exactly two polygons [S1][S3, unofficial]. If this condition is violated (e.g., 4 intersections on a face edge), clustering may introduce a non-manifold edge shared by four polygons [S1][S3, unofficial].

#### 4. Clustering Decision
- If both conditions are met, and the QEF error of the resulting vertex $v$ is below the geometric threshold, the vertex $v$ is accepted, and the child vertices $\{v_k\}$ are removed from the contour representation [S1][S3, unofficial].
- If the QEF error exceeds the threshold or if the manifold criterion fails, the vertex $v$ is not created; the child vertices $\{v_k\}$ remain in the contour (or are processed further up the tree) [S1][S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_manifold_metrics(vertex):
    """
    Computes chi(S_v) and e_i(S_v) for a vertex v in the octree hierarchy.
    Assumes a bottom-up traversal from leaves to root.
    """
    if vertex.is_leaf():
        chi = 1
        e_intersections = [0] * 12
        for edge_index in vertex.associated_edges:
            e_intersections[edge_index] = 1
        return chi, e_intersections

    child_chi_sum = 0
    parent_e_intersections = [0] * 12
    internal_edge_sum = 0

    # Standard octree edge indexing: 0-3 bottom face, 4-7 top face, 8-11 vertical
    # Internal edges of the parent cell are the 4 edges passing through the center.
    # Each internal edge is shared by exactly 4 child cells.
    # Mapping from parent internal edge index (0-3) to child local edge index.
    def map_internal_edge(cx, cy, cz, p_int_idx):
        # p_int_idx: 0 (x-axis), 1 (y-axis), 2 (z-axis), 3 (unused)
        if p_int_idx == 0:  # x-axis internal edge
            return 4 + cz * 4 + cy * 2 + cx
        elif p_int_idx == 1:  # y-axis internal edge
            return 4 + cz * 4 + cx * 2 + cy
        elif p_int_idx == 2:  # z-axis internal edge
            return 8 + cy * 2 + cx
        return None

    for child_vertex in vertex.children:
        child_chi, child_e = compute_manifold_metrics(child_vertex)
        child_chi_sum += child_chi

        # Map global parent edge index to child's local edge index
        def map_edge(global_idx, cx, cy, cz):
            if global_idx < 4:
                return global_idx if cz == 0 else global_idx + 4
            elif global_idx < 8:
                return global_idx - 4 if cz == 0 else global_idx
            elif global_idx < 10:
                return global_idx if cy == 0 else global_idx + 2
            else:
                return global_idx - 2 if cy == 0 else global_idx

        for g_idx in range(12):
            l_idx = map_edge(g_idx, child_vertex.cell_pos[0], child_vertex.cell_pos[1], child_vertex.cell_pos[2])
            if l_idx is not None:
                parent_e_intersections[g_idx] += child_e[l_idx]

        # Sum intersections on internal edges of the parent cell for the Euler formula
        # Internal edges are shared between siblings. We sum over the 4 internal edges.
        for p_int_idx in range(4):
            l_idx = map_internal_edge(child_vertex.cell_pos[0], child_vertex.cell_pos[1], child_vertex.cell_pos[2], p_int_idx)
            if l_idx is not None:
                internal_edge_sum += child_e[l_idx]

    chi = child_chi_sum - (internal_edge_sum / 4)
    return chi, parent_e_intersections

def check_manifold_criterion(chi, e_intersections):
    if chi != 1:
        return False
    # Define the 6 faces and their 4 edges each based on standard cube indexing
    faces = [
        [0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 10, 11],
        [0, 2, 8, 10], [1, 3, 9, 11], [4, 6, 8, 10]
    ]
    for face_edges in faces:
        face_intersection_sum = sum(e_intersections[edge_idx] for edge_idx in face_edges)
        if face_intersection_sum not in (0, 2):
            return False
    return True

def cluster_vertex(vertex, geometric_threshold):
    chi, e_intersections = compute_manifold_metrics(vertex)
    if not check_manifold_criterion(chi, e_intersections):
        return False
    if vertex.qef_error > geometric_threshold:
        return False
    return True
```

### Parameters
- **Geometric Threshold:** A scalar value determining the maximum allowable QEF error for a vertex to be considered for clustering [S1][S2][S3, unofficial].
- **Octree Resolution:** The depth of the octree determines the finest level vertices [S1][S2][S3, unofficial].

### Edge Cases and Pitfalls
- **Non-Manifold Edges:** If the edge intersection condition is violated (e.g., 4 intersections on a face edge), clustering may introduce a non-manifold edge shared by four polygons [S1][S3, unofficial].
- **Surface Component Removal:** If $\chi(S_v) \neq 1$, clustering may remove a surface component or result in a non-manifold vertex [S1][S3, unofficial].
- **Genus Preservation:** Condition 1 implies the genus of $S_v$ is zero [S3, unofficial]. Vertex clustering with this criterion preserves the genus of the unsimplified surface [S3, unofficial].
- **Sufficient but Not Necessary:** The two conditions are sufficient but not necessary for a 2-manifold [S1][S3, unofficial]. They are chosen for efficient verification during bottom-up collapse [S1][S3, unofficial].
- **Multiple Vertices per Cell:** A cell may contain multiple clustered vertices corresponding to disjoint components [S1][S3, unofficial]. The second condition places no limits on the number of intersections between the contour and each cell edge for disjoint components, but applies independently to each clustered vertex [S1][S3, unofficial].

## Operating characteristics
- **Time Complexity:** The computation of $\chi(S_v)$ and $e_i(S_v)$ is linear with respect to the number of vertices in the octree, as each vertex is processed once in a bottom-up traversal, and the operations per vertex are constant (summing 12 values) [S1][S3, unofficial].
- **Memory Complexity:** Requires storing 13 scalar values per vertex in the octree hierarchy [S1][S3, unofficial].
- **Strengths:** Guarantees a 2-manifold result; efficient recursive computation; preserves genus [S1][S3, unofficial].
- **Limitations:** The criterion is sufficient but not necessary, potentially rejecting valid collapses; requires pre-computation of QEFs and finest-level surface polygons [S1][S2][S3, unofficial].
- **When to Use:** When a manifold output is strictly required and the input surface is expected to be genus-0 or genus-preserving simplification is acceptable [S1][S3, unofficial].
- **When Not to Use:** If the surface has complex topology that might be incorrectly rejected by the sufficient conditions, or if non-manifold features are desired [S1][S3, unofficial].

## Background
Manifold Vertex Clustering was introduced by Ashida and Badla in their work on "Manifold Dual Contouring" [S1][S3, unofficial]. It extends the adaptive contouring method by adding a topological constraint to the vertex clustering step [S1][S3, unofficial]. The method was developed to address the issue of non-manifold artifacts in simplified isosurfaces generated by dual contouring [S1][S3, unofficial]. It has been cited and evaluated in subsequent works on octree-based simplification [S2].

## Sources
[S1] Manifold Dual Contouring, https://doi.org/10.1109/tvcg.2007.1012, fetched 2026-10-26
[S2] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S3] PDF Manifold Dual Contouring, https://people.engr.tamu.edu/schaefer/research/dualsimp_tvcg.pdf, fetched 2026-10-27 (unofficial)
