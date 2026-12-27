# Connected Triangle Cluster Filtering

Also called: Cluster-based Floater Removal, Mesh Post-Processing

## Overview
Connected Triangle Cluster Filtering removes floating artifacts and disconnected mesh components by clustering triangles based on shared vertices and discarding small clusters [S1, unofficial]. It serves as a post-processing step for isosurfaces, specifically addressing isolated geometry artifacts that persist after surface extraction [S1, unofficial]. Unlike its parent method which operates on vertex connectivity, this technique explicitly clusters individual triangles and uses a size-based threshold to determine validity [G].

## How it works
**Inputs and Outputs**
*   **Input:** A triangular mesh defined by a vertex array $V$ of size $N_v \times 3$ and a face array $F$ of size $N_f \times 3$, where each row contains indices into $V$ [G].
*   **Output:** A cleaned triangular mesh with small disconnected clusters removed [S1, unofficial].

**Data Structures**
*   **Cluster Data:** Arrays mapping each face index to a cluster ID, the count of faces per cluster, and the area of each cluster [S1, unofficial].

**Parameters**
*   `cluster_to_keep`: An index parameter used to determine the threshold by selecting the value at the corresponding position in the sorted list of cluster sizes [S1, unofficial].
*   `min_len`: An absolute minimum triangle count for a cluster to survive, typically 50, though an alternative implementation uses 1000 [S1, unofficial].

**Algorithm Steps**
1.  **Deep Copy:** Create a deep copy of the input mesh to preserve the original geometry [S1, unofficial].
2.  **Clustering:** Identify connected components of triangles, where two triangles are connected if they share a vertex [G]. Assign a unique cluster ID to each connected group of triangles [S1, unofficial]. Calculate the number of triangles and the total surface area for each cluster [S1, unofficial].
3.  **Threshold Determination:** Sort the clusters by their triangle count in ascending order [S1, unofficial]. Select a threshold value based on the index `cluster_to_keep` in this sorted list [S1, unofficial].
4.  **Minimum Size Enforcement:** Ensure the threshold is at least `min_len` triangles [S1, unofficial]. If the calculated threshold is less than `min_len`, use `min_len` as the effective threshold [S1, unofficial].
5.  **Mask Creation:** Create a boolean mask for all triangles [S1, unofficial]. Mark triangles belonging to clusters with a triangle count strictly less than the effective threshold as `True` (to be removed) [S1, unofficial].
6.  **Triangle Removal:** Remove all triangles marked in the mask from the mesh [S1, unofficial].
7.  **Vertex Cleanup:** Identify vertices that are no longer referenced by any remaining triangle [S1, unofficial]. Remove these orphaned vertices and re-index the face array to maintain consistency [G].
8.  **Degenerate Removal:** Remove degenerate triangles, defined as those with zero area or duplicate vertex indices within a single face [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def connected_triangle_cluster_filtering(vertices, faces, cluster_to_keep, min_len=50):
    # Step 1: Deep copy
    V = [list(v) for v in vertices]
    F = [list(f) for f in faces]
    N_v, N_f = len(V), len(F)

    # Step 2: Cluster connected triangles
    vertex_to_faces = [[] for _ in range(N_v)]
    for f_idx, face in enumerate(F):
        for v_idx in face:
            vertex_to_faces[v_idx].append(f_idx)

    parent = list(range(N_f))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj: parent[ri] = rj

    for v_idx, f_indices in enumerate(vertex_to_faces):
        if len(f_indices) > 1:
            for other in f_indices[1:]:
                union(f_indices[0], other)

    cluster_ids = [0] * N_f
    cluster_map = {}
    cid = 0
    for f_idx in range(N_f):
        root = find(f_idx)
        if root not in cluster_map:
            cluster_map[root] = cid
            cid += 1
        cluster_ids[f_idx] = cluster_map[root]
    num_clusters = cid

    cluster_counts = [0] * num_clusters
    cluster_areas = [0.0] * num_clusters
    for f_idx, c_id in enumerate(cluster_ids):
        cluster_counts[c_id] += 1
        p0, p1, p2 = V[F[f_idx][0]], V[F[f_idx][1]], V[F[f_idx][2]]
        e1 = [p1[i]-p0[i] for i in range(3)]
        e2 = [p2[i]-p0[i] for i in range(3)]
        cross = [e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]]
        cluster_areas[c_id] += (cross[0]**2 + cross[1]**2 + cross[2]**2)**0.5 * 0.5

    # Step 3: Convert to arrays (implicit in Python lists)
    # Step 4: Determine threshold
    sorted_counts = sorted(cluster_counts)
    idx = min(cluster_to_keep, len(sorted_counts) - 1)
    threshold = sorted_counts[idx] if len(sorted_counts) > 0 else 0

    # Step 5: Enforce minimum size
    if threshold < min_len:
        threshold = min_len

    # Step 6: Create mask
    mask = [cluster_counts[cluster_ids[f_idx]] < threshold for f_idx in range(N_f)]

    # Step 7: Remove triangles
    valid_faces = [F[i] for i in range(N_f) if not mask[i]]

    # Step 8: Remove unreferenced vertices
    used = set()
    for f in valid_faces:
        used.update(f)
    v_map = {old: new for new, old in enumerate(sorted(used))}
    new_V = [V[v] for v in sorted(used)]
    new_F = [[v_map[v] for v in f] for f in valid_faces]

    # Step 9: Remove degenerate triangles
    final_V, final_F = [], []
    for f in new_F:
        p0, p1, p2 = new_V[f[0]], new_V[f[1]], new_V[f[2]]
        e1 = [p1[i]-p0[i] for i in range(3)]
        e2 = [p2[i]-p0[i] for i in range(3)]
        cross = [e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]]
        area_sq = cross[0]**2 + cross[1]**2 + cross[2]**2
        if f[0] != f[1] and f[1] != f[2] and f[0] != f[2] and area_sq > 1e-9:
            final_F.append(f)
    final_V = new_V
    return final_V, final_F
```

**Edge Cases and Pitfalls**
*   Precision in area calculation may cause degenerate detection failures on near-zero area triangles; use a fixed epsilon like $10^{-9}$ [G].
*   The index `cluster_to_keep` must be clamped to the sorted list bounds to avoid out-of-range errors [G].
*   If the scene contains intentionally small valid meshes, the `min_len` parameter must be adjusted accordingly to prevent their removal [S1, unofficial].

## Subtopics

### Distance-based Face Pruning
A method to handle textureless surface areas by pruning triangle faces that are far from the inference results of the PM-MVS method and removing isolated components with small diameters [S2]. It addresses the failure of MVS methods to recover correct surfaces in textureless areas, which often results in convex hulls, concave envelopes, or isolated components [S2]. Use this variant when textureless regions cause MVS methods to produce geometric artifacts that standard connectivity filtering cannot resolve [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The filtering step is part of a larger pipeline; total pipeline time on the Tanks and Temples dataset ranges from 45 minutes to 1.2 hours on an NVIDIA RTX 3090 GPU, but the isolated filtering time is not provided [S1, unofficial].
*   **Strengths:** Effective at removing small floating artifacts and noise clusters disconnected from the main mesh body [S1, unofficial].
*   **Limitations:** May remove valid small objects if the threshold is set too high or if `min_len` is inappropriate for the scene scale [S1, unofficial]. Does not handle textureless artifacts directly [S2].

## Background
Used in mesh post-processing pipelines to clean up reconstructed geometry and remove isolated artifacts [S1, unofficial]. Implemented in repositories such as PGSR for 3D reconstruction workflows [S1, unofficial].

## Sources
[S1] zju3dv/PGSR, https://github.com/zju3dv/PGSR, fetched 2026-10-27 (unofficial)
[S2] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
