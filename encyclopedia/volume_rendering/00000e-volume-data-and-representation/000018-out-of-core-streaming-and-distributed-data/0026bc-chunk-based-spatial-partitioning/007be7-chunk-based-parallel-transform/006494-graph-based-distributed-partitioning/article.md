# Graph-Based Distributed Partitioning

Also called: METIS Bipartite Graph Partitioning, METIS graph partitioning, Offline METIS Bipartite Graph Partitioning, Offline Point Placement via Bipartite Graph Partitioning, Offline graph partitioning, Point placement

## Overview
Graph-Based Distributed Partitioning is an offline strategy for assigning 3D points (specifically 3D Gaussian splats) to distributed GPUs or machines by modeling data access patterns as a bipartite graph and partitioning it to minimize cross-partition communication edges while balancing memory usage [S1, unofficial]. Unlike geometric proximity methods (e.g., KD-trees, k-means) used in siblings like [Object-space decomposition with local clustering](4156-object-space-decomposition-with-local-clustering.md), this method explicitly accounts for camera view dependency, ensuring that points visible by the same camera are co-located even if they are spatially distant [S1, unofficial]. It builds on [Chunk-based spatial partitioning](3862-chunk-based-spatial-partitioning.md) [G].

## How it works
**Inputs:** A set of 3D points (e.g., Gaussian means) $\mathcal{P} = \{p_1, \dots, p_N\}$; a set of camera views (images) $\mathcal{I} = \{i_1, \dots, i_D\}$ with associated frustums; the number of target partitions (GPUs/machines) $K$ [S1, unofficial].
**Outputs:** An assignment map $A: \mathcal{P} \to \{0, \dots, K-1\}$ indicating which partition each point belongs to [S1, unofficial].

**Data Structures:**
1.  **Z-Order Sorted List:** Points sorted by their 3D Z-order (Morton code) to preserve spatial locality in a linear array [S1, unofficial].
2.  **Point Groups:** Contiguous blocks of $G$ points from the sorted list, each represented as a single vertex in the bipartite graph [S1, unofficial].
3.  **Bipartite Graph $G_{bip} = (V_P \cup V_I, E)$:**
    *   $V_P$: Vertices representing point groups. Size $|V_P| = \lceil N/G \rceil$ [S1, unofficial].
    *   $V_I$: Vertices representing images. Size $|V_I| = D$ [S1, unofficial].
    *   $E$: Edges $(p_g, i_j)$ exist if any point in group $p_g$ lies within the frustum of image $i_j$ [S1, unofficial].
    *   Vertex Weights: Each point group vertex $v \in V_P$ is assigned a weight $w_v$ proportional to the number of points it contains (typically $G$, or fewer for the last group) to enforce load balancing [S1, unofficial]. Image vertices are unweighted or weighted by resolution [G].

**Parameters:**
*   $G$: Group size for coarsening. Typical value: 1024–4096 [S1, unofficial]. More coarse-grained grouping makes it faster to compute point placement but compromises the placement quality [S1, unofficial].
*   $K$: Number of partitions (GPUs/machines) [S1, unofficial].

**Steps:**
1.  **Sort Points:** Compute the 3D Z-order (Morton code) for all points in $\mathcal{P}$ and sort them into a linear array [S1, unofficial].
2.  **Coarsen into Groups:** Divide the sorted array into contiguous blocks of $G$ points. Each block becomes a "point group" vertex $p_g \in V_P$ [S1, unofficial].
3.  **Construct Bipartite Graph:** For each point group $p_g$ and each image $i_j$, check if any point in $p_g$ is inside the frustum of $i_j$. If yes, add an edge $(p_g, i_j)$ to $E$ [S1, unofficial].
4.  **Assign Weights:** Assign weight $w_{p_g}$ to each point group vertex equal to the number of points it contains. This enforces load balancing (equal memory usage) during partitioning [S1, unofficial].
5.  **Hierarchical Partitioning:**
    *   **Stage 1 (Inter-node):** Partition the bipartite graph into $K_{\text{machines}}$ partitions using a graph partitioner (e.g., METIS). The objective is to minimize the number of edges crossing partition boundaries (communication) while keeping the sum of weights in each partition balanced [S1, unofficial].
    *   **Stage 2 (Intra-node):** For each machine, partition its assigned point groups among its local GPUs using the same bipartite graph partitioning approach, treating the local GPUs as the target partitions [S1, unofficial].
6.  **Assign Points:** Map each original point to its group, and thus to its assigned partition [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def graph_based_partition(points, cameras, num_partitions, group_size=2048):
    """
    points: List of 3D points (N, 3)
    cameras: List of camera frustums (D, frustum_params)
    num_partitions: Integer K
    group_size: Integer G
    Returns: Assignment array of length N, values in [0, K-1]
    """
    # Step 1: Sort points by Z-order
    morton_codes = compute_morton_codes(points)  # [G] Standard Morton code computation
    sorted_indices = sorted(range(len(morton_codes)), key=lambda i: morton_codes[i])
    sorted_points = [points[i] for i in sorted_indices]

    # Step 2: Create point groups
    num_groups = (len(sorted_points) + group_size - 1) // group_size
    groups = []
    for g in range(num_groups):
        start = g * group_size
        end = min(start + group_size, len(sorted_points))
        group_points = sorted_points[start:end]
        weight = len(group_points)
        original_indices = sorted_indices[start:end]
        groups.append({'points': group_points, 'weight': weight, 'original_indices': original_indices})

    # Step 3: Construct bipartite graph
    # Vertices: 0..num_groups-1 are point groups, num_groups..num_groups+D-1 are cameras
    adj = [[] for _ in range(num_groups + len(cameras))]
    for g_idx, group in enumerate(groups):
        for c_idx, camera in enumerate(cameras):
            if any(point_in_frustum(p, camera) for p in group['points']):  # [G] Standard frustum containment test
                adj[g_idx].append(num_groups + c_idx)
                adj[num_groups + c_idx].append(g_idx)

    # Step 4: Assign weights for load balancing
    node_weights = [group['weight'] for group in groups] + [1] * len(cameras)

    # Step 5: Hierarchical Partitioning
    # Call METIS_PartGraphKway with the constructed adjacency list and node weights
    # to minimize edge cuts while balancing partition weights.
    # METIS expects: num_nodes, num_edges, adj, node_weights, edge_weights, num_parts, ...
    part_ids = metis_bipartite_partition(adj, node_weights, num_partitions)

    # Extract partition IDs for point groups
    group_partitions = part_ids[:num_groups]

    # Step 6: Map back to original points
    assignment = [0] * len(points)
    for g_idx, group in enumerate(groups):
        p_id = group_partitions[g_idx]
        for orig_idx in group['original_indices']:
            assignment[orig_idx] = p_id

    return assignment

def compute_morton_codes(points):
    # Standard 3D Morton code computation: interleave bits of x, y, z coordinates
    # Returns list of integers
    codes = []
    for p in points:
        # [G] Standard Morton code bit-interleaving logic
        codes.append(0)
    return codes

def point_in_frustum(point, camera):
    # Check if point is inside camera's view frustum
    # Returns boolean
    return True  # [G] Standard frustum containment test

def metis_bipartite_partition(adj, node_weights, num_parts):
    # Standard graph partitioning function that minimizes edge cuts
    # while balancing partition weights using METIS_PartGraphKway.
    # Returns list of partition IDs for each node.
    # [G] Standard METIS interface implementation
    return [0] * (len(adj))
```

**Edge Cases and Pitfalls:**
*   **Precision:** Z-order sorting requires precise coordinate handling to preserve spatial locality in the linear ordering [S1, unofficial].
*   **Complexity:** Partitioning time varies by scene complexity. Scenes with complex topologies and large view frustums (e.g., Campus, BigCity Street) take longer [S1, unofficial].
*   **Group Size Trade-off:** A larger $G$ reduces graph size and partitioning time but compromises the placement quality [S1, unofficial].

## Subtopics

### Gaussian Partitioning
A method to assign Gaussians to distributed partitions (GPUs) based on their mean positions using recursive binary splitting to create axis-aligned convex partitions [S2, unofficial]. It selects the axis with the largest extent of the current Gaussian set, splits the set at the median Gaussian position along that axis, and repeats recursively to ensure Gaussian counts across partitions remain balanced [S2, unofficial]. The resulting axis-aligned boxes are assigned to GPUs [S2, unofficial]. It is chosen when view dependency is less critical than pure geometric balance, or as a baseline for comparison [G]. It is sensitive to initial partition imbalance; at 20% imbalance, per-iteration time increases by only 15–19% [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Graph construction is $O(N \cdot D)$ in the worst case (checking all points against all cameras), but coarsening reduces vertices to $N/G + D$, typically tens of thousands [S1, unofficial]. METIS partitioning is approximately linear in the number of graph vertices and edges [G].
*   **Memory Complexity:** Requires storing the sorted points, the bipartite graph (adjacency list), and the partition assignment [G].
*   **Measured Performance:** METIS partitioning time ranges from 3.4s to 46.9s across scenes, which is less than 1% of total training time [S1, unofficial].
*   **Strengths:** Significantly reduces communication overhead compared to random distribution or geometric-only methods by accounting for camera views [S1, unofficial].
*   **Limitations:** Offline process; requires knowledge of camera trajectories [G].
*   **When to use:** Large-scale static scene reconstruction with known camera poses [G].
*   **When not to use:** Real-time dynamic scenes with unknown or rapidly changing camera paths [G].

## Background
Originated in the context of distributed training and rendering of 3D Gaussian Splatting for large-scale scenes, specifically in the Gaian system [S1, unofficial]. It addresses the limitation of prior point cloud partitioning techniques (manual heuristics, KD-trees, k-means) which overlook camera view dependency [S1, unofficial]. The method leverages the METIS library for bipartite graph partitioning [S1, unofficial].

## Sources
[S1] Scaling Point-based Differentiable Rendering for Large-scale Reconstruction, https://doi.org/10.48550/arxiv.2512.20017, fetched 2026-10-26 (unofficial)
[S2] Splaxel: Efficient Distributed Training of 3D Gaussian Splatting for Large-scale Scene Reconstruction via Pixel-level Communication, https://doi.org/10.48550/arxiv.2606.18588, fetched 2026-10-26 (unofficial)
