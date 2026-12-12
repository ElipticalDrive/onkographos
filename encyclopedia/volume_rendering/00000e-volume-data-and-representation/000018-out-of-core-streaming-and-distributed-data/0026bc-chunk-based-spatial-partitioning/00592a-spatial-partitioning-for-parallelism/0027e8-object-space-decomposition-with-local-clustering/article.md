# Object-space decomposition with local clustering

Also called: Graph-based clustering for unstructured grids, Local Clustering for Volume Rendering, Local clustering via MeTiS

## Overview
Object-space decomposition with local clustering is a parallel volume rendering technique that partitions unstructured tetrahedral grids into cell-clusters to balance rendering load and minimize inter-processor communication [S1, unofficial]. It solves the problem of high overhead associated with global clustering by allowing each processor to independently cluster its locally held chunk of volume data in parallel [S2, unofficial]. It eliminates the cost of global clustering by performing local clustering on each processor's assigned data chunk [S2, unofficial]. It builds on [Chunk-based spatial partitioning](3862-chunk-based-spatial-partitioning.md) [G].

## How it works
The method operates in two main phases: View-Independent Preprocessing (clustering) and the Remapping Phase [S1, unofficial]. This article details the clustering phase, which establishes the static partitioning structure [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   Global volume domain $\Omega$ partitioned into chunks, where each processor $P_k$ holds a local subset of tetrahedral cells $V_k$ [S2, unofficial].
*   The global view-independent visualization graph $Q_v = (N_v, E_v)$, where nodes represent cells and edges represent face-sharing connectivity [S1, unofficial].
*   Target number of clusters $C_{total}$, chosen empirically between the number of processors $K$ and the number of cells $|V|$ [S2, unofficial].

**Outputs:**
*   A global clustering solution $C = [C_1, C_2, ..., C_K]$ [S1, unofficial].
*   Local `ClusterData` structures for each processor containing vertex and cell arrays with updated connectivity [S1, unofficial].
*   Global `ClusterMapArray` mapping cluster IDs to processor assignments [S1, unofficial].
*   Contracted visualization graph $Q_c$ and migration cost function $T_c$ [S1, unofficial].

### Data Structures
**1. Local Visualization Graph ($Q_{local}$)**
*   Subgraph of $Q_v$ induced by nodes corresponding to local cells of $P_k$ [S1, unofficial].
*   Nodes: Local tetrahedral cells.
*   Edges: Face-sharing relationships between local cells.

**2. ClusterData Structure** (Maintained by each processor for each of its local cell-clusters)
*   `VertexArray`: List of vertices belonging to the cluster, using local indexing [S1, unofficial].
*   `CellArray`: List of cells belonging to the cluster, using local indexing [S1, unofficial].
    *   Each cell entry stores four neighbor identifiers. These are replaced by `(global_cluster_id, local_index)` pairs to maintain connectivity between clusters [S1, unofficial].
*   `TotalVolume`: Sum of volumes (in World Space Coordinates, WSC) of all constituent cells [S1, unofficial].

**3. ClusterMapArray** (Maintained by each processor)
*   Global array indexed by global cluster ID [S1, unofficial].
*   Components per cluster:
    1.  `Mapping`: Current processor assignment $M_e$ [S1, unofficial].
    2.  `Pointer`: Pointer to the local `ClusterData` structure if the cluster is local to $P_k$, otherwise null [S1, unofficial].

**4. Contracted Visualization Graph ($Q_c$)**
*   Nodes: Cell-clusters $C_i$.
*   Edges: Exist between $C_i$ and $C_j$ if they share at least one face through two neighbor cells [S1, unofficial].
*   Weights: Computed based on viewing parameter $v$ (view-dependent) or static metrics (view-independent) [S1, unofficial].

### Numbered Steps
1.  **Construct Local Graph:** Each processor $P_k$ constructs its local view-independent visualization graph $Q_{local}$, which is the subgraph of $Q_v$ induced by the node subset corresponding to its local cells [S1, unofficial].
2.  **Local Clustering:** Each processor $P_k$ concurrently performs a $q_k$-way clustering of its local graph $Q_{local}$ using the METIS graph partitioning tool [S1, unofficial].
    *   The local number of resulting clusters $q_k$ is selected to be proportional to the total node weight in its local graph [S1, unofficial].
    *   This scheme reduces variations in cluster weights to improve the efficiency of subsequent graph-partitioning based remapping [S1, unofficial].
    *   The $q_k$-way partitioning performed in each processor effectively constitutes a $K$-way global clustering solution $C = [C_1, C_2, ..., C_K]$ [S1, unofficial].
3.  **Update Connectivity:** In the `CellArray` structure of each local cell-cluster, the four global neighbor-cell identifiers of each cell are replaced by the global-cluster identifiers and local indices of the respective neighbor cells. This maintains connectivity information between cell-clusters within the local indexing scheme [S1, unofficial].
4.  **Assign Global IDs:** Each cluster in the overall environment is assigned a unique global cluster identifier, and the global mapping function $M_e$ is determined [S1, unofficial].
5.  **Construct Local Contracted Graph:** Each processor constructs its local portion of the contracted visualization graph $Q_c$. An edge $C_{ij}$ exists between clusters $C_i$ and $C_j$ if they share at least one face through two neighbor cells in these two clusters [S1, unofficial].
6.  **Broadcast Global Graph:** A copy of the global graph $Q_c$ is replicated in each processor by performing an all-to-all-broadcast operation [S1, unofficial]. This ensures that all processors have the topology of the contracted graph, allowing them to compute view-dependent weights independently later [S1, unofficial].
7.  **Compute Migration Costs:** The cluster-migration-cost function $T_c$ is defined. The migration cost of a cell-cluster is taken to be equal to the ratio of the size of its associated `ClusterData` structure to the size of an individual ray-segment information [S1, unofficial].
8.  **Broadcast Migration Costs:** Since each processor only knows the migration costs of its local clusters, an all-to-all broadcast operation is performed to let each processor become aware of the migration costs of all clusters [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def local_clustering_phase(local_cells, global_adj, target_clusters, num_processors):
    # Step 1: Construct Local Graph
    local_cell_ids = {cell.id for cell in local_cells}
    local_adj = {cid: [n for n in global_adj[cid] if n in local_cell_ids] for cid in local_cell_ids}

    # Step 2: Local Clustering
    local_weight = sum(cell.volume for cell in local_cells)
    # q_k is proportional to local weight. Global weight reduction is required to compute the exact proportion [G].
    global_weight = all_reduce_sum(local_weight)
    q_k = max(1, round(target_clusters * (local_weight / global_weight)))

    # Partition local graph into q_k clusters using a standard k-way partitioner [G]
    local_partition_ids = k_way_partition(local_adj, q_k)

    local_clusters = {pid: [] for pid in range(q_k)}
    for cell in local_cells:
        local_clusters[local_partition_ids[cell.id]].append(cell)

    # Step 3 & 4: Update Connectivity and Assign Global IDs
    global_cluster_ids = {pid: pid + num_processors * current_rank() for pid in local_clusters}

    local_cluster_data = {}
    for pid, cells in local_clusters.items():
        gcid = global_cluster_ids[pid]
        vertices = set()
        cell_array = []
        for cell in cells:
            vertices.update(cell.vertices)
            new_neighbors = []
            for n_id in cell.neighbors:
                n_gcid = get_global_cluster_id(n_id)
                n_local_idx = get_local_index_in_cluster(n_gcid, n_id)
                new_neighbors.append((n_gcid, n_local_idx))
            cell_array.append({'id': cell.id, 'neighbors': new_neighbors})

        total_volume = sum(c.volume for c in cells)
        local_cluster_data[gcid] = {
            'vertex_array': list(vertices),
            'cell_array': cell_array,
            'total_volume': total_volume
        }

    # Step 5: Construct Local Contracted Graph Q_c
    contracted_nodes = list(global_cluster_ids.values())
    contracted_edges = set()
    for cell in local_cells:
        my_gcid = global_cluster_ids[local_partition_ids[cell.id]]
        for n_id in cell.neighbors:
            n_gcid = get_global_cluster_id(n_id)
            if my_gcid != n_gcid:
                contracted_edges.add((min(my_gcid, n_gcid), max(my_gcid, n_gcid)))

    # Step 6: Broadcast Global Graph
    global_contracted_graph = all_to_all_broadcast(contracted_edges)

    # Step 7 & 8: Compute and Broadcast Migration Costs
    ray_segment_size = get_ray_segment_info_size()
    migration_costs = {}
    for gcid, data in local_cluster_data.items():
        cost = len(data['cell_array']) / ray_segment_size
        migration_costs[gcid] = cost

    global_migration_costs = all_to_all_broadcast(migration_costs)

    # Build ClusterMapArray
    all_global_ids = all_gather(global_cluster_ids.values())
    global_cluster_map = []
    for gcid in all_global_ids:
        if gcid in local_cluster_data:
            mapping = current_rank()
            pointer = local_cluster_data[gcid]
        else:
            mapping = get_owner_processor(gcid)
            pointer = None
        global_cluster_map.append({'mapping': mapping, 'pointer': pointer})

    return local_cluster_data, global_cluster_map, global_contracted_graph, global_migration_costs
```

### Parameters
*   **Number of Clusters ($C_{total}$):** Chosen empirically between the number of processors $K$ and the number of cells $|V|$ [S2, unofficial].
    *   Near $|V|$: Degrades performance due to huge hypergraph [S2, unofficial].
    *   Near $K$: Degrades load balance quality [S2, unofficial].
*   **Local Clusters ($q_k$):** Selected to be proportional to the total node weight in the local graph [S1, unofficial].

### Edge Cases and Pitfalls
*   **Global Uniqueness:** Global cluster identifiers must be unique across all processors. The local clustering step produces local IDs; a coordination step is required to map these to global IDs [S1, unofficial].
*   **Connectivity Updates:** Neighbor identifiers in `CellArray` must be correctly replaced with `(global_cluster_id, local_index)` pairs. Failure to do so breaks inter-cluster connectivity [S1, unofficial].
*   **Weight Proportionality:** The sum of local clusters $\sum q_k$ must equal the global target $C_{total}$. If local weights are not accurately estimated or if the proportional distribution is not balanced, the remapping phase efficiency may suffer [S1, unofficial].

## Subtopics

### [Remapping Phase](4250-remapping-phase.md)
Dynamically redistributes clustered volume data among processors to balance rendering load for a new viewing parameter. It solves load imbalance by recomputing processor assignment via weighted graph partitioning.

### [View Independent Preprocessing](23475-view-independent-preprocessing.md)
The initial phase that performs setup work independent of visualization parameters, including data ingestion, connectivity completion, and static graph partitioning.

### [Graph Partitioning for Cell Clusterization](23477-graph-partitioning-for-cell-clusterization.md)
Assigns tetrahedral volume cells to processor-specific clusters using the METIS tool to balance load and minimize communication.

## Operating characteristics
*   **Time Complexity:** The local clustering step is dominated by the METIS partitioning of the local subgraph, which is generally efficient for sparse graphs. The all-to-all broadcasts for the graph and migration costs add communication overhead proportional to the number of clusters [S1, unofficial].
*   **Memory Complexity:** Each processor stores its local `ClusterData` structures and a copy of the global contracted graph $Q_c$ and migration costs [S1, unofficial].
*   **Strengths:** Eliminates the cost of global clustering by allowing parallel local processing [S2, unofficial]. Reduces view-independent preprocessing overhead [S1, unofficial].
*   **Limitations:** Requires all-to-all broadcasts to synchronize global graph and cost information [S1, unofficial]. The quality of the initial clustering depends on the empirical choice of the total number of clusters [S2, unofficial].
*   **When to Use:** Suitable for unstructured grids where load balancing is critical and the viewing direction changes frequently, requiring dynamic remapping [S1, unofficial].

## Background
The method was developed in the context of parallel direct volume rendering of unstructured grids [S1, unofficial]. It was introduced in research by [S1, unofficial] and [S2, unofficial], which propose using local clustering to minimize the overhead of view-independent preprocessing. The approach leverages the METIS graph partitioning tool for efficient clustering [S2, unofficial]. It is part of a broader family of object-space decomposition techniques for parallel volume rendering [S1, unofficial].

## Sources
[S1] Parallel direct volume rendering of unstructured grids based on object-space decomposition, http://hdl.handle.net/11693/17897, fetched 2026-10-26 (unofficial)
[S2] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
