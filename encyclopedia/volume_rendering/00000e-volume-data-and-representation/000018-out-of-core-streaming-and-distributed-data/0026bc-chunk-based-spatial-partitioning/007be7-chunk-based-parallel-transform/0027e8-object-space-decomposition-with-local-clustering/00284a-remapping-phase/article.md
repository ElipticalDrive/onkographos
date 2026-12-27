# Remapping Phase
Also called: Graph Partitioning, Graph Update
## Overview
The Remapping Phase dynamically redistributes clustered volume data among processors to balance rendering load for a new viewing parameter [S1, unofficial]. It solves the problem of load imbalance that arises when the viewing direction changes, causing previously balanced clusters to become heavy or light [S1, unofficial]. Unlike static partitioning, it recomputes the processor assignment by constructing a weighted graph of cluster interactions and partitioning it, ensuring that clusters mapped to the same processor share minimal boundary faces [S1, unofficial]. It builds on [Object-space decomposition with local clustering](4156-object-space-decomposition-with-local-clustering.md) [S1, unofficial].
## How it works
The Remapping Phase consists of three sequential steps: Graph Update (GU), Graph Partitioning (GP), and Cluster Migration (CM) [S1, unofficial]. The GU and GP steps constitute the view-dependent preprocessing overhead [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   Current mapping function $M_e$ (mapping clusters to processors) [S1, unofficial].
*   Previous remapping graph $Q_c$ (from the previous visualization instance) [S1, unofficial].
*   New viewing parameter $v$ [S1, unofficial].
*   Cluster data structures containing cell and node information [S2, unofficial].

**Outputs:**
*   New mapping function $M_e'$ (new processor assignment for each cluster) [S1, unofficial].
*   Updated distributed spatial partition with migrated cluster data [S1, unofficial].

### Data Structures
The method relies on specific data structures defined in the clustering phase [S2, unofficial]:

1.  **ClusterMap Array**: A global array on every processor [S2, unofficial]. Each element contains:
    *   `procId`: The identifier of the processor currently hosting the cluster.
    *   `Clusters`: A pointer to the local `Cluster` data structure [S2, unofficial].
2.  **Cluster Structure**:
    ```python
    struct Cluster {
        Cell *Cells;
        Node *Nodes;
        int CellCount;
        int NodeCount;
    }
    ```
3.  **Cell Structure**: Modified from the base cell structure to include neighbor cluster information [S2, unofficial]:
    ```python
    struct Cell {
        int vertices[4];
        int neighborCells[4];
        int neighborFaces[4];
        int neighborClusters[4]; // Stores the cluster ID on the other side of each face [S2, unofficial].
                                 // For internal faces, the current cluster's ID is assigned [S2, unofficial].
    }
    ```

### Definitions
*   **Pseudo-boundary face**: A face of a cell in cluster $C_i$ shared by two cells belonging to two different clusters [S1, unofficial].
*   **Boundary face**: A pseudo-boundary face that becomes a boundary face after remapping if the two clusters it separates are mapped to different processors [S1, unofficial].
*   **bf-face**: A face that is a boundary face for the current cluster in the current mapping [S1, unofficial].
*   **ff-face**: A face that is internal to the current cluster in the current mapping [S1, unofficial].
*   **NPC**: Normalized Projection Coordinates [S1, unofficial].
*   **WSC**: World Space Coordinates [S1, unofficial].

### Step 1: Graph Update (GU)
The goal is to construct the weighted remapping graph $Q_c$ for the new viewing parameter $v$ [S1, unofficial].

1.  **Recompute Node Weights**: For each cluster $C_i$, compute the rendering cost weight $w(n_i)$ using the formula [S1, unofficial]:
    $$w(n_i) = I_{\mathcal{C}}^v t_I + S_{\mathcal{C}}^v t_S + R_{\mathcal{C}}^v t_R$$
    Where:
    *   $t_I, t_S, t_R$ are unit costs for intersection, sample, and ray-segment operations (determined in prior sections) [S1, unofficial].
    *   $I_{\mathcal{C}}^v$: Number of ray-face intersections.
    *   $S_{\mathcal{C}}^v$: Number of samples.
    *   $R_{\mathcal{C}}^v$: Number of ray-segments.

    **Estimation of $I_{\mathcal{C}}^v$**:
    Approximated by summing the projection areas $a_f$ of the bf-faces of cells in cluster $C_i$ [S1, unofficial]. The projection area of a triangular face $f$ is computed as [S1, unofficial]:
    $$a_f = x_1(y_2 - y_3) + x_2(y_3 - y_1) + x_3(y_1 - y_2)$$
    Where $x_i, y_i$ are the x and y coordinates (in NPC) of the $i$-th vertex of face $f$ [S1, unofficial].
    *Optimization*: The implementation exploits that a bf-internal face of a cell is an ff-internal face of a neighbor cell [S1, unofficial]. This allows computing the projection area of each internal face only once, avoiding expensive face orientation checks [S1, unofficial].

    **Estimation of $S_{\mathcal{C}}^v$**:
    Estimated by calculating the volume of the cluster in NPC [S1, unofficial]. The number of samples in each unit cube in NPC is $1/A_c$, where $A_c$ is the distance between successive sampling points along a ray [S1, unofficial].
    Instead of recomputing volumes in NPC, the method uses a constant scaling factor $k$ between the view-independent WSC system and the view-dependent NPC system [S1, unofficial]. The volume of the cluster in WSC is stored in `ClusterData` [S1, unofficial]. The number of samples is estimated by [S1, unofficial]:
    $$S_{\mathcal{C}}^v = \text{Volume}_{WSC}(C_i) \times \frac{k}{A_c}$$
    The discretization error is confined to the boundary surface of the cluster [S1, unofficial].

    **Estimation of $R_{\mathcal{C}}^v$**:
    Approximated by the sum of projection areas of ff-external and ff-pseudo-boundary faces of $C_i$ using Eq. 6.2 [S1, unofficial].
    *Note*: Ray-segment generation costs are **not** included in the node weighting $w(n_i)$ [S1, unofficial]. The local rendering scheme generates ray-segments only for the ff-boundary faces of the entire subvolume (all local clusters combined) [S1, unofficial]. Minimizing cutsize in partitioning implicitly minimizes ray-segment generation [S1, unofficial].

2.  **Recompute Edge Weights**: For each edge $e_{ij}$ connecting clusters $C_i$ and $C_j$, compute the weight $w(n_i, n_j)$ [S1, unofficial]:
    *   Identify all pseudo-boundary faces shared by neighbor cells in $C_i$ and $C_j$ [S1, unofficial].
    *   Sum the projection areas of these faces (computed via Eq. 6.2) [S1, unofficial].
    *   This weight represents the interaction cost (communication + redundant computation) if $C_i$ and $C_j$ are mapped to different processors [S1, unofficial].

3.  **Local Augmentation**: Each processor computes the local portion of the weighted visualization graph [S1, unofficial]. It then performs local augmentations to construct the local portion of the remapping graph using the cluster-migration cost function $T_c$ and the current mapping function $M_e$ [S1, unofficial].

4.  **All-to-All Broadcast**: An all-to-all broadcast operation is performed on the local portions of the remapping graph so that each processor gathers a copy of the global remapping graph $Q_c$ [S1, unofficial].

### Step 2: Graph Partitioning (GP)
1.  **Concurrent Partitioning**: All processors concurrently execute RM-MeTiS for K-way partitioning of their copies of the remapping graph $Q_c$ using different random seeds [S1, unofficial].
2.  **Global Minimum**: Perform a global-minimum operation on the cutsize values of the local partition solutions to determine the best partition [S1, unofficial].
3.  **Broadcast Solution**: The processor that produced the best solution broadcasts its partition vector, which corresponds to the new mapping function $M_e'$, to all other processors [S1, unofficial].

### Step 3: Cluster Migration (CM)
1.  **Identify Migrations**: Compare the new mapping $M_e'$ with the current mapping $M_e$ [S1, unofficial]. Identify clusters whose assigned processors have changed [S1, unofficial].
2.  **Personalized Communication**: Clusters migrate to their new home processors through personalized communication of the respective `ClusterData` structures [S1, unofficial].
3.  **Update Mapping**: Each processor updates its `ClusterMapArray` structure according to the new mapping $M_e'$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def remapping_phase(current_mapping, previous_graph, viewing_param, unit_costs, 
                    all_clusters, neighbor_clusters, num_processors):
    # Step 1: Graph Update
    node_weights = {}
    for cluster_id, cluster_data in all_clusters:
        i_cv = 0.0
        for cell in cluster_data.cells:
            for face_idx in range(4):
                if cell.neighborClusters[face_idx] != current_mapping.get(cluster_id):
                    # [G] Standard projection routine to NPC
                    verts = project_to_npc(cell.vertices[face_idx], viewing_param)
                    x1, y1 = verts[0]
                    x2, y2 = verts[1]
                    x3, y3 = verts[2]
                    area = x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2)
                    i_cv += area
        
        volume_wsc = cluster_data.volume_wsc
        a_c = 1.0 / viewing_param.resolution
        k = 1.0
        s_cv = volume_wsc * (k / a_c)
        
        # Ray-segment costs (R_C^v t_R) are excluded from node weighting per source [S1, unofficial]
        w_n = i_cv * unit_costs[0] + s_cv * unit_costs[1]
        node_weights[cluster_id] = w_n

    edge_weights = {}
    for cluster_i, cluster_j in neighbor_clusters:
        e_weight = 0.0
        for shared_face in get_shared_faces(cluster_i, cluster_j):
            # [G] Standard projection routine to NPC
            verts = project_to_npc(shared_face, viewing_param)
            x1, y1 = verts[0]
            x2, y2 = verts[1]
            x3, y3 = verts[2]
            area = x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2)
            e_weight += area
        edge_weights[(cluster_i, cluster_j)] = e_weight

    local_graph = {"nodes": node_weights, "edges": edge_weights}
    # [G] Standard MPI all-to-all broadcast routine
    global_graph = all_to_all_broadcast(local_graph)

    # Step 2: Graph Partitioning
    seeds = [1, 2, 3, 4]
    local_partitions = []
    for seed in seeds:
        # [G] Standard RM-MeTiS partitioning routine
        partition = rm_metis_partition(global_graph, num_processors, seed)
        cutsize = compute_cutsize(partition, edge_weights)
        local_partitions.append((partition, cutsize))
    
    best_partition, best_cutsize = min(local_partitions, key=lambda x: x[1])
    # [G] Standard broadcast routine
    new_mapping = broadcast_best_partition(best_partition)

    # Step 3: Cluster Migration
    migrations = []
    for cluster_id, new_proc in new_mapping.items():
        if new_proc != current_mapping[cluster_id]:
            migrations.append((cluster_id, new_proc))
            
    for cluster_id, target_proc in migrations:
        # [G] Standard personalized communication routine
        send_cluster_data(cluster_id, target_proc)
        
    update_cluster_map_array(new_mapping)
    
    return new_mapping

def project_to_npc(vertex_indices, viewing_param):
    # [G] Standard projection routine to Normalized Projection Coordinates
    return [(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)]

def get_shared_faces(cluster_i, cluster_j):
    # [G] Standard neighbor lookup routine
    return []

def all_to_all_broadcast(local_graph):
    # [G] Standard MPI all-to-all broadcast routine
    return local_graph

def rm_metis_partition(graph, num_processors, seed):
    # [G] Standard RM-MeTiS partitioning routine
    return {node: seed % num_processors for node in graph["nodes"]}

def compute_cutsize(partition, edge_weights):
    cutsize = 0.0
    for (u, v), w in edge_weights.items():
        if partition[u] != partition[v]:
            cutsize += w
    return cutsize

def broadcast_best_partition(best_partition):
    # [G] Standard broadcast routine
    return best_partition

def send_cluster_data(cluster_id, target_proc):
    # [G] Standard personalized communication routine
    pass

def update_cluster_map_array(new_mapping):
    # [G] Standard array update routine
    pass
```

### Parameters and Typical Values
*   **$t_I, t_S, t_R$**: Unit costs determined empirically or analytically in Section 2.4 of the source [S1, unofficial]. Not given in the sources.
*   **$k$**: Constant scaling factor between WSC and NPC volumes. Not given in the sources.
*   **$A_c$**: Distance between successive sampling points along a ray. Derived from viewing parameters [S1, unofficial].
*   **RM-MeTiS Seeds**: Different random seeds are used for each processor to avoid worst-case behavior of the randomized algorithm [S1, unofficial]. Number of seeds not specified.

### Edge Cases and Pitfalls
*   **Transfer Function Changes**: Node and edge weights do not depend on the transfer function used for mapping scalar values to color and opacity [S1, unofficial]. If only the transfer function changes, the remapping phase should be skipped [S1, unofficial].
*   **Image Size Changes**: Although node and edge weights change with image size, the relative weights remain the same [S1, unofficial]. If only the image size changes, the remapping phase should be skipped [S1, unofficial].
*   **Discretization Error**: Errors in projection area approximation due to screen discretization do not significantly affect the total estimate for $I_C^v$ because of the summation of floating-point area values of contiguous faces [S1, unofficial].
*   **Ray-Segment Costs**: Ray-segment generation costs are excluded from node weighting because the local rendering scheme handles them at the subvolume level [S1, unofficial]. This relies on the assumption that cutsize minimization sufficiently minimizes ray-segment generation [S1, unofficial].
## Subtopics

### [Cluster Migration](6273-cluster-migration.md)
Cluster Migration (CM) transfers cluster data structures to their newly assigned processors after the remapping phase. It synchronizes the distributed spatial partition with updated processor assignments by physically relocating `ClusterData` via personalized communication. Unlike the remapping phase which computes the assignment, CM executes the data movement.

## Operating characteristics
*   **Time Complexity**: The GU step computes projection areas and volumes for each cluster and face [S1, unofficial]. The GP step involves RM-MeTiS, which is generally sub-linear or linear in the number of nodes and edges for graph partitioning [S1, unofficial]. The CM step migrates clusters to their new home processors through personalized communication of `ClusterData` structures [S1, unofficial].
*   **Memory Complexity**: Requires storing the global remapping graph $Q_c$ on each processor, which is $O(N + E)$ where $N$ is the number of clusters and $E$ is the number of edges [S1, unofficial].
*   **Measured Performance**: Not given in the sources [S1, unofficial].
*   **Scaling**: The all-to-all broadcast in GU can become a bottleneck for large numbers of processors. The concurrent partitioning with different random seeds avoids the worst-case behavior of the randomized RM-MeTiS algorithm [S1, unofficial].
*   **Strengths**: Dynamically adapts to viewing changes; minimizes redundant computation and communication overhead by minimizing cutsize; avoids worst-case behavior of the randomized RM-MeTiS algorithm [S1, unofficial].
*   **Limitations**: Requires all-to-all communication; preprocessing overhead for every view change; relies on accurate cost estimation [S1, unofficial].
*   **When to use**: When viewing parameters change such that node and edge weights change significantly, causing load imbalance [S1, unofficial].
*   **When not to use**: When only the transfer function or image size changes (weights remain relatively constant) [S1, unofficial].
## Background
The Remapping Phase is part of a parallel direct volume rendering system for unstructured grids based on object-space decomposition [S1, unofficial]. It was developed to address load balancing in image-space parallel rendering where the viewing direction affects the computational load of different clusters [S1, unofficial]. The method uses RM-MeTiS, a variant of the MeTiS graph partitioner, adapted for the specific cost model of volume rendering [S1, unofficial].
## Sources
[S1] Parallel direct volume rendering of unstructured grids based on object-space decomposition, http://hdl.handle.net/11693/17897, fetched 2026-10-26 (unofficial)
[S2] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
