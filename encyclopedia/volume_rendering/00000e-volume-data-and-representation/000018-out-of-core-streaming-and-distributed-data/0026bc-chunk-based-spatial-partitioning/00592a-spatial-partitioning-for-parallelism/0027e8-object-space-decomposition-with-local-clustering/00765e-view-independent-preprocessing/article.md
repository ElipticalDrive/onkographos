# View Independent Preprocessing

Also called: Clusterization Preprocessing, Graph Partitioning Preprocessing

## Overview
View Independent Preprocessing is the initial phase of a parallel volume rendering pipeline that performs all setup work independent of visualization parameters, executed once at program startup [S1, unofficial]. It solves the problem of distributing unstructured tetrahedral volume data across multiple processors and establishing the cluster-based spatial partitioning required for subsequent rendering phases [S1, unofficial]. It handles the initial data ingestion, connectivity completion, and static graph partitioning, whereas the [Remapping Phase](4250-remapping-phase.md) handles dynamic load balancing and the [Graph Partitioning for Cell Clusterization](23477-graph-partitioning-for-cell-clusterization.md) describes the specific algorithmic technique used within this phase [S1, unofficial][G].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume data stored in $P$ chunks on disk, where $P$ is the number of processors, with each chunk containing an equal amount of tetrahedral cell information [S1, unofficial].
*   **Output:** Local clusterization partitions, connectivity data structures, and (for SCA) a mapping of clusters to processors [S1, unofficial].

**Data Structures:**
*   **Local Connectivity Graph:** A graph representation of tetrahedral cells and their shared faces within a processor's local chunk [S1, unofficial].
*   **Cluster List:** A list of clusters sorted by total face area [S1, unofficial].

**Steps:**
1.  **Data Distribution:** A master processor reads the entire dataset from disk and sends one chunk to each of the $P$ processors, which treat their received chunk as local data [S1, unofficial].
2.  **Connectivity Completion:** Each processor concurrently constructs local data structures, and for external faces shared by cells stored in different processors, inter-processor communication is performed to complete the connectivity information [S1, unofficial].
3.  **Graph Construction:** Using the completed connectivity data, each processor creates a local clusterization graph [S1, unofficial].
4.  **Graph Partitioning:** The local graphs are input into the METIS graph partitioning tool, which uses the Greedy Graph Growing algorithm to output partitions representing the data clusterization [S1, unofficial].
5.  **Disconnected Cluster Elimination:** Processors inspect the returned partitions, performing a breadth-first search (BFS) on every cluster to check connectivity [S1, unofficial]. If a cluster is disconnected, it is separated into its connected components, and all smaller components are placed into a single newly created cluster to limit workload assignment error [S1, unofficial].
6.  **Cluster Mapping (SCA Scheme Only):** For the Scatter-Cluster-Assignment scheme, clusters are scattered among processors using a bin-packing-like method: calculate the sum of face areas for every cluster, sort the list in decreasing order, distribute clusters to the least heavily loaded processor in terms of face area sum, and apply a limit on the number of clusters per processor to balance cell counts [S1, unofficial]. For the Neighbor-Cluster-Assignment scheme, no scattering is needed as data chunks already consist of neighbor clusters [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_face_area(cluster, local_adj):
    # [G] Standard geometric calculation of face areas for a cluster
    return sum(len(local_adj[c]) for c in cluster)

def metis_call(graph):
    # [G] External METIS call; returns a list of partition IDs
    return [0] * len(graph)

def view_independent_preprocessing(dataset, num_processors, use_sca):
    # Step 1: Data Distribution
    chunk_size = len(dataset) // num_processors
    chunks = [dataset[i*chunk_size:(i+1)*chunk_size] for i in range(num_processors)]
    local_chunk = chunks[0]  # Each processor executes this block with its chunk

    # Step 2: Connectivity Completion
    local_adj = {cell: [] for cell in local_chunk}
    external_faces = {cell: [] for cell in local_chunk}
    # [G] Standard inter-processor communication to complete connectivity
    for cell in local_chunk:
        for neighbor in external_faces[cell]:
            local_adj[cell].append(neighbor)

    # Step 3: Graph Construction
    clusterization_graph = local_adj

    # Step 4: Graph Partitioning
    partitions = metis_call(clusterization_graph)

    # Step 5: Disconnected Cluster Elimination
    final_clusters = []
    seen_partitions = set()
    for pid in partitions:
        if pid in seen_partitions:
            continue
        seen_partitions.add(pid)
        cells_in_cluster = [c for c, p in zip(local_chunk, partitions) if p == pid]
        components = []
        visited = set()
        for cell in cells_in_cluster:
            if cell not in visited:
                comp = []
                queue = [cell]
                while queue:
                    curr = queue.pop(0)
                    if curr not in visited:
                        visited.add(curr)
                        comp.append(curr)
                        queue.extend(local_adj[curr])
                components.append(comp)

        if len(components) == 1:
            final_clusters.append(components[0])
        else:
            components.sort(key=len, reverse=True)
            final_clusters.append(components[0])
            merged_new = []
            for comp in components[1:]:
                merged_new.extend(comp)
            if merged_new:
                final_clusters.append(merged_new)

    # Step 6: Cluster Mapping (SCA)
    if use_sca:
        cluster_areas = []
        for cluster in final_clusters:
            area = compute_face_area(cluster, local_adj)
            cluster_areas.append((cluster, area))
        cluster_areas.sort(key=lambda x: x[1], reverse=True)
        proc_loads = [0.0] * num_processors
        proc_counts = [0] * num_processors
        max_clusters_per_proc = num_processors  # [G] Limit applied
        for cluster, area in cluster_areas:
            min_load = min(proc_loads)
            candidates = [i for i, l in enumerate(proc_loads) if l == min_load]
            chosen = None
            for c in candidates:
                if proc_counts[c] < max_clusters_per_proc:
                    chosen = c
                    break
            if chosen is None:
                chosen = candidates[0]
            proc_loads[chosen] += area
            proc_counts[chosen] += 1
    return final_clusters
```

**Parameters:**
*   **METIS Tool:** Uses the Greedy Graph Growing algorithm [S1, unofficial].
*   **Workload Metric:** Sum of face areas for SCA [S1, unofficial].
*   **Cluster Limit:** A limit on the number of clusters per processor is applied to balance cell counts [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Disconnected Clusters:** METIS may produce disconnected clusters, especially for workload assignment schemes using bounding boxes, and these must be eliminated to avoid increased hypergraph partitioning duration [S1, unofficial].
*   **Precision:** Not given in the sources.
*   **Boundaries:** External faces shared between processors require communication to complete connectivity [S1, unofficial].

## Subtopics

### Remapping Phase
Handles dynamic load balancing after the initial static partitioning. Chosen when workload varies significantly during rendering. [Remapping Phase](4250-remapping-phase.md)

### Graph Partitioning for Cell Clusterization
Describes the specific graph partitioning technique (METIS with Greedy Graph Growing) used within View Independent Preprocessing. Chosen for its efficiency in creating balanced clusters. [Graph Partitioning for Cell Clusterization](23477-graph-partitioning-for-cell-clusterization.md)

## Operating characteristics
*   **Time Complexity:** Dominated by graph partitioning (METIS) and connectivity completion, with BFS overhead for disconnected cluster elimination [S1, unofficial].
*   **Memory Complexity:** Requires storing local connectivity graphs and cluster data structures on each processor [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Assumes the number of data chunks equals the number of processors [S1, unofficial].
*   **Strengths:** Reduces view-dependent preprocessing time by pre-computing static partitions and handles disconnected clusters to ensure workload balance [S1, unofficial].
*   **Limitations:** Requires inter-processor communication for connectivity completion and the SCA scheme requires additional bin-packing logic [S1, unofficial].
*   **When to Use:** When the volume data is static and visualization parameters change frequently, allowing the preprocessing to be amortized [S1, unofficial].
*   **When Not to Use:** When the data distribution is already optimal for the NCA scheme, as no scattering is required [S1, unofficial].

## Background
This method originates from a hypergraph-partitioning based remapping model for image-space parallel volume rendering [S1, unofficial]. It is part of a four-phase implementation: View Independent Preprocessing, View Dependent Preprocessing, Cluster Migration, and Local Rendering [S1, unofficial]. The approach assumes 3D volume data is produced by simulations on parallel machines and stored in chunks corresponding to processors [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
