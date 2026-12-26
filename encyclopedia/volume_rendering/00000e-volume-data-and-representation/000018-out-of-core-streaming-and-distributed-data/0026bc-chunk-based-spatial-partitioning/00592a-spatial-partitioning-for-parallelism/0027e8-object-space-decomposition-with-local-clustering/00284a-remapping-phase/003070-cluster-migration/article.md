# Cluster Migration
## Overview
Cluster Migration (CM) transfers cluster data structures to their newly assigned processors after the remapping phase [S2, unofficial]. It synchronizes the distributed spatial partition with updated processor assignments by physically relocating `ClusterData` via personalized communication [S1, unofficial]. Unlike the remapping phase which computes the assignment, CM executes the data movement [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The new cluster-to-processor mapping function $M$, the current `ClusterMapArray` on each processor, and the `ClusterData` structures currently resident on each processor [S1, S2, unofficial].
*   **Output:** Updated `ClusterMapArray` on each processor and the `ClusterData` structures distributed such that each processor holds the clusters assigned to it [S1, S2, unofficial].

**Data Structures:**
*   `ClusterData`: The data structure representing a cluster's geometric and volumetric information [S1, unofficial].
*   `ClusterMapArray`: An array or structure on each processor that tracks which clusters are currently mapped to that processor [S1, unofficial].

**Steps:**
1.  **Identify Migrations:** Determine which clusters have a new mapping $M(c)$ that differs from their current processor assignment [S1, unofficial].
2.  **Personalized Communication:** Perform an all-to-all personalized communication among all processors [S2, unofficial]. Each processor sends the `ClusterData` of its migrating clusters to the destination processors specified by $M$ [S1, S2, unofficial].
3.  **Replication:** Replicate the data structures of the migrating clusters on the destination processors [S2, unofficial].
4.  **Update Mapping:** Each processor updates its `ClusterMapArray` structure to reflect the new mapping $M$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cluster_migration(my_id, local_cluster_data, current_map, new_map, all_processors):
    # local_cluster_data: dict[cluster_id -> ClusterData]
    # current_map: dict[cluster_id -> processor_id]
    # new_map: dict[cluster_id -> processor_id]
    # all_processors: list[processor_id]

    # Step 1: Identify clusters to migrate
    migrating = {cid: data for cid, data in local_cluster_data.items() if new_map[cid] != my_id}

    # Step 2 & 3: All-to-all personalized communication and replication
    # Prepare send buffers for each destination processor
    send_buffers = {p: [] for p in all_processors}
    for cid, data in migrating.items():
        dest = new_map[cid]
        send_buffers[dest].append((cid, data))

    # Simulate all-to-all personalized communication
    received_data = {p: {} for p in all_processors}
    for src in all_processors:
        for dest in all_processors:
            if src == dest:
                continue
            for cid, data in send_buffers[dest]:
                received_data[dest][cid] = data

    # Step 4: Update local state and ClusterMapArray
    # Remove clusters that migrated away
    for cid in list(local_cluster_data.keys()):
        if new_map[cid] != my_id:
            del local_cluster_data[cid]

    # Add received clusters
    for cid, data in received_data[my_id].items():
        local_cluster_data[cid] = data

    # Update ClusterMapArray to reflect new mapping
    cluster_map_array = {cid: new_map[cid] for cid in local_cluster_data}
    return local_cluster_data, cluster_map_array
```

**Edge Cases and Pitfalls:**
*   **Precision:** Not given in the sources.
*   **Boundaries:** Not given in the sources.
*   **Degenerate Input:** Not given in the sources.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths and Limitations:** The explicit migration scheme avoids the worst-case behavior of randomized algorithms like RM-MeTiS [S1, unofficial].
*   **When to use it:** Use when the cluster-to-processor mapping has changed and data consistency across distributed nodes is required before rendering [G].
*   **When not to use it:** Not given in the sources.

## Background
Cluster Migration is part of a hypergraph-partitioning based remapping model for image-space parallel volume rendering [S2, unofficial]. The cluster-processor mappings are calculated by checking special vertex locations in the partition returned by PaToIl [S2, unofficial]. The method is used in conjunction with graph partitioning to minimize cutsize and maximize internal edges within partitions [S2, unofficial].

## Sources
[S1] Parallel direct volume rendering of unstructured grids based on object-space decomposition, http://hdl.handle.net/11693/17897, fetched 2026-10-26 (unofficial)
[S2] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
