# Multilevel Hypergraph Partitioning

Also called: Multilevel bisection, Multilevel methods

## Overview
Multilevel Hypergraph Partitioning is a partitioning paradigm composed of coarsening, initial partitioning, and uncoarsening to enhance iterative methods [S1, unofficial]. It addresses the remapping problem in image-space parallel volume rendering, where changing visualization parameters disrupts load balance and increases execution time [S1, unofficial]. It builds on the Hypergraph Partitioning Remapping Model to minimize communication cost and maintain load balance when visualization parameters change.

## How it works
The method consists of three primary phases: Coarsening, Initial Partitioning, and Uncoarsening, often followed by Refinement [S1, unofficial].

**Inputs:** A hypergraph $H_0 = (V_0, N_0)$, where $V_0$ is the set of vertices and $N_0$ is the set of hyperedges [S1, unofficial]. The goal is to partition $V_0$ into $K$ parts [S1, unofficial].
**Outputs:** A partition of $V_0$ into $K$ disjoint sets $P_1, \dots, P_K$ such that $\bigcup P_i = V_0$ and $|P_i| \approx |V_0|/K$, minimizing cut size (hyperedges spanning multiple parts) while respecting load balance constraints [S1, unofficial].

### Data Structures
*   **Hypergraph Level $H_i$:** Constructed sequentially from $H_0$ through $H_m$, where $H_m$ is the coarsest hypergraph [S1, unofficial].
*   **Multinode:** A group of original vertices merged into a single vertex in a coarser level [S1, unofficial].
*   **Gain:** A metric used in initial partitioning to determine the benefit of moving a vertex to a cluster [S1, unofficial].

### Algorithm Steps

1.  **Coarsening:**
    Construct a sequence of hypergraphs $H_0, H_1, \dots, H_m$ where $H_m$ is the coarsest [S1, unofficial].
    *   For each level $i$ from $0$ to $m-1$:
        *   Cluster vertices from $H_i$ into multinodes to form $H_{i+1}$ [S1, unofficial].
        *   Clustering reduces the vertex count $|V_{i+1}| < |V_i|$ and increases vertex degrees [S1, unofficial].
    *   Repeat until the coarsest hypergraph with the desired vertex count is obtained [S1, unofficial].

2.  **Initial Partitioning:**
    Partition the coarsest hypergraph $H_m$ into two nearly equal-sized parts [S1, unofficial].
    *   **Greedy Hypergraph Growing (used in PaToH):**
        *   Select a random vertex as the seed.
        *   Grow a cluster by moving vertices into it based on their gain, starting with the highest gain [S1, unofficial].
        *   Stop when a fixed load balance criteria between the two resulting parts is satisfied [S1, unofficial].
        *   Assign vertices in the cluster to Part 1; remaining vertices to Part 2 [S1, unofficial].
    *   *Alternative:* Direct $K$-way partitioning can be used if $H_m$ is coarsened until $K$ vertices remain, but recursive bisection is more common [S1, unofficial].

3.  **Uncoarsening:**
    Project the partition from $H_i$ back to $H_{i-1}$ for $i = m$ down to $1$ [S1, unofficial].
    *   For each vertex in $H_{i-1}$ that was merged into a multinode in $H_i$, assign it to the same part as its parent multinode in $H_i$ [S1, unofficial].
    *   This provides an initial partition for the finer hypergraph [S1, unofficial].

4.  **Refinement:**
    After uncoarsening to a finer level, apply a refinement heuristic to improve partition quality [S1, unofficial].
    *   Use algorithms similar to Fiduccia-Mattheyses (FM) or Kernighan-Lin (KL) [S1, unofficial].
    *   Move vertices between parts to minimize the objective function (cut size) while ensuring load constraints are not violated [S1, unofficial].

5.  **Multi-way Partitioning (Recursive Bisection):**
    *   To partition into $K$ parts, apply the two-way bisection recursively [S1, unofficial].
    *   A two-way bisection is further partitioned in a recursive manner [S1, unofficial].
    *   It takes $\lceil \log_2 K \rceil$ bisection levels to partition a hypergraph into $K$ parts [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multilevel_hypergraph_partition(vertices, hyperedges, K, target_coarse_size):
    # 1. Coarsening
    levels = []
    mapping_history = []
    current_vertices = list(vertices)
    current_hyperedges = [set(e) for e in hyperedges]
    while len(current_vertices) > target_coarse_size:
        new_vertices = []
        v_to_new = {}
        matched = set()
        # Clustering: pair unmatched vertices in the same hyperedge
        for v in current_vertices:
            if v not in matched:
                u = None
                for edge in current_hyperedges:
                    if v in edge:
                        for neighbor in edge:
                            if neighbor != v and neighbor not in matched:
                                u = neighbor
                                break
                    if u: break
                if u is None:
                    for cand in current_vertices:
                        if cand not in matched:
                            u = cand
                            break
                if u is not None:
                    new_v = len(new_vertices)
                    v_to_new[v] = new_v
                    v_to_new[u] = new_v
                    new_vertices.append(new_v)
                    matched.add(v)
                    matched.add(u)
                else:
                    new_v = len(new_vertices)
                    v_to_new[v] = new_v
                    new_vertices.append(new_v)
                    matched.add(v)
        new_hyperedges = []
        for edge in current_hyperedges:
            new_edge = set()
            for v in edge:
                if v in v_to_new:
                    new_edge.add(v_to_new[v])
            if new_edge:
                new_hyperedges.append(new_edge)
        levels.append((current_vertices, current_hyperedges))
        mapping_history.append(v_to_new)
        current_vertices = new_vertices
        current_hyperedges = new_hyperedges

    # 2. Initial Partitioning (Greedy Hypergraph Growing)
    partition = greedy_bisect(current_vertices, current_hyperedges)

    # 3. Uncoarsening & 4. Refinement
    for i in range(len(levels) - 1, -1, -1):
        finer_vertices, finer_hyperedges = levels[i]
        v_to_new = mapping_history[i]
        projected = []
        for part in partition:
            new_part = set()
            for multinode_idx in part:
                for orig_v, new_v in v_to_new.items():
                    if new_v == multinode_idx:
                        new_part.add(orig_v)
            projected.append(new_part)
        partition = refine_partition(projected, finer_vertices, finer_hyperedges)

    # 5. Multi-way Partitioning (Recursive Bisection)
    if K > 2:
        all_vertices = set().union(*partition)
        partition = recursive_bisect(all_vertices, partition, finer_hyperedges, K)
    return partition

def greedy_bisect(vertices, hyperedges):
    # [G] Standard gain calculation based on hyperedge cut reduction
    seed = vertices[0]
    cluster = {seed}
    remaining = set(vertices) - cluster
    gains = {v: sum(1 for e in hyperedges if v in e and len(e & cluster) > 0) for v in remaining}
    # [G] Fixed load balance criteria: stop when sizes are within 10% of half
    target_size = len(vertices) // 2
    while remaining and abs(len(cluster) - target_size) > len(vertices) // 10:
        best_v = max(gains, key=gains.get)
        cluster.add(best_v)
        remaining.remove(best_v)
        gains = {v: sum(1 for e in hyperedges if v in e and len(e & cluster) > 0) for v in remaining}
    return [cluster, remaining]

def refine_partition(partition, vertices, hyperedges):
    # [G] FM/KL-like heuristic: iterate vertices, move if cut decreases and load holds
    improved = True
    while improved:
        improved = False
        for v in vertices:
            current_part = next(i for i, p in enumerate(partition) if v in p)
            best_part = current_part
            best_cut = count_cut(partition, hyperedges)
            for p_idx in range(len(partition)):
                if p_idx != current_part:
                    partition[current_part].remove(v)
                    partition[p_idx].add(v)
                    new_cut = count_cut(partition, hyperedges)
                    # [G] Simple load balance check
                    if new_cut < best_cut and abs(len(partition[0]) - len(partition[1])) <= 1:
                        best_cut = new_cut
                        best_part = p_idx
                    partition[p_idx].remove(v)
                    partition[current_part].add(v)
            if best_part != current_part:
                partition[current_part].remove(v)
                partition[best_part].add(v)
                improved = True
    return partition

def count_cut(partition, hyperedges):
    cut = 0
    for edge in hyperedges:
        parts_containing = sum(1 for p in partition if edge & p)
        if parts_containing > 1:
            cut += 1
    return cut

def recursive_bisect(vertices, partition, hyperedges, K):
    if K == 1:
        return [set(vertices)]
    if len(vertices) == 1:
        return [set(vertices)]
    # [G] Split vertices into two halves for bisection
    mid = len(vertices) // 2
    left = set(list(vertices)[:mid])
    right = vertices - left
    k1 = K // 2
    k2 = K - k1
    # Recursively partition sub-hypergraphs
    left_parts = recursive_bisect(left, [left, right], hyperedges, k1)
    right_parts = recursive_bisect(right, [left, right], hyperedges, k2)
    return left_parts + right_parts
```

## Subtopics

### Greedy Hypergraph Growing
An initial partitioning algorithm used by PaToH that grows a cluster around a randomly selected vertex to bisect the coarsest hypergraph [S1, unofficial]. Vertices are moved into the cluster according to their gains, starting from the vertex with the highest gain [S1, unofficial]. Cluster growth stops when a fixed load balance criteria between the two parts is satisfied [S1, unofficial]. Vertices in the cluster are assigned to the first part, and remaining vertices to the second part [S1, unofficial].

### [Hypergraph Coarsening](23490-hypergraph-coarsening.md)
The process of clustering vertices together in the same multinode to create a coarser hypergraph. It employs two main techniques: Matching-based clustering, where vertices are visited in random or predetermined order and grouped with an unmatched vertex; and Agglomerative clustering, which allows more than two vertices to involve in the same multinode.

## Operating characteristics
*   **Memory Complexity:** Requires storage for multiple levels of hypergraphs during coarsening [S1, unofficial].
*   **Performance:** The recursive bisection approach requires $\lceil \log_2 K \rceil$ bisection levels to partition into $K$ parts [S1, unofficial].
*   **Strengths:** Effectively reduces problem size for initial partitioning while preserving complex multi-way dependencies through hyperedges [G].
*   **Limitations:** Coarsening and uncoarsening phases add overhead; refinement heuristics may get trapped in local optima without careful gain scheduling [G].
*   **When to use:** Ideal for large-scale image-space parallel volume rendering where visualization parameters change frequently and load balance must be dynamically maintained [S1, unofficial].
*   **When not to use:** Unsuitable for static, small-scale scenes where direct partitioning overhead outweighs communication savings [G].

## Background
The multilevel hypergraph partitioning paradigm is composed of coarsening, initial partitioning, and uncoarsening to enhance iterative methods [S1, unofficial]. The PaToH tool uses the Greedy Hypergraph Growing algorithm for initial partitioning [S1, unofficial]. It is primarily applied in image-space parallel volume rendering to solve the remapping problem when visualization parameters change [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
