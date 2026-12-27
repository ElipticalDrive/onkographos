# One-Phase Hypergraph Partitioning Model

Also called: Hypergraph Partitioning Model (HP), Hypergraph Partitioning Remapping Model with Special Vertices, One-Phase Hypergraph Partitioning (IIP)

## Overview
The One-Phase Hypergraph Partitioning (IIP) model is a remapping strategy for image-space (IS) parallel volume rendering that simultaneously determines screen-processor and data-processor mappings [S1, unofficial]. It solves the remapping problem by representing the interaction between object-space (OS) clusters and image-space processors as a hypergraph, minimizing communication volume and load imbalance in a single partitioning phase [S1, unofficial]. Unlike standard models that may require separate phases or heuristics for processor assignment, IIP integrates processor assignment directly into the partitioning constraints using special vertices [S1, unofficial]. It builds on [Hypergraph Partitioning Remapping Model](23463-hypergraph-partitioning-remapping-model.md).

## How it works
**Inputs:**
*   $V$: Set of vertices representing data clusters in object-space [S1, unofficial].
*   $N$: Set of nets representing interactions between clusters [S1, unofficial].
*   $K$: Number of processors [S1, unofficial].
*   $W_v$: Weight of vertex $v \in V$ representing computational cost or data size [S1, unofficial].
*   Initial cluster-processor mapping: A function indicating which processor initially holds each cluster [S1, unofficial].

**Outputs:**
*   Partition $\Pi$: A mapping of vertices to parts (processors) [S1, unofficial].
*   Cluster mapping $M_C$: A function mapping each cluster to its target processor [S1, unofficial].
*   Communication pattern: Derived from $M_C$ [S1, unofficial].

**Data Structures:**
*   Hypergraph $H' = (V', N')$:
    *   $V'$: Vertex set. Contains original vertices $V$ and $K$ special vertices $P = \{p_1, p_2, \dots, p_K\}$ [S1, unofficial].
    *   $N'$: Net set. Contains original nets $N$ and new "pin" nets connecting special vertices to original nets [S1, unofficial].
    *   Weights: Original vertices have weight $W_v$. Special vertices $p_i$ have weight 0 [S1, unofficial].
    *   Pins: A pin exists between special vertex $p_i$ and net $n_j$ if the cluster represented by $n_j$ initially resides in the memory of processor $P_i$ [S1, unofficial].

**Steps:**

1.  **Construct Hypergraph $H'$:**
    *   Initialize $V' = V \cup P$, where $P$ is the set of $K$ special vertices [S1, unofficial].
    *   Initialize $N' = N$ [S1, unofficial].
    *   For each net $n_j \in N$ and each special vertex $p_i \in P$:
        *   If the cluster represented by $n_j$ is initially located on processor $P_i$ (based on initial cluster-processor mapping), add a pin between $p_i$ and $n_j$ [S1, unofficial].

2.  **Apply Constraints:**
    *   Add a constraint that each special vertex $p_i$ must be assigned to exactly one part (processor) [S1, unofficial].

3.  **Coarsening Phase:**
    *   Perform hypergraph coarsening with modifications:
        *   Prevent matching two special vertices together [S1, unofficial].
        *   Allow a special vertex to be grouped with ordinary vertices into a supernode [S1, unofficial].
        *   If a supernode contains a special vertex, the supernode inherits the special vertex status [S1, unofficial].

4.  **Initial Partitioning Phase:**
    *   Assign each special vertex $p_i$ to a distinct part (processor) $S_i$ [S1, unofficial].
    *   Lock these special vertices in their assigned parts [S1, unofficial]. They cannot move during subsequent uncoarsening and refinement phases [S1, unofficial].

5.  **Uncoarsening and Refinement:**
    *   Uncoarsen the hypergraph back to its original size [S1, unofficial].
    *   Perform refinement to minimize cut size and balance load, respecting the locked positions of special vertices [S1, unofficial].

6.  **Calculate Cluster Mapping $M_C$:**
    *   After partitioning, determine the mapping of clusters to processors using Equation 5.2 [S1, unofficial]:
        $$M_C(S_k) = P_i \iff p_i \in S_k$$
        Where $S_k$ is a part (set of vertices), $p_i$ is the special vertex assigned to $S_k$, and $P_i$ is the corresponding processor [S1, unofficial]. Essentially, a cluster is mapped to the processor corresponding to the special vertex in the same partition [S1, unofficial].

7.  **Generate Mappings:**
    *   Use $M_C$ to determine the final screen-processor and data-processor mappings [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def one_phase_hypergraph_partitioning(vertices, nets, initial_ownership, num_processors):
    """
    vertices: List of cluster objects with weight and initial_owner_id
    nets: List of net objects connecting clusters
    initial_ownership: Dict mapping cluster_id to processor_id
    num_processors: K, integer
    Returns: cluster_to_processor (cluster_id -> processor_id)
    """
    # Step 1: Construct Hypergraph H'
    special_vertices = [f"p_{i}" for i in range(num_processors)]
    all_vertices = vertices + special_vertices
    
    pin_nets = []
    for net in nets:
        cluster_id = net.representative_cluster_id
        owner_id = initial_ownership.get(cluster_id)
        if owner_id is not None and 0 <= owner_id < num_processors:
            pin_nets.append({'type': 'pin', 'special': special_vertices[owner_id], 'net': net})
    all_nets = nets + pin_nets

    # Step 2: Constraint & Step 3: Coarsening
    # Prevent matching two special vertices. Allow grouping with ordinary vertices.
    # Supernode inherits special status. Sources do not give exact coarsening algorithm [G]
    coarse_graph = coarsen(all_vertices, all_nets, special_vertices)

    # Step 4: Initial Partitioning
    # Assign each special vertex to a distinct part and lock it.
    # Uses recursive bisection as per PaToLL modification [S1, unofficial]
    partition = recursive_bisection(coarse_graph, special_vertices, num_processors)

    # Step 5: Uncoarsening and Refinement
    # Uncoarsen back to original size, refine while respecting locked special vertices
    refined_partition = uncoarsen_refine(partition, coarse_graph, all_vertices, all_nets, special_vertices)

    # Step 6: Calculate Cluster Mapping M_C
    # Equation 5.2: M_C(S_k) = P_i <=> p_i in S_k [S1, unofficial]
    cluster_to_processor = {}
    part_to_special = {}
    for v in refined_partition.vertices:
        if v in special_vertices:
            part_id = refined_partition.get_part(v)
            part_to_special[part_id] = int(v.split('_')[1])
    for c in vertices:
        part_id = refined_partition.get_part(c)
        cluster_to_processor[c.id] = part_to_special.get(part_id, 0)

    return cluster_to_processor

def coarsen(vertices, nets, special_vertices):
    # Standard greedy coarsening [G], skipping matches between two special vertices
    coarse_vertices = list(vertices)
    coarse_nets = list(nets)
    while len(coarse_vertices) > 2 * len(special_vertices):
        matched = set()
        for i, v1 in enumerate(coarse_vertices):
            if v1 in special_vertices or v1 in matched: continue
            best_match = None
            best_weight = -1
            for j, v2 in enumerate(coarse_vertices):
                if j <= i or v2 in special_vertices or v2 in matched: continue
                weight = compute_overlap(v1, v2, coarse_nets)
                if weight > best_weight:
                    best_weight = weight
                    best_match = v2
            if best_match:
                merged = merge_vertices(v1, best_match, coarse_nets)
                coarse_vertices[i] = merged
                coarse_vertices[j] = None
                matched.add(v1)
                matched.add(best_match)
        coarse_vertices = [v for v in coarse_vertices if v is not None]
    return {'vertices': coarse_vertices, 'nets': coarse_nets}

def recursive_bisection(graph, special_vertices, num_processors):
    # Recursive bisection partitioner [S1, unofficial]
    # Locks special vertices to distinct parts initially
    parts = {v: i for i, v in enumerate(special_vertices)}
    for v in graph.vertices:
        if v not in parts:
            parts[v] = 0
    # Simple balanced bisection respecting locked parts [G]
    while len(set(parts.values())) < num_processors:
        current_parts = list(set(parts.values()))
        for p in current_parts:
            if len(current_parts) >= num_processors: break
            members = [v for v, part in parts.items() if part == p]
            if len(members) > 1:
                mid = len(members) // 2
                new_part = len(current_parts)
                for v in members[mid:]:
                    parts[v] = new_part
    return {'vertices': graph.vertices, 'parts': parts}

def uncoarsen_refine(partition, coarse_graph, original_vertices, original_nets, special_vertices):
    # Uncoarsen by expanding merged vertices back to originals
    # Refine to minimize cut size and balance load [S1, unofficial]
    refined_parts = dict(partition.parts)
    for v in original_vertices:
        if v not in refined_parts:
            refined_parts[v] = 0
    # Simple local refinement [G]
    for _ in range(3):
        for v in original_vertices:
            if v in special_vertices: continue
            current_part = refined_parts[v]
            best_part = current_part
            best_cost = compute_cut_cost(v, current_part, refined_parts, original_nets)
            for p in set(refined_parts.values()):
                if p == current_part: continue
                cost = compute_cut_cost(v, p, refined_parts, original_nets)
                if cost < best_cost:
                    best_cost = cost
                    best_part = p
            refined_parts[v] = best_part
    return {'vertices': original_vertices, 'parts': refined_parts}

def compute_overlap(v1, v2, nets):
    return sum(1 for n in nets if v1 in n.vertices and v2 in n.vertices)

def merge_vertices(v1, v2, nets):
    return {'id': f"{v1.id}_{v2.id}", 'vertices': [v1, v2], 'weight': v1.weight + v2.weight}

def compute_cut_cost(vertex, target_part, parts, nets):
    cost = 0
    for n in nets:
        if vertex in n.vertices:
            neighbors_in_part = [v for v in n.vertices if v in parts and parts[v] == target_part]
            if len(neighbors_in_part) < len(n.vertices):
                cost += 1
    return cost
```

**Parameters:**
*   $K$ (Number of processors): Tested values {4, 8, 12, 16, 20, 24} [S1, unofficial].
*   Image Sizes: Tested values 400x400, 800x800, 1200x1200 [S1, unofficial].

**Pitfalls:**
*   The hypergraph partitioning phase is run sequentially by each processor, which limits speedup and can result in poor efficiency for very small image sizes where the sequential time $T_{seq}$ approaches the parallel time $T_{par}$ [S1, unofficial].
*   Initial data distribution affects the topology of the hypergraph and thus the partitioning quality and communication cost [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The partitioning phase runs sequentially, creating a bottleneck that reduces efficiency for small image sizes [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** At 24 processors, IIP performs approximately 30% less communication than Jagged Partitioning (JP) [S1, unofficial]. On average, IIP produces 10% less communication overhead at comparable load imbalance values for small-scale datasets [S1, unofficial]. IIP incurs slightly less preprocessing overhead than JP [S1, unofficial].
*   **Strengths:** Minimizes communication volume effectively, especially as processor count increases. Provides a single-phase solution for both screen and data mapping [S1, unofficial].
*   **Limitations:** Sequential partitioning step limits scalability. Performance degrades for small image sizes [S1, unofficial].
*   **When to use:** Large image and data sizes where communication minimization is critical [S1, unofficial].
*   **When not to use:** Very small image sizes where sequential overhead dominates, or when strict real-time constraints prevent sequential partitioning [S1, unofficial].

## Background
The One-Phase Hypergraph Partitioning model was proposed as a solution to the remapping problem in image-space parallel volume rendering [S1, unofficial]. It was developed to address the limitations of previous models like Jagged Partitioning (JP) by reducing communication volume and preprocessing overhead [S1, unofficial]. The model uses a modified version of the PaToLL hypergraph partitioning tool, employing recursive bisection due to the lack of a K-way tool at the time [S1, unofficial]. It represents the interaction between object-space and image-space as a hypergraph, with special vertices representing processors [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
