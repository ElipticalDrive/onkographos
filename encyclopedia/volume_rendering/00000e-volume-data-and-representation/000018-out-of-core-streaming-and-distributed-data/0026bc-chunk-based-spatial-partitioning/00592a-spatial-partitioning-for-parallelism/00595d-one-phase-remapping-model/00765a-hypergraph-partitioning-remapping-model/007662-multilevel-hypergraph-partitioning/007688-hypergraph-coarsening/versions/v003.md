# Hypergraph Coarsening

Also called: Coarsening Clustering

## Overview
Hypergraph coarsening is the reduction phase of multilevel hypergraph partitioning, where vertices are clustered into multinodes to create a smaller, structurally similar hypergraph [S1, unofficial]. It differs from graph coarsening and the [Kernighan-Lin Heuristic](23962-kernighan-lin-heuristic.md) by handling hyperedges that connect arbitrary numbers of vertices, preserving complex multi-way dependencies [G]. It serves as the first step in the multilevel paradigm, reducing problem size to enable efficient initial partitioning before uncoarsening [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A hypergraph $H = (V, E)$, where $V$ is the set of vertices and $E$ is the set of hyperedges [S1, unofficial].
*   **Output:** A coarser hypergraph $H' = (V', E')$ with $|V'| < |V|$ [S1, unofficial].

**Data Structures:**
*   **Adjacency Lists:** Each vertex stores a list of incident hyperedges; each hyperedge stores a list of incident vertices [G].
*   **Matched Flags:** A boolean array or set tracking whether each vertex has been assigned to a multinode [G].
*   **Exact Layouts and Bit Packing:** Not given in the sources.

**Steps:**
1.  **Initialize:** Mark all vertices in $V$ as unmatched [S1, unofficial].
2.  **Cluster Vertices:** Select a clustering strategy to group vertices into multinodes [S1, unofficial].
    *   *Matching-based:* Visit vertices in a random or predetermined order [S1, unofficial]. Group each vertex with an unmatched neighbor, marking both as matched [S1, unofficial].
    *   *Agglomerative:* Allow more than two vertices to form a single multinode, and allow a single vertex to join an existing multinode [S1, unofficial].
3.  **Construct Coarser Hypergraph:** Map each multinode to a single vertex in $V'$ [S1, unofficial]. For each original hyperedge $e \in E$, create a new hyperedge $e' \in E'$ connecting the multinodes that contain at least one vertex from $e$ [G].
4.  **Repeat:** Use $H'$ as input for the next coarsening level [S1, unofficial].

**Formulas:**
*   Let $M: V \to V'$ be the mapping from original vertices to multinodes [G].
*   $V' = \{s_1, s_2, \dots, s_k\}$ where each $s_i \subseteq V$ [G].
*   $E' = \{e' \mid e' = \{M(v) \mid v \in e\}, e \in E\}$ [G].

**Parameters:**
*   **Clustering Metric:** Not given in the sources. The literature mentions several metrics for determining vertex visit order and identifying highly interacting vertices [S1, unofficial].
*   **Order:** Random or predetermined [S1, unofficial].
*   **Typical Values:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   Each level produces fewer vertices and an increase in vertex degrees [S1, unofficial].
*   Handling of isolated or unmatched vertices at the end of a pass is implementation-dependent [G].
*   Precision and boundary conditions for hyperedge contraction are not specified in the sources [G].

## Subtopics

### [RM-MeTiS Coarsening](23606-rm-metis-coarsening.md)
RM-MeTiS Coarsening is a graph coarsening strategy for object-space decomposition that maintains a mapping constraint by distinguishing between 't-nodes' (texture/data nodes) and 'p-nodes' (processor nodes), ensuring each supernode contains at most one p-node. It builds on [Hypergraph Coarsening](23490-hypergraph-coarsening.md) by enforcing a specific structural invariant during the clustering process, which facilitates subsequent parallel partitioning where data and processing units are explicitly tracked. Choose it when object-space decomposition requires explicit tracking of texture and processor nodes.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Each level reduces the number of vertices while increasing vertex degrees, enabling partitioning of larger problems [S1, unofficial].
*   **Strengths:** Preserves multi-way connectivity through hyperedges; reduces computational cost for subsequent partitioning steps [G].
*   **Limitations:** Quality depends on clustering metrics and vertex visit order; choice of strategy affects partition quality [G].
*   **When to Use:** When reducing problem size for multilevel partitioning while preserving multi-way dependencies [G].
*   **When Not to Use:** When strict two-way graph partitioning suffices or when hardware-specific performance tuning is required [G].

## Background
Hypergraph coarsening is a fundamental technique in multilevel partitioning algorithms [G]. It was developed to handle the complexity of hypergraphs in parallel computing contexts [G]. The method originates from hypergraph-partitioning based remapping models for image-space parallel volume rendering [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
