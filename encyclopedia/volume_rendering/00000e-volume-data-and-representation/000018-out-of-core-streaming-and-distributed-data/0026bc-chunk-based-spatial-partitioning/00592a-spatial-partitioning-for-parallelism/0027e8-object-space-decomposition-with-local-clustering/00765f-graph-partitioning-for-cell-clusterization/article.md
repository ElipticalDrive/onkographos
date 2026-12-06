# Graph Partitioning for Cell Clusterization
Also called: Graph Partitioning, METIS Graph Partitioning

## Overview
Graph Partitioning for Cell Clusterization assigns tetrahedral volume cells to processor-specific clusters to balance rendering load and minimize inter-cluster communication [S1, unofficial]. It sets itself apart from heuristic clustering methods by formulating the assignment as a constrained optimization problem solved by the METIS tool [S1, unofficial].

## How it works
**Inputs:**
*   A tetrahedral mesh defined by cells (vertices in the graph) and shared faces (edges in the graph) [S1, unofficial].
*   The number of partitions $P$ (typically between the number of processors $N$ and the total number of cells) [S1, unofficial].
*   Vertex weights $W_v$ representing rendering cost [S1, unofficial].
*   Edge weights $W_e$ representing interaction cost [S1, unofficial].

**Outputs:**
*   A partition $C = \{C_1, C_2, \dots, C_P\}$ of the vertex set $V$, where each $C_i$ is a disjoint, non-empty subset of cells assigned to processor $i$ [S1, unofficial].

**Data Structures:**
*   **Graph $G = (V, E, W_v, W_e)$**: An undirected graph without loops or multiple edges [S1, unofficial].
    *   $V$: Set of tetrahedral cells.
    *   $E$: Set of faces connecting cells; cell $V_i$ connects to $V_j$ if they share a common face [S1, unofficial].
    *   $W_v$: Vertex weights corresponding to cell rendering costs.
    *   $W_e$: Edge weights corresponding to the amount of interaction between cells [S1, unofficial].

**Steps:**
1.  **Construct Graph**: Build $G$ where each node represents a tetrahedral cell and each edge represents a shared face between two cells [S1, unofficial].
2.  **Assign Vertex Weights**: Calculate $W_v$ for each cell based on its rendering cost [S1, unofficial].
3.  **Assign Edge Weights**: Define $W_e$ based on the interaction cost between adjacent cells [S1, unofficial].
4.  **Partition**: Use the METIS graph partitioning tool to divide $V$ into $P$ subsets [S1, unofficial].
5.  **Enforce Constraints**: The partitioning must satisfy:
    *   **Balance**: The sum of vertex weights in each cluster $C_i$ should be approximately equal, ensuring nearly equal rendering costs [S1, unofficial].
    *   **Minimization**: The sum of edge weights $W_e$ connecting nodes in different partitions $C_i$ and $C_j$ should be minimized, reducing total interaction between clusters [S1, unofficial].

**Formula:**
$$C = C_1 \cup C_2 \cup \dots \cup C_P$$
$$\text{Load}(C_i) = \sum_{f \in C_i} \text{Area}(f)$$
where $\text{Load}(C_i)$ is the rendering cost of cluster $C_i$ and $\text{Area}(f)$ is the area of triangular face $f$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def graph_partitioning_cell_clusterization(cells, faces, num_partitions):
    # Step 1: Construct graph G = (V, E, Wv, We)
    # V: set of cell IDs. E: adjacency list mapping cell ID to list of (neighbor_id, edge_weight).
    # Wv: dictionary mapping cell ID to vertex weight.
    adj = {cell.id: [] for cell in cells}
    Wv = {cell.id: 0.0 for cell in cells}
    
    # Step 2 & 3: Assign weights by iterating over faces
    for face in faces:
        u, v = face.cell_u.id, face.cell_v.id
        area = face.area
        # Vertex weight accumulates face areas to approximate rendering cost
        Wv[u] += area
        Wv[v] += area
        # Edge weight represents interaction cost between adjacent cells
        # The specific metric determines this value [S1, unofficial]
        We = 1.0
        adj[u].append((v, We))
        adj[v].append((u, We))
        
    # Step 4: Partition the graph using METIS
    # METIS divides V into P disjoint subsets [S1, unofficial]
    # The exact METIS API call is not specified in the sources.
    # partitions = metis_partition(adj, Wv, num_partitions)
    partitions = [[] for _ in range(num_partitions)]
    
    # Step 5: Enforce constraints
    # Balance: sum(Wv) in each cluster ≈ equal
    # Minimization: sum(We) across different partitions ≈ minimal
    return partitions
```

**Edge Cases and Pitfalls:**
*   **Precision**: The load approximation using face area is an estimation; actual rendering cost may vary based on projection and screen pixel distribution [S1, unofficial].
*   **Boundaries**: The number of clusters $P$ can be chosen between the number of processors $N$ and the number of cells, but must be balanced against communication overhead [S1, unofficial].
*   **Degenerate Input**: The graph must not have loops or multiple edges [S1, unofficial].

## Subtopics

### [Weighting Scheme for Clusterization Graph](23487-weighting-scheme-for-clusterization-graph.md)
Defines vertex and edge weights to balance load and minimize communication, prioritizing geometric stability over cell volume or area metrics.

### [Cutnet Metric](23492-cutnet-metric.md)
A partitioning objective function where the cost is the sum of the weights of external nets.

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: Eliminates the cost of global clustering by allowing processors to work on initially assigned data in parallel [S1, unofficial].
*   **Strengths**: Balances rendering costs and minimizes interaction [S1, unofficial].
*   **Limitations**: Requires pre-computation of graph weights [S1, unofficial].

## Background
Graph partitioning is a technique for assigning tasks to partitions to balance load and minimize interaction, arising in VLSI design, telephone network design, and sparse Gaussian elimination [S1, unofficial]. In volume rendering, it is used to form cell clusters for parallel processing [S1, unofficial]. The method uses the METIS graph partitioning tool [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
