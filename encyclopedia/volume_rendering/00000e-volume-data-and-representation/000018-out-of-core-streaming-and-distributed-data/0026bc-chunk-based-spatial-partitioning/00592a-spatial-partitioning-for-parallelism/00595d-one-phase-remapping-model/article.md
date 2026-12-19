# One-Phase Remapping Model

Also called: OS Decomposition Remapping, Remapping Graph Partitioning

## Overview
The One-Phase Remapping Model is a parallel volume rendering technique that solves the remapping problem in Object-Space (OS) decomposition by constructing a single augmented graph (the remapping graph) and performing a single K-way partition, rather than separating partitioning and assignment into two phases [S1, unofficial]. It assigns computational tasks to processors to minimize migration costs while maintaining load balance [S1, unofficial]. Unlike two-phase approaches (such as Jagged Partitioning or Two-Phase Hypergraph Partitioning), which restrict the solution space by fixing screen regions before mapping them to processors, the one-phase model integrates the current cell-to-processor mapping directly into the graph structure, allowing for a globally optimal remapping in a single step [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:**
    *   Computational graph $Q = (\mathcal{N}_t, \mathcal{E}, w)$ representing the visualization instance, where $\mathcal{N}_t$ are task nodes and $\mathcal{E}$ are task-to-task edges [S1, unofficial].
    *   Current cell-to-processor mapping $\mathcal{M}$, where $\mathcal{M}(n_i) = k$ indicates task $n_i$ resides on processor $P_k$ [S1, unofficial].
    *   Cell-migration cost function $\mathcal{T}$, where $\mathcal{T}(n_i)$ is the cost to move task $n_i$ [S1, unofficial].
    *   Number of processors $K$ [S1, unofficial].
*   **Output:**
    *   New remapping $\mathcal{M}'$, assigning each task node to a processor [S1, unofficial].

**Data Structures:**
The core data structure is the **Remapping Graph** $Q' = (\mathcal{N}, \hat{\mathcal{E}}, \bar{w})$ [S1, unofficial].
*   **Node Set $\mathcal{N}$:** The union of task nodes $\mathcal{N}_t$ and processor nodes $\mathcal{N}_p$ [S1, unofficial].
    *   $\mathcal{N}_t$: Original task nodes from $Q$ [S1, unofficial].
    *   $\mathcal{N}_p = \{p_1, p_2, \dots, p_K\}$: One node per processor [S1, unofficial].
*   **Edge Set $\hat{\mathcal{E}}$:** The union of task-to-task edges $\hat{\mathcal{E}}_{tt}$ and processor-to-task edges $\hat{\mathcal{E}}_{pt}$ [S1, unofficial].
    *   $\hat{\mathcal{E}}_{tt} = \mathcal{E}$: Original edges between tasks [S1, unofficial].
    *   $\hat{\mathcal{E}}_{pt} = \{(n_i, p_k) : n_i \in \mathcal{N}_t, p_k \in \mathcal{N}_p \text{ and } \mathcal{M}(n_i) = k\}$: Edges connecting a task to its currently assigned processor [S1, unofficial].
*   **Weights:**
    *   Node weights $\bar{w}$: $\bar{w}(n_i) = w(n_i)$ for tasks; $\bar{w}(p_k) = 0$ for processors [S1, unofficial].
    *   Edge weights $\tilde{w}$: $\tilde{w}(n_i, n_j) = w(n_i, n_j)$ for $\hat{\mathcal{E}}_{tt}$; $\tilde{w}(n_i, p_k) = \mathcal{T}(n_i)$ for $\hat{\mathcal{E}}_{pt}$ [S1, unofficial].

**Steps:**
1.  **Construct the Remapping Graph:**
    *   Initialize $\mathcal{N} = \mathcal{N}_t \cup \mathcal{N}_p$ [S1, unofficial].
    *   Initialize $\hat{\mathcal{E}} = \hat{\mathcal{E}}_{tt} \cup \hat{\mathcal{E}}_{pt}$ [S1, unofficial].
    *   For each task $n_i \in \mathcal{N}_t$, if $\mathcal{M}(n_i) = k$, add edge $(n_i, p_k)$ to $\hat{\mathcal{E}}_{pt}$ with weight $\mathcal{T}(n_i)$ [S1, unofficial].
    *   Assign weights as defined above [S1, unofficial].
2.  **Solve K-way Partitioning:**
    *   Partition $Q'$ into $K$ parts $\Pi = \{V_1, V_2, \dots, V_K\}$ [S1, unofficial].
    *   **Constraint:** Each part $V_k$ must contain exactly one processor node $p_k$ ($|V_k \cap \mathcal{N}_p| = 1$) [S1, unofficial].
    *   **Objective:** Minimize the cutsize (sum of weights of edges crossing between parts) while maintaining load balance (sum of node weights in each part $\approx$ total weight / $K$) [S1, unofficial].
3.  **Induce Remapping:**
    *   For each task node $n_i$, determine which part $V_k$ contains both $n_i$ and a processor node $p_k$ [S1, unofficial].
    *   Assign $\mathcal{M}'(n_i) = k$ [S1, unofficial].

**Formulas:**
*   **Node Set:** $\mathcal{N} = \mathcal{N}_t \cup \mathcal{N}_p$ [S1, unofficial].
*   **Edge Set:** $\hat{\mathcal{E}} = \hat{\mathcal{E}}_{tt} \cup \hat{\mathcal{E}}_{pt}$ where $\hat{\mathcal{E}}_{tt} = \mathcal{E}$ and $\hat{\mathcal{E}}_{pt} = \{(n_i, p_k) : n_i \in \mathcal{N}_t, p_k \in \mathcal{N}_p \text{ and } \mathcal{M}(n_i) = k\}$ [S1, unofficial].
*   **Node Weights:** $\bar{w}(n_i) = w(n_i)$ for $n_i \in \mathcal{N}_t$, $\bar{w}(p_k) = 0$ for $p_k \in \mathcal{N}_p$ [S1, unofficial].
*   **Edge Weights:** $\tilde{w}(n_i, p_k) = \mathcal{T}(n_i)$ for $(n_i, p_k) \in \hat{\mathcal{E}}_{pt}$, $\tilde{w}(n_i, n_j) = w(n_i, n_j)$ for $(n_i, n_j) \in \hat{\mathcal{E}}_{tt}$ [S1, unofficial].
*   **Mapping Constraint:** $|V_k \cap \mathcal{N}_p| = 1$ for $k = 1, \dots, K$ [S1, unofficial].

**Parameters:**
*   **Cell-Migration Cost $\mathcal{T}(n_i)$:** Constructed by scaling based on communication volume overhead. Specifically, $\mathcal{T}(n_i)$ equals the ratio of the size of the data associated with cell $c_i$ to the size of an individual raysegment information [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The partitioning algorithm must handle the zero-weight processor nodes correctly to ensure they are not merged or split incorrectly [G].
*   **Boundaries:** The method assumes the computational graph $Q$ accurately reflects data dependencies and communication volumes. Inaccurate weights lead to suboptimal remapping [S1, unofficial].
*   **Degenerate Input:** If a processor has no tasks initially, the corresponding $p_k$ node will have no incoming $\hat{\mathcal{E}}_{pt}$ edges. The partitioning algorithm must still assign exactly one $p_k$ to each part, potentially assigning tasks from other processors to it if load balancing requires it [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def one_phase_remapping(computational_graph, current_mapping, num_processors, migration_cost_func):
    """
    computational_graph: dict with keys 'nodes' (list of task IDs), 'edges' (list of (u, v, weight)), 'node_weights' (list of weights w(n_i))
    current_mapping: dict mapping task_id -> processor_id (0 to K-1)
    num_processors: int K
    migration_cost_func: function task_id -> float
    """
    K = num_processors
    N_t = len(computational_graph['nodes'])
    total_nodes = N_t + K
    
    adj = [[] for _ in range(total_nodes)]
    node_weights = [0.0] * total_nodes
    
    # Add task nodes and their original edges
    for i, task_id in enumerate(computational_graph['nodes']):
        node_weights[i] = computational_graph['node_weights'][i]
        
    for u, v, weight in computational_graph['edges']:
        adj[u].append((v, weight))
        adj[v].append((u, weight))
        
    # Add processor nodes and processor-to-task edges
    for proc_id in range(K):
        proc_node_idx = N_t + proc_id
        node_weights[proc_node_idx] = 0.0
        
        for task_idx, task_id in enumerate(computational_graph['nodes']):
            if current_mapping.get(task_id) == proc_id:
                cost = migration_cost_func(task_id)
                adj[task_idx].append((proc_node_idx, cost))
                adj[proc_node_idx].append((task_idx, cost))
                
    # Step 2: Solve K-way Partitioning
    # The sources do not give the exact partitioning algorithm implementation.
    # Standard K-way partitioners (e.g., METIS) support fixed-node constraints 
    # or can be adapted by adding infinite-weight edges between fixed nodes of different parts.
    # Here we assume a solver that respects the constraint: part k must contain node (N_t + k).
    partition = k_way_partition_with_fixed_nodes(adj, node_weights, K, {k: N_t + k for k in range(K)})
    
    # Step 3: Induce Remapping
    new_mapping = {}
    for k in range(K):
        part_nodes = partition[k]
        for node_idx in part_nodes:
            if node_idx < N_t:
                task_id = computational_graph['nodes'][node_idx]
                new_mapping[task_id] = k
                
    return new_mapping

def k_way_partition_with_fixed_nodes(adj, node_weights, num_parts, fixed_nodes):
    # The sources do not give the exact partitioning algorithm implementation.
    # This stub represents a standard K-way graph partitioner with fixed-node constraints.
    # In practice, this calls a library like METIS with partition constraints enabled.
    raise NotImplementedError("Standard K-way partitioner with fixed-node constraints required.")
```

## Subtopics

### Jagged Partitioning
Jagged Partitioning (JP) is a two-phase partitioning model for parallel volume rendering [S2, unofficial]. In Phase 1, it divides the screen into $p$ stripes in one dimension, and then each stripe into $q$ regions in the unused dimension for a $K=pq$ processor decomposition [S2, unofficial]. In Phase 2, it performs bipartite graph matching to map regions to processors to minimize redistribution communication costs [S2, unofficial]. JP regions are necessarily made up of a single connected component, limiting flexibility [S2, unofficial]. JP is inferior to the one-phase hypergraph model because its second phase operates on a restricted solution space from the first phase, resulting in higher communication costs (25% more on average) for similar load balance [S2, unofficial].

### Two-Phase Hypergraph Partitioning Model
The Two-Phase Hypergraph Partitioning Model first performs hypergraph partitioning on the remapping hypergraph to obtain $K$ screen regions (parts) [S2, unofficial]. It then runs a maximum weight bipartite graph matching algorithm on a bipartite graph $B$ (formed by processors and screen regions) to find the optimal region-processor mapping $M_S$ [S2, unofficial]. The final cluster mapping $M_C$ is calculated based on $M_S$ [S2, unofficial]. A key pitfall is that this model may calculate incorrect partitioning cost because it ignores the initial cluster-processor ownership [S2, unofficial]. If a cluster is already on the processor assigned to a screen region, the migration cost is lower than if it were on a different processor, but the two-phase model treats all external nets equally [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by the K-way graph partitioning step. Using Kernighan-Lin (KL) based heuristics, run-times are short, but quality depends on the heuristic [G].
*   **Memory Complexity:** Requires storing the augmented remapping graph, which includes $K$ additional processor nodes and $|\mathcal{N}_t|$ additional processor-to-task edges [G].
*   **Measured Performance:** In experiments comparing Jagged Partitioning and the One-Phase Hypergraph Model, the one-phase model achieved 25% less communication on average at similar load balance values [S2, unofficial].
*   **Strengths:** Reduces the remapping problem to a single K-way partitioning, avoiding the restriction on remapping quality caused by decisions made in a first phase. It minimizes migration costs and load imbalance simultaneously [S1, unofficial].
*   **Limitations:** Requires a graph partitioning algorithm that can handle the specific constraint that each part must contain exactly one processor node. Standard partitioners may not support this directly [G].
*   **When to use:** When remapping overhead is significant and the current task distribution is suboptimal for the new view or data distribution [G].
*   **When not to use:** If the current mapping is already optimal or near-optimal, the overhead of remapping may outweigh the benefits [G].

## Background
The One-Phase Remapping Model was proposed in the context of parallel direct volume rendering (DVR) of unstructured grids based on object-space decomposition [S1, unofficial]. It addresses the limitations of two-phase approaches where partitioning and assignment are solved separately, which can restrict the quality of the remapping [S1, unofficial]. It builds on [Chunk-based spatial partitioning](3862-chunk-based-spatial-partitioning.md) [G]. The model is part of a broader effort to optimize communication in distributed memory architectures for volume rendering [S1, unofficial][S2, unofficial].

## Sources
[S1] Parallel direct volume rendering of unstructured grids based on object-space decomposition, http://hdl.handle.net/11693/17897, fetched 2026-10-26 (unofficial)
[S2] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
