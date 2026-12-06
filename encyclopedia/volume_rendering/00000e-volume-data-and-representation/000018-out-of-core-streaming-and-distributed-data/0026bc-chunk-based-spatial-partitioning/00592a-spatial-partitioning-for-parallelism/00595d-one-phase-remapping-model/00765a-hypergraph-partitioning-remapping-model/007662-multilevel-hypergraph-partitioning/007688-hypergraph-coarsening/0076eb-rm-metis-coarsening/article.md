# RM-MeTiS Coarsening

Also called: Heavy Edge Matching (HEM) with mapping constraint, RM-MeTiS

## Overview
RM-MeTiS Coarsening is a graph coarsening strategy for object-space decomposition that maintains a mapping constraint by distinguishing between 't-nodes' (texture/data nodes) and 'p-nodes' (processor nodes), ensuring each supernode contains at most one p-node [S1, unofficial]. It builds on [Hypergraph Coarsening](23490-hypergraph-coarsening.md) by enforcing a specific structural invariant during the clustering process, which facilitates subsequent parallel partitioning where data and processing units are explicitly tracked [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A coarse graph $Q_i$ at level $i$, containing nodes classified as either t-nodes or p-nodes, each with an associated weight, and weighted edges [S1, unofficial].
*   **Output:** A coarser graph $Q_{i+1}$ where vertices of $Q_i$ are merged into supernodes, preserving the mapping constraint [S1, unofficial].

**Data Structures**
*   **Node State:** Each node $n$ in $Q_i$ maintains a flag indicating its type (`t-node` or `p-node`) and a boolean flag indicating if it has been matched [S1, unofficial].
*   **Supernode Properties:** Each supernode tracks its type (`t-supernode` or `p-supernode`), a scalar weight, and a dictionary mapping neighbor IDs to summed edge weights [S1, unofficial].

**Numbered Steps**
1.  **Initialization:** For each node $n$ in the current graph $Q_i$, initialize a flag to identify it as a t-node or p-node, and mark all nodes as unmatched [S1, unofficial].
2.  **Random Ordering:** Generate a random permutation of the nodes in $Q_i$ to determine the visitation order for matching [S1, unofficial].
3.  **Iterate Nodes:** Visit each node $n_i$ in the random order [S1, unofficial].
4.  **Check Match Status:** If $n_i$ is already matched, skip to the next node [S1, unofficial].
5.  **Select Partner:** If $n_i$ is unmatched, identify its unmatched adjacent nodes and select an adjacent node $n_j$ using the **Heavy Edge Matching (HEM)** criterion: maximize the weight of the edge between $n_i$ and $n_j$ [S1, unofficial].
6.  **Handle Unmatched Nodes:** If no unmatched adjacent node exists, $n_i$ remains unmatched for this pass [S1, unofficial].
7.  **Merge:** If a partner $n_j$ is found, merge the pair $\{n_i, n_j\}$ into a new supernode in $Q_{i+1}$ [S1, unofficial].
8.  **Determine Supernode Type:** If both $n_i$ and $n_j$ are t-nodes, the resulting supernode is a **t-supernode**; if one is a t-node and the other is a p-node, the resulting supernode is a **p-supernode** [S1, unofficial].
9.  **Enforce Matching Constraint:** During the selection of $n_j$ for $n_i$, ensure that the match respects the invariant: two unmatched supernodes are considered for matching only if at least one is a t-supernode, which prevents p-nodes from matching with other p-nodes [S1, unofficial].
10. **Update Invariants:** A t-supernode contains only t-nodes, while a p-supernode contains only t-nodes except for exactly one p-node [S1, unofficial]. Ensure that at each coarsening level $i$, there exist exactly $p$ p-supernodes (where $p$ is the number of processors) [S1, unofficial].
11. **Aggregate Properties:** Set the weight of the new supernode to the sum of the weights of its constituent nodes, and set the edge set of the new supernode to the weighted union of the edge sets of its constituent nodes [S1, unofficial].
12. **Repeat:** Continue the process until the graph reduces below a threshold value [S1, unofficial].

**Formulas**
*   Supernode weight: $w(S) = \sum_{n \in S} w(n)$, where $S$ is the set of constituent nodes and $w(n)$ is the weight of node $n$ [S1, unofficial].
*   Supernode edges: $E(S) = \bigcup_{n \in S} E(n)$, where parallel edges between the same neighbor are summed into a single weighted edge [S1, unofficial].

**Parameters**
*   **Matching Criterion:** Heavy Edge Matching (HEM) [S1, unofficial].
*   **Randomization:** Nodes are visited in a random order [S1, unofficial].
*   **Threshold:** Coarsening stops when the graph reduces below a threshold value [S1, unofficial]. Not given in the sources.

**Edge Cases and Pitfalls**
*   **Unmatched Nodes:** If a node has no unmatched adjacent nodes, it remains unmatched and must be handled as a singleton supernode to ensure all original nodes are represented in the coarser graph [S1, unofficial].
*   **p-node Constraint:** The invariant that exactly $p$ p-supernodes exist at each level must be maintained; if the initial graph does not have exactly $p$ p-nodes, or if matching logic fails to preserve this, the partitioning phase may fail [S1, unofficial].
*   **Precision:** Edge weights are summed during aggregation; ensure floating-point precision is sufficient if weights are small or numerous [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rmmetis_coarsening(nodes):
    """
    Coarsens graph Q_i into Q_{i+1} using RM-MeTiS strategy.
    nodes: list of dicts with fields:
        - id: unique identifier
        - weight: float
        - type: 't' or 'p'
        - edges: list of (neighbor_id, edge_weight)
        - matched: bool (initially False)
    """
    # 1. Randomize visitation order [G]
    for i in range(len(nodes) - 1, 0, -1):
        j = i  # Placeholder for random integer in [0, i] [G]
        nodes[i], nodes[j] = nodes[j], nodes[i]
        
    supernodes = []
    
    for node_i in nodes:
        if node_i['matched']:
            continue
            
        # 2. Find unmatched adjacent nodes
        candidates = []
        for neighbor_id, edge_weight in node_i['edges']:
            neighbor = None
            for n in nodes:
                if n['id'] == neighbor_id:
                    neighbor = n
                    break
            if neighbor and not neighbor['matched']:
                candidates.append((neighbor, edge_weight))
                
        if not candidates:
            continue
            
        # 3. Heavy Edge Matching: select max weight
        candidates.sort(key=lambda x: x[1], reverse=True)
        node_j, max_weight = candidates[0]
        
        # 4. Enforce mapping constraint: at least one must be a t-node
        if node_i['type'] == 'p' and node_j['type'] == 'p':
            continue
            
        # 5. Merge
        node_i['matched'] = True
        node_j['matched'] = True
        
        # 6. Determine type
        new_type = 'p' if (node_i['type'] == 'p' or node_j['type'] == 'p') else 't'
        
        # 7. Aggregate properties
        new_weight = node_i['weight'] + node_j['weight']
        edge_map = {}
        for nid, ew in node_i['edges']:
            edge_map[nid] = edge_map.get(nid, 0) + ew
        for nid, ew in node_j['edges']:
            edge_map[nid] = edge_map.get(nid, 0) + ew
            
        supernode = {
            'id': len(supernodes),
            'type': new_type,
            'weight': new_weight,
            'edges': edge_map,
            'constituents': [node_i['id'], node_j['id']]
        }
        supernodes.append(supernode)
        
    # 8. Handle unmatched nodes as singleton supernodes
    for node in nodes:
        if not node['matched']:
            supernodes.append({
                'id': len(supernodes),
                'type': node['type'],
                'weight': node['weight'],
                'edges': {nid: ew for nid, ew in node['edges']},
                'constituents': [node['id']]
            })
            
    return supernodes
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Typically, randomized matching is linear in the number of edges, $O(|E|)$ [G].
*   **Memory Complexity:** Not given in the sources. Requires storage for node flags, matched status, and supernode aggregation [G].
*   **Strengths:** Maintains the mapping constraint explicitly during coarsening, which simplifies the subsequent partitioning phase by ensuring data and processor nodes are correctly grouped [S1, unofficial].
*   **Limitations:** The constraint may limit the effectiveness of coarsening if p-nodes are sparse or if the graph structure does not allow for optimal matching under the constraint [S1, unofficial].
*   **When to use:** When performing object-space decomposition for parallel volume rendering where data (t-nodes) and processors (p-nodes) must be explicitly mapped and balanced [S1, unofficial].

## Background
RM-MeTiS was introduced in the context of parallel direct volume rendering of unstructured grids based on object-space decomposition [S1, unofficial]. It extends the MeTiS multilevel partitioning framework by incorporating a randomized heavy edge matching scheme that respects the mapping constraint between texture/data nodes and processor nodes [S1, unofficial].

## Sources
[S1] Parallel direct volume rendering of unstructured grids based on object-space decomposition, http://hdl.handle.net/11693/17897, fetched 2026-10-26 (unofficial)
