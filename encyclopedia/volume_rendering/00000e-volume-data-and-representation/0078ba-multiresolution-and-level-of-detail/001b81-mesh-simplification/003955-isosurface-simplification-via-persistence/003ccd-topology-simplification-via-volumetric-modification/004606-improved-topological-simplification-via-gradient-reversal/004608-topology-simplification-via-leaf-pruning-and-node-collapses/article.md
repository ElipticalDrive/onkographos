# Topology Simplification via Leaf Pruning and Node Collapses

Also called: Carr et al. simplification

## Overview
This method suppresses insignificant topological features in scalar data by removing or cancelling pairs of critical points based on a specified measure [S1]. It operates by simplifying the contour tree through two fundamental operations: leaf pruning and node collapses [S1]. Unlike its sibling [Topology Simplification via Branch Decomposition](11673-topology-simplification-via-branch-decomposition.md), which focuses on hierarchical storage of simplification hierarchies, this approach defines the explicit geometric operations for modifying the tree structure and the underlying data [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A contour tree representing the scalar field, where nodes are critical points (minima, maxima, saddles) and arcs connect them [S1]. A priority measure (hypervolume, volume, or persistence) [S1].
*   **Output:** A simplified contour tree and, optionally, a modified scalar field where regions corresponding to pruned arcs are "flattened" [S1].

**Data Structures:**
The contour tree is represented as a graph where nodes store their type and scalar value, and arcs store connectivity [S1].

**Steps:**
1.  **Compute Priority:** Calculate the priority measure for all candidate arcs and nodes [S1]. The measure can be hypervolume (the integral of the scalar field over the enclosed volume), volume, or persistence [S1].
2.  **Select Operation:** Identify the feature with the lowest priority (least significant) [S1].
3.  **Execute Node Collapse (Priority):** If the selected feature involves a degree-two vertex, perform a node collapse [S1]. This removes the degree-two vertex and merges its incident arcs [S1]. This operation does not affect the extracted contours or the values in the dataset [S1].
4.  **Execute Leaf Pruning:** If the selected feature is a leaf, perform leaf pruning [S1]. Remove the leaf node and the incident arc from the contour tree [S1].
    *   **Pitfall:** Deleting an arc discards the corresponding contours from further consideration, as contours are extracted from seeds stored in the tree [S1].
5.  **Modify Data (Optional):** For visualization methods other than isosurface extraction, modify the scalar field to match the simplified topology [S1]. Assign the scalar value of the saddle to all points corresponding to the pruned arc ("flattening") [S1].
6.  **Repeat:** Update the tree structure and re-evaluate priorities until the desired simplification level is reached [S1].

**Ordering Constraint:**
Node collapses must be performed with priority over leaf pruning to maintain structural integrity and minimize error [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq

def simplify_contour_tree(nodes, arcs, scalar_field, priority_measure, target_complexity):
    """
    Simplifies a contour tree using leaf pruning and node collapses.
    
    Args:
        nodes: dict of node_id -> {'type': str, 'value': float, 'degree': int, 'neighbors': [id, ...]}
        arcs: dict of arc_id -> {'nodes': [u, v], 'saddle': int, 'points': [voxel_ids]}
        scalar_field: dict of voxel_id -> float
        priority_measure: callable returning float for an arc or node dict
        target_complexity: int threshold for (len(nodes) + len(arcs))
        
    Returns:
        Simplified nodes, arcs, and scalar_field dicts.
    """
    # Initialize priority queue with all arcs and degree-two nodes
    # Tie-breaker (0 for node, 1 for arc) enforces node collapse priority
    pq = []
    for arc_id, arc in arcs.items():
        heapq.heappush(pq, (priority_measure(arc), 1, 'arc', arc_id))
    for node_id, node in nodes.items():
        if node['degree'] == 2:
            heapq.heappush(pq, (priority_measure(node), 0, 'node', node_id))

    while len(nodes) + len(arcs) > target_complexity and pq:
        priority, _, kind, fid = heapq.heappop(pq)
        
        # Skip if already removed
        if kind == 'arc' and fid not in arcs: continue
        if kind == 'node' and fid not in nodes: continue

        if kind == 'node':
            # Node collapse: remove degree-two vertex and merge incident arcs
            neighbors = nodes[fid]['neighbors']
            if len(neighbors) == 2:
                n1, n2 = neighbors
                # Merge arcs: create new arc between neighbors
                arcs[fid] = {'nodes': [n1, n2], 'saddle': nodes[n1]['value'], 'points': []}
                nodes[n1]['neighbors'].append(n2)
                nodes[n2]['neighbors'].append(n1)
                nodes[n1]['degree'] += 1
                nodes[n2]['degree'] += 1
                del nodes[fid]
            continue

        if kind == 'arc':
            # Leaf pruning: remove leaf and incident arc
            arc = arcs[fid]
            # Identify leaf (the neighbor that is not the saddle)
            leaf = arc['nodes'][0] if arc['nodes'][0] != arc['saddle'] else arc['nodes'][1]
            saddle_val = nodes[arc['saddle']]['value']
            
            del arcs[fid]
            del nodes[leaf]
            
            # Update neighbor degrees after removal
            for nid in nodes:
                if leaf in nodes[nid]['neighbors']:
                    nodes[nid]['neighbors'].remove(leaf)
                    nodes[nid]['degree'] -= 1

            # Flatten region: assign saddle value to pruned arc points
            for voxel in arc['points']:
                scalar_field[voxel] = saddle_val

    return nodes, arcs, scalar_field
```

## Subtopics

### [Simple Point Detection via Euler Characteristic](20385-simple-point-detection-via-euler-characteristic.md)
Determines if a boundary voxel can be safely deleted by verifying the preservation of the global Euler characteristic. It uses a local topological invariant rather than a critical point measure, distinguishing it from persistence-based methods like the current article.

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Strengths:** Provides explicit control over topological features by removing insignificant critical points [S1]. Node collapses preserve the extracted contours and dataset values, while leaf pruning allows for significant simplification of the tree structure [S1].
*   **Limitations:** Leaf pruning discards contours associated with the pruned arcs, which may be undesirable for isosurface extraction if those contours are significant [S1]. The method relies on a priority measure, and the choice of measure (hypervolume, volume, persistence) can impact the visual result [S1].
*   **When to use:** When the goal is to remove noise-induced topological features while preserving the overall shape and significant structures, especially when using visualization methods other than strict isosurface extraction where data flattening is acceptable [S1].

## Background
This method is based on the work of Carr et al. [34], who introduced leaf pruning and node collapses as basic operations for simplifying contour trees [S1]. It builds upon earlier topology simplification methods by Takahashi et al. [29] and Pascucci et al. [35] [S1]. The approach is widely used in volume rendering and scientific visualization to handle noise and reduce complexity in scalar data [S1].

## Sources
[S1] Topology-Controlled Volume Rendering, https://doi.org/10.1109/tvcg.2007.47, fetched 2026-10-27
