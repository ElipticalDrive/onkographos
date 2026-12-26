# Adaptive Empty Node Aggregation into Bounding Volumes

Also called: Bounding volume merging, Octree empty node clustering

## Overview
This method reduces ray intersection tests in empty space by adaptively clustering empty octree nodes into bounding volumes, allowing rays to skip blank areas faster [S1, unofficial]. It builds on [Empty Space Skipping with Octree](1610-empty-space-skipping-with-octree.md) by replacing individual empty node culling with merged bounding volumes that cover multiple empty cells simultaneously [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: An octree structure where nodes are classified as empty, real, or gray [S1, unofficial].
*   Output: An optimized octree where empty nodes are aggregated into bounding volumes, and leaf nodes store pointers to these volumes or patches [S1, unofficial].

**Data Structures:**
*   **Leaf Nodes:** Store either pointers to patches (for real and gray nodes) or pointers to the bounding volume of the node (for empty nodes) [S1, unofficial].
*   **Constraint:** No pointers to child or parent nodes are stored in leaf nodes [S1, unofficial].
*   **Empty Cells:** Each empty cell contains a pointer to the empty box (bounding volume) that covers it [S1, unofficial].

**Steps:**
1.  **Identify Empty Nodes:** Traverse the octree to identify nodes classified as empty [S1, unofficial].
2.  **Adaptive Aggregation:** Adaptively cluster these empty nodes into bounding volumes using a simple creation method that does not guarantee the minimum number of empty boxes but produces enough to efficiently traverse dynamic scenes [S1, unofficial].
3.  **Update Pointers:** All nodes participating in the bounding volume merging are updated to point to the bounding volume, eliminating redundant storage [S1, unofficial].
4.  **Constant Update:** The bounding volume is constantly updated during the octree merging process [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def aggregate_empty_nodes(octree):
    # Step 1: Identify empty nodes
    empty_nodes = []
    stack = [octree.root]
    while stack:
        node = stack.pop()
        if node.type == "EMPTY":
            empty_nodes.append(node)
        if not node.is_leaf:
            stack.extend(node.children)
    
    # Step 2: Adaptive aggregation into bounding volumes
    # [Comment: The sources do not specify the exact clustering algorithm.
    # A simple creation method groups empty nodes into bounding volumes.]
    bounding_volumes = []
    for node in empty_nodes:
        if not bounding_volumes or not _aabb_contains(bounding_volumes[-1], node):
            new_bv = {"min": node.min, "max": node.max, "nodes": [node]}
            bounding_volumes.append(new_bv)
        else:
            bounding_volumes[-1].nodes.append(node)
            bounding_volumes[-1].min = tuple(min(a, b) for a, b in zip(bounding_volumes[-1].min, node.min))
            bounding_volumes[-1].max = tuple(max(a, b) for a, b in zip(bounding_volumes[-1].max, node.max))
    
    # Step 3: Update pointers
    for bv in bounding_volumes:
        for node in bv.nodes:
            node.pointer = bv
    
    # Step 4: Constant update during merging
    # [Comment: In dynamic scenes, this aggregation loop runs continuously to maintain accuracy]
    return octree

def _aabb_contains(aabb, node):
    return all(a <= n for a, n in zip(aabb["min"], node.min)) and all(m >= n for m, n in zip(aabb["max"], node.max))
```

**Parameters:**
*   **Empty Box Count:** Fewer empty boxes improve traversal speed [S1, unofficial]. The algorithm uses a simple creation method that does not guarantee the minimum number of empty boxes but produces enough to efficiently traverse dynamic scenes [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Dynamic Scenes:** The bounding volume is constantly updated during the octree merging process to maintain accuracy [S1, unofficial].
*   **Precision:** The algorithm relies on simple integer operations for traversal [S1, unofficial].
*   **Degenerate Input:** The simple creation method does not guarantee the minimum number of empty boxes [S1, unofficial].

## Subtopics

### Merged Bounding Volume Intersection Test
During intersection testing, the ray and merged bounding volume can cross several blank nodes at once without intersecting the boundary of each individual node [S1, unofficial]. This reduces the number of ray intersection tests in empty areas, improving tracking speed [S1, unofficial]. The key parameter is the number of empty boxes; fewer boxes lead to better traversal speed [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not explicitly given, but the method claims to increase running speed by about 56.5% compared to existing fastest single-step algorithms [S1, unofficial].
*   **Memory Complexity:** Reduces memory usage by eliminating redundant storage of empty space information, as all participating nodes point to a single bounding volume [S1, unofficial].
*   **Measured Performance:** In the context of solar ray tracing, the algorithm improved speed by 56.5% [S1, unofficial].
*   **Strengths:** Simple integer operations, effective for dynamic scenes, reduces intersection tests [S1, unofficial].
*   **Limitations:** Does not guarantee minimum number of empty boxes [S1, unofficial].
*   **When to Use:** Suitable for ray tracing in solar energy simulations or other dynamic scenes where empty space skipping is critical [S1, unofficial].
*   **When Not to Use:** Not suitable if absolute minimum bounding volume count is required [S1, unofficial].

## Background
The method was proposed in the context of improving the speed of ray tracing algorithms for solar ray tracing [S1, unofficial]. It was published in the *Academic Journal of Engineering and Technology Science* in 2020 [S1, unofficial]. The work is part of a broader effort to optimize solar energy tracking systems using ray tracing [S1, unofficial].

## Sources
[S1] Research on Large-Scale Solar Ray Tracing Based on Ray Adaptation, https://doi.org/10.25236/ajets.2020.030810, fetched 2026-10-24 (unofficial)
