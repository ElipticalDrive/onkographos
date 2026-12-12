# Adaptive Empty Node Aggregation into Bounding Volumes

Also called: Bounding volume merging, Octree empty node clustering

## Overview
This method reduces ray intersection tests in empty space by adaptively clustering empty octree nodes into bounding volumes, allowing rays to skip blank areas faster [S1, unofficial]. It sets itself apart from [Octree Traversal with Min/Max Pruning](1739-octree-traversal-with-min-max-pruning.md) and [Octree Empty Block Culling](2687-octree-empty-block-culling.md) by explicitly merging multiple empty nodes into a single larger bounding volume, rather than just culling individual nodes or using min/max bounds for pruning [S1, unofficial]. It builds on [Empty Space Skipping with Octree](1610-empty-space-skipping-with-octree.md) by optimizing the storage and traversal of those empty regions [S1, unofficial].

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
    queue = [octree.root]
    while queue:
        node = queue.pop(0)
        if node.type == "EMPTY":
            empty_nodes.append(node)
            if not node.is_leaf:
                queue.extend(node.children)
    
    # Step 2: Adaptive aggregation into bounding volumes
    # [Comment: The sources do not specify the exact clustering algorithm.
    # A simple creation method groups empty nodes into bounding volumes.]
    bounding_volumes = []
    for node in empty_nodes:
        bv = {"min": node.min, "max": node.max}
        bv["contains"] = lambda n, b=bv: b["min"] <= n.min and n.max <= b["max"]
        bounding_volumes.append(bv)
    
    # Step 3: Update pointers
    for node in empty_nodes:
        if node.is_leaf:
            for bv in bounding_volumes:
                if bv["contains"](node):
                    node.pointer = bv
                    break
        # All participating nodes are updated to point to the bounding volume
    
    # Step 4: Constant update during merging
    # [Comment: In dynamic scenes, this process runs continuously to maintain accuracy]
    return octree
```

**Parameters:**
*   **Empty Box Count:** Fewer empty boxes improve traversal speed [S1, unofficial]. The algorithm aims to minimize this count without guaranteeing the absolute minimum [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Dynamic Scenes:** The bounding volume must be constantly updated during the octree merging process to maintain accuracy [S1, unofficial].
*   **Precision:** The system can realize simple floating-point operations to meet coarse tracking calculation requirements [S1, unofficial].
*   **Degenerate Input:** The simple creation method may not handle all edge cases of empty space distribution optimally, potentially leading to suboptimal bounding volume counts [S1, unofficial].

## Subtopics

### Merged Bounding Volume Intersection Test
This variant focuses on the intersection test phase [S1, unofficial]. During intersection testing, the ray and the merged bounding volume can cross several blank nodes at once without intersecting the boundary of each individual node [S1, unofficial]. This reduces the number of ray intersection tests in empty areas, improving tracking speed [S1, unofficial]. The key parameter is the number of empty boxes; fewer boxes lead to better traversal speed [S1, unofficial].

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
