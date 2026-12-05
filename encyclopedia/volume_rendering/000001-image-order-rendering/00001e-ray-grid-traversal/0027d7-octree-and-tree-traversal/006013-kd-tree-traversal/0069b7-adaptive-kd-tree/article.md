# Adaptive Kd Tree
## Overview
The Adaptive Kd Tree is a hierarchical acceleration structure for volume rendering that stores data values exclusively in the leaves of the tree [S1, unofficial]. It is a variant introduced by Friedman et al. [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: A set of volumetric data points or voxel centers [G].
*   Output: A balanced kd tree structure where internal nodes contain splitting planes and leaf nodes contain the actual data values [G].

**Data Structures:**
The tree is a binary tree [G]. Internal nodes store the axis and position of the splitting plane [G]. Leaf nodes store the volumetric values associated with the region they cover [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_adaptive_kd_tree(points, depth=0):
    # Stopping criterion: Not specified in sources [G].
    if len(points) <= 1:
        return {'axis': None, 'split': None, 'left': None, 'right': None, 'values': points}
    # Split direction selection: Not specified in sources [G].
    direction = 0  # [G]
    sorted_pts = sorted(points, key=lambda p: p[direction])
    mid = len(sorted_pts) // 2
    split_val = sorted_pts[mid][direction]
    node = {'axis': direction, 'split': split_val, 'left': None, 'right': None, 'values': None}
    # Left child: p_d < s, Right child: p_d >= s [G]
    node['left'] = build_adaptive_kd_tree(sorted_pts[:mid], depth + 1)
    node['right'] = build_adaptive_kd_tree(sorted_pts[mid:], depth + 1)
    return node
```

**Formulas:**
Let $P$ be the set of points [G]. For a split direction $d$, let $P_{sorted}$ be $P$ sorted by coordinate $d$ [G]. The split point $s$ is:
$$ s = \text{median}(P_{sorted}) $$
The left child contains points $p \in P$ where $p_d < s$, and the right child contains points where $p_d \ge s$ [G].

**Parameters:**
*   Split direction selection: Not given in the sources [G].
*   Stopping criterion: Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   Balancing: Unbalanced kd trees are difficult to balance and can degrade performance, so the median split method ensures balance [S1, unofficial].
*   Stack usage: Traditional kd tree traversal requires a stack for recursive traversal, and the adaptive kd tree itself does not eliminate the need for a stack during traversal [S1, unofficial].

## Subtopics

### KD-Tree for Volumetric Data
A variant of BSP using splitting planes aligned with data axes for adaptive partitioning [S2, unofficial]. It constructs shallow hierarchies in real-time for moderately sized volumes, supporting efficient empty space skipping in sparse rendering scenarios [S2, unofficial]. Construction involves selecting splitting planes to balance empty and filled regions [S2, unofficial]. It is particularly beneficial in ray casting where it reduces traversal costs for volumetric data exhibiting high sparsity [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** The median split method ensures a balanced structure, which avoids the performance degradation of unbalanced trees [S1, unofficial]. Leaf-only storage is a defining characteristic of the method [S1, unofficial].
*   **Limitations:** The method does not inherently eliminate stack usage during traversal [S1, unofficial].
*   **When to use:** Not given in the sources [G].
*   **When not to use:** Not given in the sources [G].

## Background
The Adaptive Kd Tree was introduced as a variant by Friedman et al. [S1, unofficial]. It is used in volume rendering to accelerate ray traversal through volumetric datasets [S1, unofficial].

## Sources
[S1] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
[S2] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
