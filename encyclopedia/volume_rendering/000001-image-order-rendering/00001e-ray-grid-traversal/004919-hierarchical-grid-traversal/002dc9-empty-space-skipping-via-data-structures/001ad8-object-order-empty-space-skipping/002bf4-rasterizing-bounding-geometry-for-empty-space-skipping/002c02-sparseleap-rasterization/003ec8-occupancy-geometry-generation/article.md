# Occupancy Geometry Generation

Also called: Occupancy Histogram Tree Traversal, SparseLeap Occupancy Geometry Generation

## Overview
Occupancy Geometry Generation is a view-independent algorithm that extracts nested bounding boxes with associated occupancy classes from an occupancy histogram tree to represent space occupancy [S1, unofficial][S2, unofficial]. It solves the problem of spatial fragmentation inherent in standard octrees by emitting geometry only when the occupancy class changes relative to the parent node, thereby reducing the number of bounding boxes required to represent the volume [S1, unofficial][S2, unofficial]. Unlike sibling methods that may depend on visibility, this process traverses the tree in a fixed breadth-first order, ensuring coarser boxes are emitted before finer ones [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** An occupancy histogram tree where each node contains a bounding box (defined by center and size), leaf nodes store a pre-computed occupancy class, and non-leaf nodes contain an occupancy histogram tracking class counts in their subtree [S1, unofficial][S2, unofficial].
*   **Output:** An ordered array of emitted bounding boxes, where each entry stores the box's center, size, the node's occupancy class, and the parent's occupancy class [S1, unofficial][S2, unofficial].

**Data Structures**
The occupancy histogram tree is a hierarchical structure [S1, unofficial][S2, unofficial].
*   **Node Layout:**
    *   `center`: 3D vector $(x, y, z)$ representing the geometric center of the bounding box.
    *   `size`: 3D vector $(w, h, d)$ representing the dimensions of the bounding box.
    *   `class`: Enum or integer representing the occupancy state.
    *   `histogram`: Array of integers (for non-leaf nodes) storing the count of each occupancy class among all leaf nodes in the subtree [S2, unofficial].
*   **Occupancy Classes:** The specific set of classes is not explicitly enumerated in the sources, but they are distinct values [S1, unofficial][S2, unofficial]. One value is designated as "invalid" for the root's parent context [S1, unofficial][S2, unofficial].

**Parameters**
*   **Resource Limit ($N_{max}$):** An optional pre-specified maximum number of bounding boxes to emit during traversal [S1, unofficial][S2, unofficial]. Not given in the sources if this limit is enabled or disabled by default [S1, unofficial][S2, unofficial].

**Algorithm Steps**
1.  Initialize an empty list `emitted_boxes` and a counter `box_count` to 0 [G].
2.  Define a special value `INVALID_CLASS` distinct from all valid occupancy classes [S1, unofficial][S2, unofficial].
3.  Start traversal at the root node, passing `INVALID_CLASS` as the parent class [S1, unofficial][S2, unofficial].
4.  Traverse the tree in breadth-first order, visiting children in a fixed order (not visibility-based) [S1, unofficial][S2, unofficial].
5.  For each visited node $u$, determine its occupancy class $C_u$: if $u$ is a leaf, use the stored class; if $u$ is a non-leaf, compute the majority vote over its occupancy histogram (the class occurring most often in all leaf nodes of its subtree) [S1, unofficial][S2, unofficial].
6.  Compare $C_u$ with the parent's class $C_{parent}$: if equal, skip emission; if different, emit a bounding box containing $u$'s center, size, $C_u$, and $C_{parent}$ [S1, unofficial][S2, unofficial].
7.  Increment `box_count` and append to `emitted_boxes`; if `box_count` exceeds $N_{max}$ (if set), terminate traversal immediately [S1, unofficial][S2, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_occupancy_geometry(root, resource_limit=None):
    """
    Generates occupancy geometry from an occupancy histogram tree.
    
    Args:
        root: The root node of the occupancy histogram tree.
        resource_limit: Optional integer. If provided, traversal stops when 
                        more than this many boxes are emitted.
                        
    Returns:
        list of dicts: Each dict contains 'center', 'size', 'node_class', 'parent_class'.
    """
    emitted_boxes = []
    box_count = 0
    INVALID_CLASS = -1  # Sentinel distinct from valid classes [G]
    queue = [(root, INVALID_CLASS)]

    while queue:
        node, parent_class = queue.pop(0)

        # Determine node's occupancy class
        if node.is_leaf:
            node_class = node.stored_class
        else:
            # Majority vote over the occupancy histogram
            histogram = node.histogram
            # Tie-breaking rule is not given in the sources [S1, unofficial][S2, unofficial]
            node_class = max(range(len(histogram)), key=lambda i: histogram[i])

        # Check emission condition
        if node_class != parent_class:
            emitted_boxes.append({
                'center': node.center,
                'size': node.size,
                'node_class': node_class,
                'parent_class': parent_class
            })
            box_count += 1

            # Check resource limit
            if resource_limit is not None and box_count > resource_limit:
                break

        # Enqueue children in fixed order
        for child in node.children:
            queue.append((child, node_class))

    return emitted_boxes
```

**Edge Cases and Pitfalls**
*   **Root Node:** Always emits because its parent class is `INVALID_CLASS`, which is distinct from any valid occupancy class [S1, unofficial][S2, unofficial].
*   **Tie in Majority Vote:** If histogram counts are tied, the specific tie-breaking rule is not given in the sources [S1, unofficial][S2, unofficial].
*   **Resource Limit:** Traversal stops when the limit is reached, potentially omitting finer boxes while retaining coarser ones [S1, unofficial][S2, unofficial].
*   **Fragmentation:** Some fragmentation remains after generation; it is resolved during the subsequent rasterization of ray segment lists where consecutive segments of the same class are merged [S1, unofficial][S2, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Performance:** The process is view-independent, scaling with the volume structure rather than visible output [S1, unofficial][S2, unofficial]. It efficiently skips nodes whose occupancy class matches their parent, significantly reducing bounding box counts compared to emitting every node [S1, unofficial][S2, unofficial].
*   **Strengths:** Reduces spatial fragmentation compared to standard octrees; allows early termination via resource limits; produces a hierarchy where coarser boxes are emitted before finer ones, aiding subsequent rasterization [S1, unofficial][S2, unofficial].
*   **Limitations:** View-independent, so it does not adapt to the current camera view; some fragmentation remains, requiring post-processing via ray segment merging [S1, unofficial][S2, unofficial].

## Background
Occupancy Geometry Generation is part of the SparseLeap method for efficient empty space skipping in large-scale volume rendering [S1, unofficial][S2, unofficial]. It addresses the inefficiency of standard octrees in representing large volumes with large empty or uniform regions by using an occupancy histogram tree and specific traversal rules to generate nested bounding boxes [S1, unofficial][S2, unofficial].

## Sources
[S1] SparseLeap: Efficient Empty Space Skipping, https://vcg.seas.harvard.edu/publications/20180101-sparseleap-efficient-empty-space-skipping-for-large-scale-volume-rendering/paper, fetched 2026-10-24 (unofficial)
[S2] PDF SparseLeap: Efficient Empty Space Skipping for Large-Scale Volume Rendering, https://www.sci-hub.box/storage/zero/6681/482449ab92bcc66c68577f58130a1037/hadwiger2018.pdf, fetched 2026-11-05 (unofficial)
