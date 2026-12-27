# Insertion into Spatial Hierarchies


## Overview
Insertion into spatial hierarchies is the algorithmic process of adding primitives into an existing or empty spatial partitioning structure, such as an octree or bounding volume hierarchy (BVH) [S1, S2, unofficial]. Unlike static construction methods that build the tree from a complete dataset in a single pass, insertion methods handle data dynamically, allowing for the incremental addition of objects [S2, unofficial]. This approach manages tree growth and node splitting on the fly, though the resulting tree quality is highly sensitive to the order in which objects are inserted [S2, unofficial].

## How it works
### Inputs and Outputs
- **Input:** A spatial hierarchy root node, a new primitive, and configuration parameters `MAXDEPTH` and `MAXPRIMS` [S1, unofficial].
- **Output:** The updated hierarchy containing the new primitive [S1, unofficial].

### Data Structures
- **Node:** Contains a bounding volume, a list of primitives (for leaves), a list of children (for internal nodes), a depth value, and a leaf flag [S1, unofficial].
- **Primitive:** Carries geometric data and an associated bounding volume [S1, unofficial].

### Parameters
- `MAXDEPTH`: The maximum depth of the tree, typically 16 [S1, unofficial].
- `MAXPRIMS`: The maximum number of primitives allowed in a leaf node before subdivision, typically between 2 and 8 [S1, unofficial].

### Steps
1. **Overlap Check:** Determine if the primitive overlaps the current node's bounding volume [S1, unofficial].
2. **Leaf Handling:** If the node is a leaf, check if `nprims > MAXPRIMS` and `depth < MAXDEPTH` [S1, unofficial]. If true, subdivide the node and recursively insert the primitive into all children [S1, unofficial]. Otherwise, append the primitive to the leaf's primitive list [S1, unofficial].
3. **Internal Node Handling:** If the node is internal, recursively insert the primitive into all overlapping children [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
MAXDEPTH = 16  # Typical value [S1, unofficial]
MAXPRIMS = 4   # Typical value [S1, unofficial]

def is_leaf(node):
    return node.children is None

def overlap(bound, prim):
    # Standard axis-aligned bounding box overlap test [G]
    return all(bound.min[i] <= prim.max[i] and bound.max[i] >= prim.min[i] for i in range(3))

def subdivide(node):
    # Split node's bounding volume into 8 octants and create child nodes [G]
    center = (node.bound.min + node.bound.max) / 2.0
    half = (node.bound.max - node.bound.min) / 2.0
    node.children = []
    for i in range(8):
        child_min = node.bound.min + half * (1 if i & 1 else 0, 1 if i & 2 else 0, 1 if i & 4 else 0)
        child_max = child_min + half
        node.children.append(Node(child_min, child_max, node.depth + 1))

def insert(node, primitive):
    if not overlap(node.bound, primitive.bound):
        return
    if is_leaf(node):
        if node.nprims > MAXPRIMS and node.depth < MAXDEPTH:
            subdivide(node)
            for child in node.children:
                insert(child, primitive)
        else:
            node.prims.append(primitive)
    else:
        for child in node.children:
            insert(child, primitive)
    # Note: Sources do not specify re-inserting existing primitives or updating bounding volumes during subdivision [G].
```

### Edge Cases and Pitfalls
- **Insertion Order:** The order in which objects are inserted significantly influences the quality of the tree [S2, unofficial].
- **Bounding Volume Enlargement:** In iterative insertion, intermediate nodes may need to enlarge their bounding volumes to accommodate new primitives, potentially reducing culling efficiency [S2, unofficial].
- **Depth Limit:** If `MAXDEPTH` is reached and a node still exceeds `MAXPRIMS`, the node must store the excess primitives without further subdivision, leading to larger leaf nodes and potentially slower traversal [S1, unofficial].

## Subtopics

### Iterative Insert
Introduced by Goldsmith and Salmon in 1987 [S2, unofficial]. This variant starts with an empty root node and iteratively inserts one triangle at a time [S2, unofficial]. The triangle sifts to the bottom of the BVH, potentially enlarging the bounding volumes of intermediate nodes [S2, unofficial]. If the triangle arrives at a leaf, the leaf is replaced by an internal node and the new and old triangles become its children [S2, unofficial]. If it reaches an internal node, it is either attached to the current node or sifted into the left/right subtree [S2, unofficial]. The insertion order has a very large influence on tree quality [S2, unofficial].

### BSP Tree Construction
A spatial partitioning structure built from a mesh to enable fast point queries or collision detection, visualized by drawing splitting disks at each node [S3, unofficial]. It is constructed by recursively splitting space using planes [S3, unofficial]. The depth is typically set to a fixed value, such as 14 [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Insertion of a single primitive is $O(D)$ where $D$ is the tree depth, assuming constant-time overlap tests [S1, S2, unofficial]. Splitting nodes may require re-inserting existing primitives, leading to higher amortized costs [S1, S2, unofficial].
- **Memory Complexity:** Depends on the number of primitives and the tree depth, with dynamic node allocation adding overhead [S1, S2, unofficial].
- **Strengths:** Supports dynamic scenes with frequent additions and is simple to implement [S2, unofficial].
- **Limitations:** Tree quality is highly dependent on insertion order, and bounding volumes may become loose, reducing culling efficiency [S2, unofficial].
- **When to Use:** Dynamic environments and real-time applications with streaming geometry [S2, unofficial].
- **When Not to Use:** Static scenes where optimal tree structure is critical for performance [S2, unofficial].

## Background
The concept of incremental insertion into spatial hierarchies has been used in various forms in computer graphics [S2, unofficial]. The Iterative Insert method was introduced by Goldsmith and Salmon in 1987 [S2, unofficial]. It was proposed as a simple way to build BVHs incrementally [S2, unofficial].

## Sources
[S1] PPT - Ray Tracing 2: Acceleration PowerPoint Presentation, free ..., https://www.slideserve.com/chaim/ray-tracing-2-acceleration, fetched 2026-10-26 (unofficial)
[S2] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
[S3] GitHub - zalo/MathUtilities: A collection of some of the neat math and physics tricks that I've collected over the last y..., https://github.com/zalo/MathUtilities, fetched 2026-10-30 (unofficial)
