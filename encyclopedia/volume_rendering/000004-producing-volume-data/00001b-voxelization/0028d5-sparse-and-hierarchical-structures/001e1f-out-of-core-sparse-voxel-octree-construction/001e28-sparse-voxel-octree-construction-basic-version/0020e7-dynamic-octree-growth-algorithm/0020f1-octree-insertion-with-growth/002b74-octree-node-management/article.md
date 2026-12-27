# Octree Node Management


## Overview
Octree Node Management is a dynamic spatial indexing method that maintains a quadtree structure for 2D block data, supporting insertion and removal with automatic node splitting and merging [S1, unofficial]. It differs from static trees by tracking node occupancy via a boolean flag and recursively updating parent state after child modifications, ensuring the structure reflects the current set of active blocks without full reconstruction [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 2D integer position `pos` and an operation type (`add` or `remove`) [S1, unofficial].
- Output: The modified node structure where the target leaf is marked as full (add) or empty (remove), with parent nodes updated to reflect occupancy changes [S1, unofficial].

**Data Structures:**
The node structure is defined as follows [S1, unofficial]:
- `is_full`: Boolean flag indicating if the node represents a fully occupied block.
- `children`: Optional array of 4 child nodes. If `None`, the node is a leaf.
- `size`: Integer dimension of the node's side length (must be a power of two).
- `position`: 2D integer coordinates of the node's minimum corner (`IVec2`).

**Numbered Steps:**

1. **Boundary Check:** Verify that `pos` lies within the current node's bounds:
   $$ position.x \le pos.x < position.x + size $$
   $$ position.y \le pos.y < position.y + size $$
   If outside, return immediately [S1, unofficial].

2. **Add Operation (`add_block`):**
   1. If `is_full` is true, return immediately [S1, unofficial].
   2. If `size == 1`, set `is_full = true` and return [S1, unofficial].
   3. If the node is a leaf (`children` is `None`) and not full, split it by calling `divide()` [S1, unofficial].
   4. Determine the child index based on relative position `rel_pos = pos - self.position`:
      - Child 0: `rel_pos.x < size/2 && rel_pos.y < size/2` [S1, unofficial]
      - Child 1: `rel_pos.x < size && rel_pos.y < size/2` [S1, unofficial]
      - Child 2: `rel_pos.x < size/2 && rel_pos.y < size` [S1, unofficial]
      - Child 3: otherwise [S1, unofficial]
   5. Recursively call `add_block` on the selected child [S1, unofficial].
   6. After recursion, check if all children are full. If so, merge: set `is_full = true` and `children = None` [S1, unofficial].

3. **Remove Operation (`remove_block`):**
   1. If `size == 1`, set `is_full = false` and return [S1, unofficial].
   2. If the node is a leaf (`children` is `None`), return [S1, unofficial].
   3. Determine the child index using the same relative position logic as in Add [S1, unofficial].
   4. Recursively call `remove_block` on the selected child [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class QuadtreeNode:
    def __init__(self, size, position, is_full=False):
        self.size = size
        self.position = position
        self.is_full = is_full
        self.children = None

    def add_block(self, pos):
        if not (self.position.x <= pos.x < self.position.x + self.size and
                self.position.y <= pos.y < self.position.y + self.size):
            return
        if self.is_full:
            return
        if self.size == 1:
            self.is_full = True
            return
        if self.children is None:
            self.divide()
        rel_pos = (pos.x - self.position.x, pos.y - self.position.y)
        half = self.size // 2
        if rel_pos[0] < half and rel_pos[1] < half:
            child_idx = 0
        elif rel_pos[0] < self.size and rel_pos[1] < half:
            child_idx = 1
        elif rel_pos[0] < half and rel_pos[1] < self.size:
            child_idx = 2
        else:
            child_idx = 3
        self.children[child_idx].add_block(pos)
        if all(child.is_full for child in self.children):
            self.is_full = True
            self.children = None

    def remove_block(self, pos):
        if not (self.position.x <= pos.x < self.position.x + self.size and
                self.position.y <= pos.y < self.position.y + self.size):
            return
        if self.size == 1:
            self.is_full = False
            return
        if self.children is None:
            return
        rel_pos = (pos.x - self.position.x, pos.y - self.position.y)
        half = self.size // 2
        if rel_pos[0] < half and rel_pos[1] < half:
            child_idx = 0
        elif rel_pos[0] < self.size and rel_pos[1] < half:
            child_idx = 1
        elif rel_pos[0] < half and rel_pos[1] < self.size:
            child_idx = 2
        else:
            child_idx = 3
        self.children[child_idx].remove_block(pos)

    def divide(self):
        half = self.size // 2
        pos = self.position
        self.children = [
            QuadtreeNode(half, pos),
            QuadtreeNode(half, (pos.x + half, pos.y)),
            QuadtreeNode(half, (pos.x, pos.y + half)),
            QuadtreeNode(half, (pos.x + half, pos.y + half)),
        ]
```

**Parameters:**
- `size`: Must be a power of two. Initialization verifies this by repeatedly dividing by two until reaching 1 [S1, unofficial].
- `position`: Integer coordinates, typically aligned to the grid [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Integer arithmetic is used for position checks and child indexing to avoid floating-point errors [S1, unofficial].
- Degenerate Input: If `pos` is outside the root node's bounds, the operation is silently ignored [S1, unofficial].
- Merging Logic: The merge condition requires *all* children to be full to collapse the node during insertion [S1, unofficial].

## Subtopics

### [Quadtree Node Management](24917-quadtree-node-management.md)
Quadtree Node Management is a dynamic spatial indexing method that maintains a quadtree structure for 2D point data, supporting insertion, removal, and toggling of points with automatic node creation and pruning based on occupancy counts. It differs from static quadtrees by maintaining parent pointers and integer occupancy counters to enable efficient top-down traversal and bottom-up structural updates, ensuring the tree reflects the current set of active points without requiring full reconstruction. Choose this variant when working with 2D spatial data that requires frequent dynamic updates and efficient point queries, rather than 3D volumetric rendering pipelines [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Not given in the sources [S1, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial].

## Background
Origin: The method is derived from dynamic quadtree implementations for 2D raycasting [S1, unofficial]. The specific implementation details (splitting, merging, boundary checks) are based on the `Musta-Kissa/quadtree-raycast` repository [S1, unofficial].

## Sources
[S1] Musta-Kissa/quadtree-raycast, https://github.com/Musta-Kissa/quadtree-raycast, fetched 2026-10-24 (unofficial)
