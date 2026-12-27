# Quadtree Node Management

Also called: Dynamic Quadtree with Occupancy Counting

## Overview
Quadtree Node Management is a dynamic spatial indexing method that maintains a quadtree structure for 2D point data, supporting insertion, removal, and toggling of points with automatic node creation and pruning based on occupancy counts [S1, unofficial]. It differs from static quadtrees by maintaining parent pointers and integer occupancy counters to enable efficient top-down traversal and bottom-up structural updates, ensuring the tree reflects the current set of active points without requiring full reconstruction [S1, unofficial].

## How it works
### Inputs and Outputs
- **Input**: A 2D point $(x, y)$ and an operation type (add, remove, toggle) [S1, unofficial].
- **Output**: The quadtree structure is updated in place [S1, unofficial].

### Data Structures
The core data structure is the `QuadTreeNode` [S1, unofficial]. Each node contains the following fields [S1, unofficial]:

1. `children`: An array of 4 references to child `QuadTreeNode` objects or `null` [S1, unofficial].
2. `center`: A 2D coordinate array `[cx, cy]` representing the center of the node's spatial extent [S1, unofficial].
3. `radius`: A number representing the half-width of the node's square extent, defaulting to `QuadTree.leafRadius` if not explicitly set [S1, unofficial].
4. `bounds`: A 2D array of 2D coordinate arrays defining the axis-aligned bounding box: `[[cx - radius, cy - radius], [cx + radius, cy + radius]]` [S1, unofficial].
5. `occupied`: An integer counter tracking the number of active points in the subtree rooted at this node [S1, unofficial].
6. `leaf`: A boolean, `true` if `radius <= QuadTree.leafRadius`, `false` otherwise [S1, unofficial].
7. `parent`: A reference to the parent `QuadTreeNode` or `null` if this is the root [S1, unofficial].

The `QuadTree` class itself maintains a `root` node and a `leafRadius` constant [S1, unofficial].

### Quadrant Indexing
The quadrant index $q \in \{0, 1, 2, 3\}$ for a point $(x, y)$ relative to a node center $(cx, cy)$ is computed as [S1, unofficial]:

$$
q = (x \ge cx \ ? \ 1 \ : \ 0) \ | \ (y \ge cy \ ? \ 2 \ : \ 0)
$$

The layout is defined as:
- 0: Bottom-Left ($x < cx, y < cy$)
- 1: Bottom-Right ($x \ge cx, y < cy$)
- 2: Top-Left ($x < cx, y \ge cy$)
- 3: Top-Right ($x \ge cx, y \ge cy$) [S1, unofficial].

### Containment Check
A node contains a point $(x, y)$ if the point lies strictly within the node's bounds [S1, unofficial]:

$$
bounds[0][0] < x < bounds[1][0] \quad \text{AND} \quad bounds[0][1] < y < bounds[1][1]
$$

### Algorithm Steps

#### 1. Insertion (Add)
To insert a point $(x, y)$ [S1, unofficial]:
1. Start at the `root` [S1, unofficial].
2. While the current node is not a leaf (`!node.leaf`) [S1, unofficial]:
   a. Compute the quadrant index $q$ for $(x, y)$ relative to `node.center` [S1, unofficial].
   b. If `node.children[q]` is `null` [S1, unofficial]:
      i. Create a new `QuadTreeNode` [S1, unofficial].
      ii. Set its `center` to `quadrantCenter(x, y)` (the center of the quadrant containing the point) [S1, unofficial].
      iii. Set its `radius` to `node.radius / 2` [S1, unofficial].
      iv. Set its `parent` to `node` [S1, unofficial].
      v. Assign the new node to `node.children[q]` [S1, unofficial].
   c. Move to `node.children[q]` [S1, unofficial].
3. Call `node.setOccupied(true)` on the leaf node [S1, unofficial].

#### 2. Removal (Remove)
To remove a point $(x, y)$ [S1, unofficial]:
1. Check if the `root` contains $(x, y)$ using the containment check [S1, unofficial]. If not, return [S1, unofficial].
2. Traverse down from the `root` similarly to insertion to find the leaf node containing the point [S1, unofficial].
   a. At each non-leaf node, compute $q$ for $(x, y)$ [S1, unofficial].
   b. Move to `node.children[q]` [S1, unofficial].
3. Call `node.setOccupied(false)` on the leaf node [S1, unofficial].

#### 3. Toggle
To toggle the presence of a point $(x, y)$ [S1, unofficial]:
1. If the `root` does not contain $(x, y)$, call `add(x, y)` [S1, unofficial].
2. Otherwise, traverse to the leaf node containing the point and call `node.setOccupied(!node.occupied)` [S1, unofficial].

#### 4. Occupancy Update (setOccupied)
This helper method updates the occupancy counter and prunes empty nodes [S1, unofficial]:
1. Let `node` be the target leaf [S1, unofficial].
2. Let `delta` be $+1$ if setting occupied to `true`, $-1$ if setting to `false` [S1, unofficial].
3. Iterate from `node` up to the `root` via `parent` links [S1, unofficial]:
   a. Increment `current_node.occupied` by `delta` [S1, unofficial].
   b. If `current_node.occupied` becomes $0$ and `current_node` has a `parent` [S1, unofficial]:
      i. Remove `current_node` from `parent.children` (set the corresponding entry to `null`) [S1, unofficial].
      ii. Continue up to the parent [S1, unofficial].

#### 5. Root Pruning (cleanRoot)
After updates, the root may be pruned to maintain a minimal tree structure [S1, unofficial]:
1. Get the list of active children of the `root` (children with `occupied > 0`) [S1, unofficial].
2. While exactly one active child exists [S1, unofficial]:
   a. Replace `root` with that child [S1, unofficial].
   b. Set the new root's `parent` to `null` [S1, unofficial].
   c. Repeat [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class QuadTreeNode:
    def __init__(self, center, radius, parent=None, leaf_radius=1.0):
        self.center = center  # [cx, cy]
        self.radius = radius
        self.parent = parent
        self.children = [None, None, None, None]
        self.occupied = 0
        self.leaf = radius <= leaf_radius
        self.bounds = [
            [center[0] - radius, center[1] - radius],
            [center[0] + radius, center[1] + radius]
        ]

    def quadrant_index(self, x, y):
        # 0=BL, 1=BR, 2=TL, 3=TR
        return ((1 if x >= self.center[0] else 0) |
                (2 if y >= self.center[1] else 0))

    def contains(self, x, y):
        return (self.bounds[0][0] < x < self.bounds[1][0] and
                self.bounds[0][1] < y < self.bounds[1][1])

    def set_occupied(self, is_occupied):
        delta = 1 if is_occupied else -1
        node = self
        while node is not None:
            node.occupied += delta
            if node.occupied == 0 and node.parent is not None:
                for i in range(4):
                    if node.parent.children[i] is node:
                        node.parent.children[i] = None
                        break
            node = node.parent

    def get_leaf(self, x, y):
        node = self
        while not node.leaf:
            q = node.quadrant_index(x, y)
            if node.children[q] is None:
                return None
            node = node.children[q]
        return node

class QuadTree:
    def __init__(self, center, leaf_radius=1.0):
        self.root = QuadTreeNode(center, float('inf'), leaf_radius=leaf_radius)
        self.leaf_radius = leaf_radius

    def add(self, x, y):
        node = self.root
        while not node.leaf:
            q = node.quadrant_index(x, y)
            if node.children[q] is None:
                new_radius = node.radius / 2
                new_center = [
                    node.center[0] + (1 if q & 1 else -1) * new_radius,
                    node.center[1] + (1 if q & 2 else -1) * new_radius
                ]
                new_node = QuadTreeNode(new_center, new_radius, parent=node, leaf_radius=self.leaf_radius)
                node.children[q] = new_node
            node = node.children[q]
        node.set_occupied(True)

    def remove(self, x, y):
        if not self.root.contains(x, y):
            return
        node = self.root.get_leaf(x, y)
        if node is not None:
            node.set_occupied(False)

    def toggle(self, x, y):
        if not self.root.contains(x, y):
            self.add(x, y)
        else:
            node = self.root.get_leaf(x, y)
            if node is not None:
                node.set_occupied(not node.occupied)

    def clean_root(self):
        while True:
            active_children = [c for c in self.root.children if c is not None and c.occupied > 0]
            if len(active_children) == 1:
                new_root = active_children[0]
                new_root.parent = None
                self.root = new_root
            else:
                break
```

### Parameters
- `leafRadius`: A constant defining the radius threshold below which a node is considered a leaf, used as the default value in the constructor if radius is not provided [S1, unofficial].

### Pitfalls
- **Boundary Conditions**: The containment check uses strict inequality (`>` and `<`), meaning points exactly on the boundary are not contained by the node [S1, unofficial]. The quadrant assignment uses non-strict inequality (`>=`), so points on the center line are assigned to the right or top quadrant [S1, unofficial]. This can lead to inconsistencies if points are added and removed with different boundary assumptions [S1, unofficial].
- **Precision**: Floating-point precision issues may arise when computing quadrant centers or checking containment, especially for very small radii [G].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Efficient dynamic updates without full tree reconstruction, enabled by parent pointers for upward traversal and integer occupancy counters for structural pruning [S1, unofficial].
- **Limitations**: Strict boundary conditions require careful handling of edge cases, and the structure is optimized for point indexing rather than direct volume rendering traversal [S1, unofficial].

## Background
The method is implemented in the `ray-quadtree` repository, which provides a dynamic quadtree for ray intersection testing and point management [S1, unofficial]. The specific node management logic with occupancy counting and root pruning is detailed in the repository's source code and test suite [S1, unofficial].

## Sources
[S1] tmpvar/ray-quadtree, https://github.com/tmpvar/ray-quadtree, fetched 2026-11-05 (unofficial)
