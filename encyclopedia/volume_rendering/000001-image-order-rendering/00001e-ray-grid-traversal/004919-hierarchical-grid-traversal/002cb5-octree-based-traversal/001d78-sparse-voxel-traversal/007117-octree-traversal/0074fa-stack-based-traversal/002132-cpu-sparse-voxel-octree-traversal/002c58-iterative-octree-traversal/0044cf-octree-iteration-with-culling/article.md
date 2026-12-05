# Octree Iteration with Culling

Also called: Octree Culling, OctreeIterator

## Overview
This method performs a depth-first traversal of an octree to collect leaf nodes that intersect a specified spatial region, typically defined by a `BoxIntersector` [S1, unofficial]. It solves the problem of efficiently identifying relevant geometry for rendering or physics without visiting every node in the tree [S1, unofficial]. It sets itself apart from sibling methods by explicitly integrating a region intersection check at every node visit, allowing early termination of branches that lie outside the region of interest [S1, unofficial].

## How it works
**Inputs:**
- `root`: The root node of the octree [S1, unofficial].
- `region`: A `BoxIntersector` object defining the spatial query volume, or `null` to traverse the entire tree [S1, unofficial].

**Outputs:**
- A list of leaf nodes (octants) that intersect the `region` [S1, unofficial].

**Data Structures:**
- `trace`: A stack (array) of `Node` objects representing the current path from the root to the current node [S1, unofficial].
- `indices`: An array of integers, parallel to `trace`, storing the index of the child (0–7) currently being processed for each node in the trace [S1, unofficial].
- `octant`: A state variable holding the current node to return [S1, unofficial].
- `done`: A boolean flag indicating traversal completion [S1, unofficial].

**Algorithm Steps:**

1. **Initialization (`reset`):**
   - Clear `trace` and `indices` [S1, unofficial].
   - If `root` exists:
     - If `region` is `null` OR `region.intersectsBox(root.bounding_box)` is true:
       - Push `root` to `trace` and `0` to `indices` [S1, unofficial].
     - Else:
       - The tree is outside the region; return empty result [S1, unofficial].

2. **Iteration (`next`):**
   - Initialize `depth = len(trace) - 1` [S1, unofficial].
   - Loop while `octant` is `null` and `depth >= 0` [S1, unofficial].
   - Increment `indices[depth]` [S1, unofficial].
   - If `indices[depth] < 8`:
     - Get `child = trace[depth].children[indices[depth]]` [S1, unofficial].
     - If `region` exists AND `child` exists AND `!region.intersectsBox(child.bounding_box)`:
       - Continue to next index (cull) [S1, unofficial].
     - If `child` exists:
       - Push `child` to `trace`, `0` to `indices`, and increment `depth` [S1, unofficial].
     - Else (`child` is `null`/`undefined`):
       - Pop from `trace` and `indices`, and set `octant` to the popped node [S1, unofficial].
   - Else (`indices[depth] >= 8`, all children processed):
     - Pop from `trace` and `indices`, and decrement `depth` [S1, unofficial].

3. **Result:**
   - Set `done = (octant is null)` [S1, unofficial].
   - Return `octant` and `done` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OctreeIterator:
    def __init__(self, root, region=None):
        self.root = root
        self.region = region
        self.trace = []
        self.indices = []
        self.octant = None
        self.done = True
        self.reset()

    def reset(self):
        self.trace = []
        self.indices = []
        self.octant = None
        self.done = True
        if self.root is None:
            return
        if self.region is None or self.region.intersects_box(self.root.bounding_box):
            self.trace.append(self.root)
            self.indices.append(0)
            self.done = False

    def next(self):
        self.octant = None
        depth = len(self.trace) - 1
        while self.octant is None and depth >= 0:
            self.indices[depth] += 1
            if self.indices[depth] < 8:
                current_node = self.trace[depth]
                child = current_node.children[self.indices[depth]] if current_node.has_children else None
                if self.region is not None and child is not None and not self.region.intersects_box(child.bounding_box):
                    continue
                if child is not None:
                    self.trace.append(child)
                    self.indices.append(0)
                    depth += 1
                else:
                    popped = self.trace.pop()
                    self.indices.pop()
                    self.octant = popped
            else:
                popped = self.trace.pop()
                self.indices.pop()
                depth -= 1
        self.done = self.octant is None
        return self.octant, self.done
```

**Parameters:**
- `region`: Optional. If `null`, no culling occurs [S1, unofficial].

**Edge Cases:**
- **Region Outside Tree:** Root does not intersect region; `reset` leaves trace empty, `next` returns immediately [S1, unofficial].
- **Degenerate Region:** Not given in the sources. Standard implementations use robust floating-point comparisons for bounding box tests [G].
- **Precision:** Not given in the sources. Standard implementations use epsilon guards for intersection tests [G].

## Subtopics

### [Hardware Accelerated Voxel Raycasting with Compact Descriptors](21726-hardware-accelerated-voxel-raycasting-with-compact-descripto.md)
Encodes the tree structure into a compact descriptor buffer for GPU traversal, replacing CPU stack management with bit-packed state to minimize memory bandwidth. Choose when targeting parallel GPU execution with strict bandwidth limits.

### [ESVO (Efficient Sparse Voxel Octrees)](3089-esvo-efficient-sparse-voxel-octrees.md)
Focuses on memory layout and cache efficiency rather than traversal logic alone [G]. Choose when memory bandwidth and cache locality are the primary bottlenecks.

### [Octree Traversal with Fixed-Size Leaf Volumes](3900-octree-traversal-with-fixed-size-leaf-volumes.md)
Optimizes leaf handling for uniform voxel sizes [G]. Choose when the scene uses a uniform voxel grid at the leaves.

### [Octree Traversal with LOD & Constant Nodes](4181-octree-traversal-with-lod-constant-nodes.md)
Handles level-of-detail and constant-value nodes during traversal [G]. Choose when the tree contains aggregated constant regions or multi-resolution data.

### [Ordered List Generation via N3-Tree Traversal](5023-ordered-list-generation-via-n3-tree-traversal.md)
Generates a specific ordered list of nodes for rendering [G]. Choose when a strict visitation order is required for downstream rendering passes.

### [Hierarchical Ray Marching](5238-hierarchical-ray-marching.md)
Combines traversal with ray marching steps [G]. Choose when integrating traversal with continuous volume integration.

### [Ray-Direction Child Ordering](5462-ray-direction-child-ordering.md)
Orders child visits based on ray direction to optimize early-out [G]. Choose when ray directions are coherent and early termination is critical.

### [Single-kernel Octree Traversal](15600-single-kernel-octree-traversal.md)
Optimizes for GPU single-kernel execution [G]. Choose when targeting unified compute shaders without kernel launches.

## Operating characteristics
- **Time Complexity:** $O(N)$ in the worst case where $N$ is the number of nodes, but typically $O(K)$ where $K$ is the number of intersecting leaves, plus the cost of traversing non-intersecting branches [G]. Culling significantly reduces $K$ for sparse scenes [G].
- **Memory Complexity:** $O(D)$ where $D$ is the depth of the octree, for the `trace` and `indices` stacks [G].
- **Strengths:** Simple to implement; effective culling reduces work for sparse data; flexible region queries [G].
- **Limitations:** Stack-based traversal can be slow on GPUs due to divergent branching; not optimized for cache locality compared to linearized trees [G].
- **When to use:** CPU-side preprocessing, sparse scene culling, or when the region of interest is small relative to the tree [G].
- **When not to use:** High-performance GPU raycasting where memory bandwidth is the bottleneck; use [Hardware Accelerated...](21726-hardware-accelerated-voxel-raycasting-with-compact-descripto.md) instead [G].

## Background
This method is derived from the `OctreeIterator` class in the `sparse-octree` library by vanruesc [S1, unofficial]. It implements a standard depth-first search with bounding box culling, a common technique in spatial indexing for computer graphics and physics engines [G].

## Sources
[S1] sparse-octree module, https://github.com/vanruesc/sparse-octree, fetched 2026-10-27 (unofficial)
