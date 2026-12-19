# SVO Walk (Traversal)
## Overview
SVO Walk is a stack-based ray traversal algorithm for Sparse Voxel Octrees (SVO) that visits nodes in a specific order determined by the eye position, calling a callback for each visited node [S1, unofficial]. It differs from sibling methods by explicitly managing a traversal stack to handle non-linear node access patterns [G], and from [Octree Voxel Raycasting for Hover](3219-octree-voxel-raycasting-for-hover-closest-active-voxel.md) by supporting full tree traversal rather than just finding the closest active voxel [G]. The method solves the problem of efficiently navigating hierarchical voxel structures without requiring complex ray-marching step calculations at every level, instead relying on geometric offsets derived from tree depth [S1, unofficial].
## How it works
### Inputs and outputs
**Inputs:**
- `root_node`: Reference to the root of the SVO [S1, unofficial].
- `origin`: Ray origin in world space (typically $(0,0,0)$ relative to the tree root for traversal initialization) [S1, unofficial].
- `on_node`: Callback function `bool on_node(is_leaf: bool, data: NodeData, voxel: Voxel)` invoked for each visited node [S1, unofficial]. If it returns `true` and the node is not a leaf, traversal continues to children [S1, unofficial].

**Outputs:**
- Side effects via `on_node` callback [S1, unofficial].
- Traversal completes when the stack is empty [S1, unofficial].

### Data structures
**Stack Entry:**
- `node_ref`: Pointer or index to the SVO node [S1, unofficial].
- `stem`: 3D vector representing the current position offset from the root [S1, unofficial].
- `depth`: Integer depth in the octree (0 for root) [S1, unofficial].

**Node Structure:**
- `is_leaf`: Boolean flag [S1, unofficial].
- `data`: Node-specific data (e.g., opacity, color, child pointers) [S1, unofficial].
- `children`: Array of 8 child references (if not leaf) [S1, unofficial].

### Steps
1. Initialize an empty stack [S1, unofficial].
2. Push `(root_node, origin, 0)` onto the stack [S1, unofficial].
3. While the stack is not empty:
    a. Pop `(node_ref, stem, depth)` from the stack [S1, unofficial].
    b. Retrieve the node from `node_ref` [S1, unofficial].
    c. Calculate `offset = 2^(-depth)` [S1, unofficial].
    d. Calculate `voxel = stem.extend(offset)` [S1, unofficial].
    e. Call `on_node(node.is_leaf, node.data, voxel)` [S1, unofficial].
    f. If `on_node` returns `true` AND `node` is not a leaf:
        i. Calculate the sorting order of children based on the eye position and `stem` [S1, unofficial].
        ii. For each child in sorted order:
            1. Calculate `index_offset(index, offset)` based on the child's index (0-7) and `offset` [S1, unofficial].
            2. Calculate `new_origin = stem + index_offset` [S1, unofficial].
            3. Push `(child_ref, new_origin, depth + 1)` onto the stack [S1, unofficial].

### Formulas
- **Offset Calculation:**
  $$ \text{offset} = 2^{-\text{depth}} $$
  Implemented via bit manipulation for performance [S1, unofficial]:
  ```python
  exp = 126 - depth
  f = exp << 23
  offset = transmute_to_f32(f)
  ```
  This exploits the IEEE 754 floating-point representation where the exponent field is biased by 127 [G]. Setting the exponent to `126 - depth` mathematically yields $2^{(126-\text{depth})-127} = 2^{-\text{depth}-1}$ under standard bias [G]. The source explicitly states `offset = 2^(-depth)` alongside `exp = 126 - depth` [S1, unofficial]. This discrepancy indicates the source either uses a custom bias of 126, defines `offset` as half the voxel size, or relies on a specific hardware float representation [G].

- **Fast Walk Variant Offset:**
  In the `fast_walk` variant, the voxel calculation uses:
  $$ \text{voxel} \approx \text{stem} + \text{offset} \times 1.73 $$
  Where $1.73 \approx \sqrt{3}$ [S1, unofficial].

### Parameters
- **Stack Size:** The `fast_walk` variant uses a fixed-size stack array of 256 elements [S1, unofficial].
- **Node Access:** Uses raw pointers for node access in the `fast_walk` variant [S1, unofficial].

### Edge cases and pitfalls
- **Stack Overflow:** The fixed-size stack of 256 elements in `fast_walk` may overflow for deep or complex trees [S1, unofficial].
- **Precision:** The bit-manipulation offset calculation relies on IEEE 754 float representation [S1, unofficial].
- **Sorting Order:** Children must be sorted by distance from the eye to ensure correct traversal order (e.g., front-to-back for alpha blending) [S1, unofficial].
- **Leaf Handling:** The callback `on_node` must handle leaf nodes appropriately [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, scalar):
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def length_sq(self):
        return self.x**2 + self.y**2 + self.z**2

def bitcast_u32_to_f32(u):
    return struct.unpack('f', struct.pack('I', u))[0]

def svo_walk(root_node, origin, on_node, nodes):
    stack = []
    stack.append((root_node, origin, 0))
    
    while stack:
        node_ref, stem, depth = stack.pop()
        node = nodes[node_ref]
        
        # offset = 2^(-depth) via bit manipulation [S1, unofficial]
        exp = 126 - depth
        f = exp << 23
        offset = bitcast_u32_to_f32(f)
        
        # Voxel calculation [S1, unofficial]
        voxel = stem + Vec3(offset, offset, offset)
        
        should_traverse = on_node(node.is_leaf, node.data, voxel)
        
        if should_traverse and not node.is_leaf:
            child_offsets = []
            for i in range(8):
                x = 1.0 if (i & 1) else -1.0
                y = 1.0 if (i & 2) else -1.0
                z = 1.0 if (i & 4) else -1.0
                child_offsets.append((i, Vec3(x * offset, y * offset, z * offset)))
            # Sort children by distance from origin [S1, unofficial]
            child_offsets.sort(key=lambda pair: (stem + pair[1]).length_sq())
            for i, idx_offset in child_offsets:
                new_origin = stem + idx_offset
                stack.append((node.children[i], new_origin, depth + 1))
```
[G] The `bitcast_u32_to_f32` and `Vec3` helpers are standard implementations for the required type conversion and vector arithmetic. `extend_voxel` from the source notes is implemented as direct vector addition to compute the voxel center.

## Subtopics

### [SVO Walk (Traversal) — fast_walk](5217-svo-walk-traversal-fast-walk.md)
This variant uses a fixed-size stack array of 256 elements and raw pointers for node access to optimize performance. It calculates the voxel position using an approximation of $\sqrt{3}$ (1.73) for the offset scaling. It is chosen when memory allocation overhead must be minimized and the tree depth is known to fit within the fixed stack size. It is a hybrid approach where leaf nodes may point to SVO structures in some contexts, but in the pure SVO walk context, it optimizes the traversal of the octree itself.

### SVO Walk (Traversal) — ComputeGlobalState
This method iterates through all nodes using a PreOrderTraversal to compute global state flags [S2]. It sets `activeGlobal` to FALSE and `inactiveAncestors` to TRUE if a node's local state is INACTIVE [S2]. Otherwise, it inherits `inactiveAncestors` from the parent [S2]. If the node is globally active, it increments `numActiveGlobal` [S2]. This is used for pruning and culling inactive parts of the tree [S2].

### SVO Node Merging
This method merges nodes in free space to save memory and reduce rendering costs [S3, unofficial]. It determines the set of nodes $\{n_{req}\}$ required for rendering using Dijkstra searches on each tree level's 27-neighborhood graph, based on an optimized opacity field $\alpha$ [S3, unofficial]. It samples each tree node using a regular pattern of $8^3$ sampling points to determine its maximum opacity $\alpha_{max}(n)$ [S3, unofficial]. A 27-neighborhood dilation is performed on the set of all visited nodes to ensure complete opacity function ramps from free to occupied space [S3, unofficial]. All 8 children of an SVO node are kept if any child is within $\{n_{req}\}$, or discarded if none are [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of visited nodes [S1, unofficial]. The sorting of children adds a small constant factor per node [S1, unofficial].
- **Memory Complexity:** $O(D)$ where $D$ is the depth of the tree, due to the stack [S1, unofficial]. The `fast_walk` variant caps this at 256 elements [S1, unofficial].
- **Performance:** The `fast_walk` variant is faster due to fixed-size stack and raw pointer access [S1, unofficial].
- **Strengths:** Simple implementation, efficient for sparse data, supports arbitrary callbacks [S1, unofficial].
- **Limitations:** Stack overflow risk in `fast_walk` for deep trees [S1, unofficial]. Sorting overhead for children [S1, unofficial].
- **When to use:** Ideal for CPU-based SVO rendering where memory allocation overhead is a bottleneck and tree depth is bounded [S1, unofficial].
- **When not:** Unsuitable for extremely deep trees without dynamic stack fallback, or when exact ray-marching step precision is required over traversal speed [G].

## Background
The SVO Walk algorithm is described in the unofficial source [S1, unofficial] as a method for traversing SVO trees. The `ComputeGlobalState` variant is described in [S2] for hierarchical simplification of SDFs. The Node Merging variant is described in [S3, unofficial] for explicit radiance field reconstruction.

## Sources
[S1] marceline-cramer/svo-cpu, https://github.com/marceline-cramer/svo-cpu, fetched 2026-10-27 (unofficial)
[S2] Lipschitz Pruning: Hierarchical Simplification of Primitive‐Based SDFs, https://doi.org/10.1111/cgf.70057, fetched 2026-10-26
[S3] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
