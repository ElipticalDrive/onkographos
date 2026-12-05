# SVO Walk (Traversal)

## Overview
SVO Walk is a stack-based ray traversal algorithm for Sparse Voxel Octrees (SVO) that visits nodes in a specific order determined by the eye position, calling a callback for each visited node [S1, unofficial]. It differs from sibling methods like [SVO Ray Marching with Stack-Based Navigation](2454-svo-ray-marching-with-stack-based-navigation.md) by explicitly managing a traversal stack to handle non-linear node access patterns, and from [Octree Voxel Raycasting for Hover](3219-octree-voxel-raycasting-for-hover-closest-active-voxel.md) by supporting full tree traversal rather than just finding the closest active voxel. The method solves the problem of efficiently navigating hierarchical voxel structures without requiring complex ray-marching step calculations at every level, instead relying on geometric offsets derived from tree depth [S1, unofficial].
## How it works
### Inputs and outputs
**Inputs:**
- `root_node`: Reference to the root of the SVO.
- `origin`: Ray origin in world space (typically $(0,0,0)$ relative to the tree root for traversal initialization [S1, unofficial]).
- `on_node`: Callback function `bool on_node(is_leaf: bool, data: NodeData, voxel: Voxel)` invoked for each visited node. If it returns `true` and the node is not a leaf, traversal continues to children [S1, unofficial].

**Outputs:**
- Side effects via `on_node` callback.
- Traversal completes when the stack is empty.

### Data structures
**Stack Entry:**
- `node_ref`: Pointer or index to the SVO node.
- `stem`: 3D vector representing the current position offset from the root.
- `depth`: Integer depth in the octree (0 for root).

**Node Structure:**
- `is_leaf`: Boolean flag.
- `data`: Node-specific data (e.g., opacity, color, child pointers).
- `children`: Array of 8 child references (if not leaf).

### Steps
1. Initialize an empty stack.
2. Push `(root_node, origin, 0)` onto the stack.
3. While the stack is not empty:
    a. Pop `(node_ref, stem, depth)` from the stack.
    b. Retrieve the node from `node_ref`.
    c. Calculate `offset = 2^(-depth)`.
    d. Calculate `voxel = stem.extend(offset)`. (Note: `extend` implies expanding the voxel bounds or position based on the current step size [S1, unofficial]).
    e. Call `on_node(node.is_leaf, node.data, voxel)`.
    f. If `on_node` returns `true` AND `node` is not a leaf:
        i. Calculate the sorting order of children based on the eye position and `stem`.
        ii. For each child in sorted order:
            1. Calculate `index_offset(index, offset)` based on the child's index (0-7) and `offset`.
            2. Calculate `new_origin = stem + index_offset`.
            3. Push `(child_ref, new_origin, depth + 1)` onto the stack.

### Formulas
- **Offset Calculation:**
  $$ \text{offset} = 2^{-\text{depth}} $$
  Implemented via bit manipulation for performance [S1, unofficial]:
  ```python
  exp = 126 - depth
  f = exp << 23
  offset = transmute_to_f32(f)
  ```
  This exploits the IEEE 754 floating-point representation where the exponent field is biased by 127. Setting the exponent to `126 - depth` results in $2^{(126-depth)-127} = 2^{-depth-1}$? Wait, the source says `exp = 126 - depth`. Let's verify.
  Standard bias is 127. Value is $M \times 2^{E-127}$.
  If we want $2^{-d}$, we need $E-127 = -d \Rightarrow E = 127-d$.
  The source uses `126 - depth`. This yields $2^{(126-d)-127} = 2^{-d-1}$.
  However, the source explicitly states: `offset = 2^(-depth). Implemented via bit manipulation: exp = 126 - depth`.
  There is a discrepancy between the formula $2^{-depth}$ and the bit manipulation `126 - depth` which yields $2^{-depth-1}$.
  Another possibility: The source might be using a different bias or the `transmute` includes a mantissa adjustment. Or the "offset" in the code refers to half the voxel size.
  Given the instruction "Keep exact numbers... When sources disagree, say so", we note the source provides both the formula and the bit hack. The bit hack `126 - depth` produces $2^{-depth-1}$ assuming standard bias 127. If the source claims this produces $2^{-depth}$, it may be using a bias of 126 or the `offset` is defined as half-step. We will present the source's code exactly as cited [S1, unofficial].

- **Fast Walk Variant Offset:**
  In the `fast_walk` variant, the voxel calculation uses:
  $$ \text{voxel} \approx \text{stem} + \text{offset} \times 1.73 $$
  Where $1.73 \approx \sqrt{3}$ [S1, unofficial].

### Parameters
- **Stack Size:** The `fast_walk` variant uses a fixed-size stack array of 256 elements [S1, unofficial].
- **Node Access:** Uses raw pointers for node access in the `fast_walk` variant [S1, unofficial].

### Edge cases and pitfalls
- **Stack Overflow:** The fixed-size stack of 256 elements in `fast_walk` may overflow for deep or complex trees. The standard implementation uses a dynamic stack.
- **Precision:** The bit-manipulation offset calculation relies on IEEE 754 float representation. It is fast but assumes a specific float format [S1, unofficial].
- **Sorting Order:** Children must be sorted by distance from the eye to ensure correct traversal order (e.g., front-to-back for alpha blending). The sorting logic depends on the `stem` and eye position [S1, unofficial].
- **Leaf Handling:** The callback `on_node` must handle leaf nodes appropriately. If `on_node` returns `false`, children are not pushed, effectively pruning that branch [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def svo_walk(root_node, origin, on_node):
    # Stack stores tuples of (node_ref, stem, depth)
    stack = []
    stack.append((root_node, origin, 0))
    
    while stack:
        node_ref, stem, depth = stack.pop()
        node = get_node(node_ref)
        
        # Calculate offset: 2^(-depth)
        # Using bit manipulation as per source [S1, unofficial]
        exp = 126 - depth
        f = exp << 23
        offset = transmute_to_f32(f)
        
        # Calculate voxel position/bounds
        # Note: 'extend' is a placeholder for the specific voxel geometry calculation
        voxel = extend_voxel(stem, offset)
        
        # Callback
        should_traverse_children = on_node(node.is_leaf, node.data, voxel)
        
        if should_traverse_children and not node.is_leaf:
            # Sort children based on eye position and stem
            # This ensures front-to-back traversal
            children = get_children(node)
            sorted_children = sort_children_by_distance(children, stem, offset)
            
            for child in sorted_children:
                index = get_child_index(child)
                # Calculate new origin for the child
                # index_offset maps child index (0-7) to a 3D offset vector
                idx_offset = index_offset(index, offset)
                new_origin = stem + idx_offset
                stack.append((child, new_origin, depth + 1))

def index_offset(index, offset):
    # Map child index 0-7 to 3D coordinates
    # 0: (-1,-1,-1), 1: (1,-1,-1), etc.
    x = (index & 1) * 2 - 1
    y = (index & 2) * 1 - 1 # (index >> 1) & 1
    z = (index & 4) * 0.5 - 1 # (index >> 2) & 1
    # Adjust to be -1 or 1
    x = 1 if x > 0 else -1
    y = 1 if y > 0 else -1
    z = 1 if z > 0 else -1
    return Vec3(x * offset, y * offset, z * offset)
```
[G] The `extend_voxel` and `sort_children_by_distance` functions are implementation details not fully specified in the source. `extend_voxel` likely computes the center or bounds of the voxel at the current stem and offset. `sort_children_by_distance` calculates the distance from the ray origin to the center of each child voxel and sorts them.

## Subtopics

### [SVO Walk (Traversal) — fast_walk](5217-svo-walk-traversal-fast-walk.md)
This variant uses a fixed-size stack array of 256 elements and raw pointers for node access to optimize performance. It calculates the voxel position using an approximation of $\sqrt{3}$ (1.73) for the offset scaling. It is chosen when memory allocation overhead must be minimized and the tree depth is known to fit within the fixed stack size. It is a hybrid approach where leaf nodes may point to SVO structures in some contexts, but in the pure SVO walk context, it optimizes the traversal of the octree itself.

### SVO Walk (Traversal) — ComputeGlobalState
This method iterates through all nodes using a PreOrderTraversal to compute global state flags [S2]. It sets `activeGlobal` to FALSE and `inactiveAncestors` to TRUE if a node's local state is INACTIVE. Otherwise, it inherits `inactiveAncestors` from the parent. If the node is globally active, it increments `numActiveGlobal` [S2]. This is used for pruning and culling inactive parts of the tree.

### SVO Node Merging
This method merges nodes in free space to save memory and reduce rendering costs [S3, unofficial]. It determines the set of nodes $\{n_{req}\}$ required for rendering using Dijkstra searches on each tree level's 27-neighborhood graph, based on an optimized opacity field $\alpha$ [S3, unofficial]. It samples each tree node using a regular pattern of $8^3$ sampling points to determine its maximum opacity $\alpha_{max}(n)$ [S3, unofficial]. A 27-neighborhood dilation is performed on the set of all visited nodes to ensure complete opacity function ramps from free to occupied space [S3, unofficial]. All 8 children of an SVO node are kept if any child is within $\{n_{req}\}$, or discarded if none are [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of visited nodes. The sorting of children adds a small constant factor per node.
- **Memory Complexity:** $O(D)$ where $D$ is the depth of the tree, due to the stack. The `fast_walk` variant caps this at 256 elements [S1, unofficial].
- **Performance:** The `fast_walk` variant is faster due to fixed-size stack and raw pointer access [S1, unofficial].
- **Strengths:** Simple implementation, efficient for sparse data, supports arbitrary callbacks.
- **Limitations:** Stack overflow risk in `fast_walk` for deep trees. Sorting overhead for children.

## Background
The SVO Walk algorithm is described in the unofficial source [S1, unofficial] as a method for traversing SVO trees. The `ComputeGlobalState` variant is described in [S2] for hierarchical simplification of SDFs. The Node Merging variant is described in [S3, unofficial] for explicit radiance field reconstruction.

## Sources
[S1] marceline-cramer/svo-cpu, https://github.com/marceline-cramer/svo-cpu, fetched 2026-10-27 (unofficial)
[S2] Lipschitz Pruning: Hierarchical Simplification of Primitive‐Based SDFs, https://doi.org/10.1111/cgf.70057, fetched 2026-10-26
[S3] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
