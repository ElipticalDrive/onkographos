# Naive Octree Node Representation

Also called: Branch Tree Node, Direct Memory Octree Node, Pointer-based Octree Node

## Overview
The Naive Octree Node Representation is a direct memory layout for hierarchical spatial partitioning where each node explicitly stores pointers to its eight children and metadata for leaf status [S1, unofficial]. It differs from compressed variants like [Bitmask Leaf Compression](3603-bitmask-leaf-compression.md) by retaining explicit node structures for all levels, and from [Octree Data Structure Layout](4518-octree-data-structure-layout.md) by defining the fundamental node unit rather than the container class [S1, unofficial].

## How it works
**Inputs:** A voxel value $v$ with position $p=(x,y,z)$ and an existing octree $o$ (or null for root creation) [S1, unofficial].
**Outputs:** An updated octree $o$ with the voxel inserted or retrieved [S1, unofficial].

**Data Structures:**
The core unit is the `Node` structure. Its layout depends on the implementation variant, but the canonical naive representation is defined as [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct Node {
    Node * children[8]; // Array of 8 child pointers
    int8_t voxelColorIndex; // Leaf value (if isLeaf is true)
    bool isLeaf; // Flag indicating if this node is a leaf
};
```
On a 64-bit processor, this structure occupies 72 Bytes (8 pointers × 8 bytes + 1 byte + 1 byte bool + 62 bytes padding/alignment) [S1, unofficial]. On a 32-bit processor, it occupies 40 Bytes [S1, unofficial].

Alternative implementations exist:
1.  **Discriminated Union:** Uses a `bool isLeaf` and a union containing either `T value` or `Node<T> *children[8]` [S4, unofficial]. Size overhead is 1 byte for the flag plus ~7 bytes padding on 64-bit platforms [S4, unofficial].
2.  **Inheritance:** Uses C++ inheritance with `Internal<T>` (containing children) and `Leaf<T>` (containing value) inheriting from a base `Node<T>` [S4, unofficial]. This adds a vtable pointer (8 bytes on 64-bit) and potential virtual function overhead [S4, unofficial].
3.  **Single Type:** A single class contains both `T value` and `Node<T> *children[8]`, deducing leaf status by checking if `children[0]` is null [S4, unofficial]. This is redundant in memory compared to the union approach [S4, unofficial].

**Algorithm Steps:**
The following pseudocode implements the canonical recursive insertion and retrieval, based on [S3, unofficial]. It assumes a `GetChildIndex` function maps $(x,y,z)$ to an integer $0..7$ and a `TryCollapse` function checks if all 8 children are identical leaves to merge them [S3, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OctreeNode:
    def __init__(self, depth, is_leaf=True, value=0, center_x=0, center_y=0, center_z=0):
        """
        Initialize a node.
        :param depth: Current depth in the octree (0 is base case/leaf).
        :param is_leaf: True if this node stores a value directly.
        :param value: The voxel value (uint32_t) if leaf.
        :param center_x/y/z: Center coordinates for child offset calculation.
        """
        self.depth = depth
        self.is_leaf = is_leaf
        self.value = value
        self.children = None # Array of 8 OctreeNode pointers
        self.center_x = center_x
        self.center_y = center_y
        self.center_z = center_z

    def init_children(self):
        """
        Allocate 8 child nodes and initialize their coordinates.
        Called when a leaf node needs to branch.
        """
        child_depth = self.depth - 1
        child_size = 1 << child_depth  # 2^child_depth
        
        # Base coordinates for the first child (index 0)
        base_x = self.center_x - child_size
        base_y = self.center_y - child_size
        base_z = self.center_z - child_size
        
        self.children = [None] * 8
        
        # Offsets for the 8 children: (dx, dy, dz) where dx,dy,dz are 0 or child_size
        offsets = [
            (0, 0, 0), (child_size, 0, 0), (0, child_size, 0), (child_size, child_size, 0),
            (0, 0, child_size), (child_size, 0, child_size), (0, child_size, child_size),
            (child_size, child_size, child_size)
        ]
        
        for i in range(8):
            dx, dy, dz = offsets[i]
            # Initialize child as a leaf with value 0
            self.children[i] = OctreeNode(
                depth=child_depth,
                is_leaf=True,
                value=0,
                center_x=base_x + dx + child_size,
                center_y=base_y + dy + child_size,
                center_z=base_z + dz + child_size
            )

    def set_voxel(self, x, y, z, value):
        """
        Insert or update a voxel value at position (x, y, z).
        """
        # Base case: Depth 0 is the leaf level; recursion stops here [S3, unofficial]
        if self.depth == 0:
            self.value = value
            return

        # If currently a leaf and the value is the same, no change needed
        if self.is_leaf and self.value == value:
            return

        # If currently a leaf but value differs or we need to branch, expand
        if self.is_leaf:
            # Copy current value to all new children to maintain consistency
            self.init_children()
            for child in self.children:
                child.value = self.value
            self.is_leaf = False

        # Compute which child contains the point (x, y, z)
        child_index = self.get_child_index(x, y, z)
        
        # Recurse into the child
        self.children[child_index].set_voxel(x, y, z, value)
        
        # Optional: Collapse if children become uniform
        self.try_collapse()

    def get_value(self, x, y, z):
        """
        Retrieve the voxel value at position (x, y, z).
        """
        if self.is_leaf:
            return self.value
        
        child_index = self.get_child_index(x, y, z)
        return self.children[child_index].get_value(x, y, z)

    def get_child_index(self, x, y, z):
        """
        Determine the index (0-7) of the child containing (x, y, z).
        """
        # [G] Standard implementation: check signs relative to center
        idx = 0
        if x >= self.center_x: idx |= 4
        if y >= self.center_y: idx |= 2
        if z >= self.center_z: idx |= 1
        return idx

    def try_collapse(self):
        """
        Check if all 8 children are identical leaves. If so, merge them into this node.
        """
        if self.children is None:
            return
        
        first_child = self.children[0]
        if not first_child.is_leaf:
            return
            
        common_value = first_child.value
        for child in self.children[1:]:
            if not child.is_leaf or child.value != common_value:
                return
        
        # Collapse
        self.value = common_value
        self.is_leaf = True
        self.children = None
```

**Parameters:**
*   **Memory Cost:** 72 Bytes per node on 64-bit systems; 40 Bytes on 32-bit systems [S1, unofficial].
*   **Leaf Brick Size (Variant):** In optimized variants like [Octree Brick](2354-sparse-voxel-octree-with-bricks.md), leaf nodes may store bricks of side-length $M$ (typically $16^3$ to $81^3$) instead of single voxels [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Depth 0 Base Case:** Recursion must stop at depth 0; attempting to recurse below depth 0 is prevented by the explicit `depth == 0` check in `SetVoxel` [S3, unofficial].
*   **Undefined Behavior in Union Optimization:** If `sizeof(value)` is less than `sizeof(children)` by at least `sizeof(Node<T>*)`, the `isLeaf` flag can be omitted by prepending a null pointer to the value and checking if `children[0] == nullptr`, but this is technically undefined behavior in C++ [S4, unofficial].
*   **Shift Sensitivity:** The number of internal nodes depends on the exact location of the octree relative to the data, not just density; shifting the octree can change memory requirements [S5, unofficial].

## Subtopics

### [Bitmask Leaf Compression](3603-bitmask-leaf-compression.md)
Bitmask Leaf Compression eliminates explicit leaf nodes at the deepest level by packing their voxel data into a single integer field within their parent node. It solves the excessive memory overhead of naive octree representations, where storing explicit leaf nodes causes the memory cost factor $mc$ to approach 8 for deep trees. By removing the leaf node structure entirely, it reduces the memory cost factor $mc$ from 8 to 1 for the deepest level. Choose this when memory bandwidth is the primary bottleneck and leaf nodes are uniformly dense.

### [Octree Data Structure Layout](4518-octree-data-structure-layout.md)
This article defines the memory layout and class structure for a naive octree representation, organizing hierarchical volumetric data in contiguous memory while maintaining bounding box metadata and voxel attributes. It differs from its parent [Naive Octree Node Representation](2445-naive-octree-node-representation.md) by explicitly defining the container class fields (`min`, `max`, `size`, `gridlength`) and the storage mechanism (`std::vector<Node>`), and it differs from its sibling [Bitmask Leaf Compression](3603-bitmask-leaf-compression.md) by storing full node structures rather than compressing leaf status into bitmasks.

### Discriminated Union Node Storage
A method using a union to store either leaf data or child pointers in the same memory space, distinguished by a boolean flag [S4, unofficial]. It has a size overhead of one byte for the boolean flag, plus typically 7 bytes of padding on a 64-bit platform [S4, unofficial]. Speed overhead involves a boolean check to determine which union member is active [S4, unofficial]. Pitfall: If `sizeof(value)` is less than `sizeof(children)` by at least `sizeof(Node<T>*)`, the `isLeaf` flag can be omitted by prepending a null pointer to the value and checking if `children[0] == nullptr`, but this is technically undefined behavior [S4, unofficial].

### Inheritance-based Octree Node Storage
A method of storing octree nodes using C++ inheritance, where a base Node class is inherited by specific Internal (branch) and Leaf classes to distinguish node types [S4, unofficial]. Size overhead is one vtable pointer, typically 8 bytes on a 64-bit platform [S4, unofficial]. Performance overhead exists due to either virtual function calls or `dynamic_cast` operations required to access specific node data [S4, unofficial].

### Single Type Node Storage
A method where a single node type contains both data and child pointers, deducing leaf status by checking if the first child pointer is null [S4, unofficial]. Pitfall: Either the value or the child pointers are redundant, resulting in wasted memory compared to the discriminated union approach [S4, unofficial]. There is no advantage compared to the discriminated union method [S4, unofficial].

### Octree Brick
An adaptive hierarchical structure where each node stores exactly eight pointers to children [S5, unofficial]. Leaf nodes store bricks with eight values [S5, unofficial]. Best for medium sparse data [S5, unofficial]. Leaf brick side-length $M$ is typically between $16^3$ and $81^3$ in test cases, but arbitrarily definable [S5, unofficial]. Pointers are indices into a 1D pointer array, typically using unsigned 4-byte integers [S5, unofficial]. Internal nodes are stored in a node pool and leaf nodes in a brick pool [S5, unofficial]. Access performance is $O(\log(m))$ traversal steps, depending on brick side-length $m$, not the number of elements [S5, unofficial]. Worst-case memory consumption for a single value is $8(\log_2(m) - 1)$ pointers and eight values [S5, unofficial]. Shift sensitivity: The number of internal nodes depends on the exact location of the octree, not just data density [S5, unofficial]. Used by Crassin et al. for volume rendering [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Access performance is $O(\log(m))$ traversal steps, depending on brick side-length $m$, not the number of elements [S5, unofficial].
*   **Memory Complexity:** Each node consumes fixed memory (72 Bytes on 64-bit) [S1, unofficial]. For a full octree of depth $d$, the memory cost factor $mc$ (ratio of total nodes to leaf nodes) approaches 8 [S1, unofficial]. Worst-case memory for a single value in a brick variant is $8(\log_2(m) - 1)$ pointers [S5, unofficial].
*   **Strengths:** Direct pointer access allows fast traversal without complex index calculations [S3, unofficial].
*   **Limitations:** High memory overhead for deep trees due to explicit node allocation [S1, unofficial]; shift-sensitive memory usage [S5, unofficial]; pointer chasing can cause cache misses [S5, unofficial].
*   **When to use:** When implementation simplicity is prioritized over memory efficiency, or when the tree depth is shallow [S3, unofficial].
*   **When not to use:** When memory bandwidth is critical and leaf nodes are dense (use [Bitmask Leaf Compression](3603-bitmask-leaf-compression.md)); when extreme sparsity requires voxel lists [S5, unofficial].

## Background
The naive octree node representation is the foundational structure for sparse voxel octrees [S1, unofficial]. It was used by Crassin et al. for volume rendering, distinguishing between internal nodes (stored in a node pool) and leaf nodes (stored in a brick pool) [S5, unofficial]. The specific struct layout with `children[8]`, `voxelColorIndex`, and `isLeaf` is described in studies on SVO compression efficiency [S1, unofficial]. Variations using unions or inheritance are discussed in general computer science forums regarding efficient node type storage [S4, unofficial].

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S2] planaria/dmc, https://github.com/planaria/dmc, fetched 2026-10-26 (unofficial)
[S3] Maxsimuss/3dTerrainGeneration, https://github.com/Maxsimuss/3dTerrainGeneration, fetched 2026-10-27 (unofficial)
[S4] How to efficiently store different node types of an octree, https://stackoverflow.com/questions/74824238/how-to-efficiently-store-different-node-types-of-an-octree, fetched 2026-10-26 (unofficial)
[S5] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
