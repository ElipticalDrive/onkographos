# Sparse Voxel Octree Node Structure

Also called: SVONode, SparseVoxelOctreeNode struct

## Overview
The Sparse Voxel Octree (SVO) Node Structure defines the memory layout and connectivity of a node within a sparse voxel octree, storing spatial position, size, parent/child links, leaf status, and directional neighbor links [S2, unofficial]. It solves the problem of efficiently representing sparse 3D data by dynamically splitting leaves and merging identical children, thereby reducing memory overhead for uniform regions compared to static octrees [S1, unofficial]. Unlike sibling [Octree Voxel Storage](6922-octree-voxel-storage.md) which focuses on the data payload, or [Octree Memory Size Calculation](11035-octree-memory-size-calculation.md) which estimates footprint, this structure defines the fundamental unit of traversal and spatial indexing [S1, S2, S4, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: A target 3D position (integer coordinates), a data value $T$, and a minimum dimension parameter $min\_dimension$ [S1, unofficial].
- **Outputs**: An updated tree structure where the data is stored in the appropriate leaf node, or a reference to the node containing the data [S1, unofficial].

### Data Structures
Two primary structural definitions exist in the literature, targeting different hardware architectures [S1, S3, S4, unofficial].

**Variant 1: Generic/Recursive Node (CPU-friendly)**
Defined in [S1, unofficial], this structure uses recursive pointers and bounds.
- `Node<T>` struct:
  - `ty`: `NodeType<T>` enum.
  - `bounds`: `Bounds`, an array of two `Vector3<u32>` representing the inclusive lower bound and exclusive upper bound of the node's spatial extent [S1, unofficial].
  - `children`: Array of 8 `Box<Option<Node<T>>>` [S1, unofficial].
- `NodeType<T>` enum:
  - `Leaf(T)`: Stores the data $T$ [S1, unofficial].
  - `Internal`: Marks a split node (has children) [S1, unofficial].
  - `Simplified`: Marks a compressed node (children cleared, marked as leaf) [S1, unofficial].
- `Octant` enum: Maps 8 spatial subdivisions to integers 0-7 [S1, unofficial].
  - 0: LeftRearBase, 1: RightRearBase, 2: LeftRearTop, 3: RightRearTop, 4: LeftFrontBase, 5: RightFrontBase, 6: LeftFrontTop, 7: RightFrontTop [S1, unofficial].
- `Bounds`: Array `[min: Vector3<u32>, max: Vector3<u32>]` [S1, unofficial].

**Variant 2: Flat/Index-based Node (GPU-friendly)**
Defined in [S3, unofficial] and described in [S4, unofficial], this structure uses integer indices for links to support texture/constant memory storage.
- `SVONode` struct:
  - `sLeaf`: `bool` (default `true`). Indicates if the node is a leaf [S3, unofficial].
  - `origin`: `Eigen::Vector3f` (or `UVec3` in [S2, unofficial]). The spatial position (min corner) [S3, unofficial].
  - `width`: `float` (or `u32` in [S2, unofficial]). The spatial extent (size) of the node [S3, unofficial].
  - `parent`: `unsigned int` (default `UINT_MAX`). Index of the parent node [S3, unofficial].
  - `childs`: Array of 8 `unsigned int` (default `UINT_MAX`). Indices of the 8 children [S3, unofficial].
  - `neighbors`: Array of 27 `unsigned int` (default `UINT_MAX`). Indices of neighbor nodes in a 3x3x3 grid centered on the node [S3, unofficial].
- Note: [S2, unofficial] uses `SparseVoxelOctreeNode` with `position (UVec3)`, `size (u32)`, `parent (Option<SparseVoxelOctreeLink>)`, `first_child (Option<SparseVoxelOctreeLink>)`, `is_leaf (bool)`, and `neighbors ([Option<SparseVoxelOctreeLink>; 6])`. The 6-link version stores only face-adjacent neighbors, while the 27-link version stores all adjacent nodes including edges and corners [S2, unofficial].

### Numbered Steps

#### 1. Insertion
Inserts data $T$ at position $P$ into the octree rooted at $R$ with minimum dimension $min\_dimension$ [S1, unofficial].

1. Check if $P$ is within the bounds of the current node [S1, unofficial].
2. If the current node is a leaf:
   - If the node's dimension $D \le min\_dimension$:
     - Store $T$ in the leaf. If data already exists, overwrite it [S1, unofficial].
     - Return success.
   - If $D > min\_dimension$:
     - Split the leaf into 8 children.
     - Copy existing leaf data to all children except the target octant, which receives the new data [S1, unofficial].
     - Mark current node as `Internal`.
     - Proceed to step 3 with the appropriate child [S1, unofficial].
3. If the current node is `Internal`:
   - Compute the target child index (octant) for position $P$ (see Formula 1) [S1, unofficial].
   - If the child at that index does not exist:
     - Create a new leaf node for that child.
     - Initialize its bounds (see Formula 2).
     - Store $T$ in the new leaf.
     - Return success.
   - If the child exists:
     - Recursively call Insert on the child node [S1, unofficial].

#### 2. Child Selection (Octant Calculation)
Determines which of the 8 children contains position $P$ [S1, unofficial].

1. Calculate half-dimension: $d_{half} = D / 2$ [S1, unofficial].
2. Calculate midpoint: $M = P_{min} + (d_{half}, d_{half}, d_{half})$ [S1, unofficial].
3. Determine octant $O$ by comparing $P$ to $M$ using vector difference [S1, unofficial].
   - $V_O.x = ((O >> 0) \& 1) \cdot d_{half}$ [S1, unofficial].
   - $V_O.y = ((O >> 1) \& 1) \cdot d_{half}$ [S1, unofficial].
   - $V_O.z = ((O >> 2) \& 1) \cdot d_{half}$ [S1, unofficial].

#### 3. Bounds Calculation
Computes the spatial extent of a child node [S1, unofficial].

1. Let $P_{min}$ be the parent's minimum position [S1, unofficial].
2. Let $d_{half}$ be the child's dimension.
3. Let $O$ be the octant index.
4. Calculate offset vector $V_O$ based on $O$ (see Step 2) [S1, unofficial].
5. Child's min position: $C_{min} = P_{min} + V_O$ [S1, unofficial].
6. Child's max position: $C_{max} = C_{min} + (d_{half}, d_{half}, d_{half})$ [S1, unofficial].

#### 4. Simplification (Merge)
Reduces memory by merging identical children into a single leaf [S1, unofficial].

1. Iterate over all 8 children of the current node [S1, unofficial].
2. If any child is missing (null) and the node is marked `Internal`, return false (cannot simplify) [S1, unofficial].
3. If any child is not a leaf, return false [S1, unofficial].
4. Collect the data $T_i$ from all 8 children [S1, unofficial].
5. If all $T_i$ are identical:
   - Set current node type to `Leaf(T_i)`.
   - Clear the children array (free memory) [S1, unofficial].
   - Return true.
6. Otherwise, return false [S1, unofficial].

#### 5. Level of Detail (Downsampling)
Compresses the tree by selecting the most frequent data value among leaves [S1, unofficial].

1. Iterate over all 8 children.
2. If any child is missing or is not a leaf, return immediately (preserve tree integrity) [S1, unofficial].
3. If a child is a leaf, collect its data $T_i$ into an array [S1, unofficial].
4. If a child is not a leaf, recursively call `lod()` on that child [S1, unofficial].
5. Count the frequency of each unique data value in the collected array [S1, unofficial].
6. Sort values by frequency descending.
7. Select the most frequent value $T_{mode}$.
8. Set current node type to `Leaf(T_{mode})`.
9. Clear the children array [S1, unofficial].

### Formulas

**Formula 1: Octant Index from Position**
$$ O = \lfloor \frac{P_x - P_{min,x}}{d_{half}} \rfloor + 2 \lfloor \frac{P_y - P_{min,y}}{d_{half}} \rfloor + 4 \lfloor \frac{P_z - P_{min,z}}{d_{half}} \rfloor $$
Where $P$ is the target position, $P_{min}$ is the node's minimum corner, and $d_{half}$ is half the node's dimension [S1, unofficial].

**Formula 2: Child Bounds**
$$ C_{min} = P_{min} + V_O $$
$$ C_{max} = C_{min} + (d_{half}, d_{half}, d_{half}) $$
Where $V_O$ is the offset vector derived from the bits of the octant index $O$ [S1, unofficial].

### Parameters
- `min_dimension`: `u32`. The minimum spatial extent (in voxels/units) for a leaf node. Controls tree depth and granularity. Typical value: 1 [S1, unofficial].
- `octree_depth`: `u32`. Maximum depth of the tree. Determined by initial dimension $D_{root}$ such that $D_{root} = 2^{depth}$ [S4, unofficial].
- `leaf_capacity`: `u32`. Average number of primitives (e.g., triangles) stored per leaf. Typical value: 6 [S4, unofficial].

### Edge Cases and Pitfalls
- **Missing Children in Simplify**: If a node is marked `Internal` but has missing children (null pointers/indices), `simplify()` must immediately return false. This prevents invalid compression where a "leaf" would represent a sparse region incorrectly [S1, unofficial].
- **Non-Leaf Children in LOD**: `lod()` must return early without modifying the node if any child is missing, but recursively processes non-leaf children to preserve tree integrity during downsampling [S1, unofficial].
- **Precision**: When using floating-point origins/widths ([S3, unofficial]), ensure consistent rounding when converting between voxel indices and world coordinates to avoid gaps or overlaps [S4, unofficial].
- **Boundary Checks**: Insertion must strictly check if the position is within the root's bounds to avoid out-of-bounds access [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Variant 1: Generic Recursive Node (Python-like)

class Vector3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

class Node:
    def __init__(self, bounds_min, bounds_max):
        self.bounds = [bounds_min, bounds_max]
        self.children = [None] * 8
        self.ty = "Leaf"
        self.data = None

    def dimension(self):
        return self.bounds[1].x - self.bounds[0].x

    def min_position(self):
        return self.bounds[0]

    def contains(self, position):
        return (self.bounds[0].x <= position.x < self.bounds[1].x and
                self.bounds[0].y <= position.y < self.bounds[1].y and
                self.bounds[0].z <= position.z < self.bounds[1].z)

    def is_leaf(self):
        return self.ty == "Leaf"

    def insert(self, position, data, min_dimension):
        if not self.contains(position):
            raise ValueError("Position out of bounds")

        if self.is_leaf():
            dim = self.dimension()
            if dim <= min_dimension:
                self.data = data
                return
            else:
                # Determine target octant before splitting
                half = dim // 2
                min_pos = self.min_position()
                target_octant = (1 if position.x >= min_pos.x + half else 0) + \
                                (2 if position.y >= min_pos.y + half else 0) + \
                                (4 if position.z >= min_pos.z + half else 0)
                self._split(target_octant)

        # Now Internal
        child_idx = self._get_octant(position)
        if self.children[child_idx] is None:
            self.children[child_idx] = self._create_child(child_idx)
        self.children[child_idx].insert(position, data, min_dimension)

    def _split(self, target_octant):
        self.ty = "Internal"
        dim = self.dimension()
        half = dim // 2
        min_pos = self.min_position()
        existing_data = self.data

        for i in range(8):
            child_min = Vector3(
                min_pos.x + (i & 1) * half,
                min_pos.y + ((i >> 1) & 1) * half,
                min_pos.z + ((i >> 2) & 1) * half
            )
            child_max = Vector3(child_min.x + half, child_min.y + half, child_min.z + half)
            child = Node(child_min, child_max)
            child.ty = "Leaf"
            # Copy existing data to all children except the target octant
            if existing_data is not None and i != target_octant:
                child.data = existing_data
            self.children[i] = child

    def _get_octant(self, position):
        dim = self.dimension()
        half = dim // 2
        min_pos = self.min_position()
        x_bit = 1 if position.x >= min_pos.x + half else 0
        y_bit = 2 if position.y >= min_pos.y + half else 0
        z_bit = 4 if position.z >= min_pos.z + half else 0
        return x_bit + y_bit + z_bit

    def _create_child(self, idx):
        dim = self.dimension()
        half = dim // 2
        min_pos = self.min_position()
        child_min = Vector3(
            min_pos.x + (idx & 1) * half,
            min_pos.y + ((idx >> 1) & 1) * half,
            min_pos.z + ((idx >> 2) & 1) * half
        )
        child_max = Vector3(child_min.x + half, child_min.y + half, child_min.z + half)
        node = Node(child_min, child_max)
        node.ty = "Leaf"
        return node

    def simplify(self):
        if self.ty != "Internal":
            return False
        data = None
        for child in self.children:
            if child is None:
                return False
            if child.ty != "Leaf":
                return False
            if data is None:
                data = child.data
            elif child.data != data:
                return False
        if data is not None:
            self.ty = "Leaf"
            self.data = data
            self.children = [None] * 8
            return True
        return False

    def lod(self):
        if self.ty != "Internal":
            return
        all_data = []
        for child in self.children:
            if child is None:
                return
            if child.ty == "Leaf":
                all_data.append(child.data)
            else:
                child.lod()
        if not all_data:
            return
        counts = {}
        for d in all_data:
            counts[d] = counts.get(d, 0) + 1
        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        if sorted_counts:
            self.ty = "Leaf"
            self.data = sorted_counts[0][0]
            self.children = [None] * 8

# Variant 2: Flat Index-based Node (C++-like logic adapted to Python)

UINT_MAX = 4294967295

class FlatSVONode:
    def __init__(self, origin, width):
        self.sLeaf = True
        self.origin = origin
        self.width = width
        self.parent = UINT_MAX
        self.childs = [UINT_MAX] * 8
        self.neighbors = [UINT_MAX] * 27
        self.data = None

    def contains(self, position):
        return (self.origin.x <= position.x < self.origin.x + self.width and
                self.origin.y <= position.y < self.origin.y + self.width and
                self.origin.z <= position.z < self.origin.z + self.width)

    def insert_flat(self, position, data, min_dimension, nodes_array):
        if not self.contains(position):
            raise ValueError("Position out of bounds")

        if self.sLeaf:
            if self.width <= min_dimension:
                self.data = data
                return
            else:
                half = self.width // 2
                min_pos = self.origin
                target_octant = (1 if position.x >= min_pos.x + half else 0) + \
                                (2 if position.y >= min_pos.y + half else 0) + \
                                (4 if position.z >= min_pos.z + half else 0)
                self._split_flat(target_octant, nodes_array)

        # Now Internal
        child_idx = self._get_octant_flat(position)
        if self.childs[child_idx] == UINT_MAX:
            self.childs[child_idx] = self._create_child_flat(child_idx, nodes_array)
        
        nodes_array[self.childs[child_idx]].insert_flat(position, data, min_dimension, nodes_array)

    def _split_flat(self, target_octant, nodes_array):
        self.sLeaf = False
        half = self.width // 2
        min_pos = self.origin
        existing_data = self.data

        for i in range(8):
            child_min = Vector3(
                min_pos.x + (i & 1) * half,
                min_pos.y + ((i >> 1) & 1) * half,
                min_pos.z + ((i >> 2) & 1) * half
            )
            child = FlatSVONode(child_min, half)
            child.sLeaf = True
            if existing_data is not None and i != target_octant:
                child.data = existing_data
            nodes_array.append(child)
            self.childs[i] = len(nodes_array) - 1

    def _get_octant_flat(self, position):
        half = self.width // 2
        min_pos = self.origin
        x_bit = 1 if position.x >= min_pos.x + half else 0
        y_bit = 2 if position.y >= min_pos.y + half else 0
        z_bit = 4 if position.z >= min_pos.z + half else 0
        return x_bit + y_bit + z_bit

    def _create_child_flat(self, idx, nodes_array):
        half = self.width // 2
        min_pos = self.origin
        child_min = Vector3(
            min_pos.x + (idx & 1) * half,
            min_pos.y + ((idx >> 1) & 1) * half,
            min_pos.z + ((idx >> 2) & 1) * half
        )
        child = FlatSVONode(child_min, half)
        child.sLeaf = True
        nodes_array.append(child)
        return len(nodes_array) - 1
```

## Subtopics

### [Sparse Voxel Octree Neighbor Construction](21317-sparse-voxel-octree-neighbor-construction.md)
This method computes adjacency relationships (neighbors) for nodes in a Sparse Voxel Octree (SVO) on the GPU, enabling efficient traversal and meshing by linking sibling and cousin nodes. It differs from CPU-based approaches by utilizing parallel CUDA kernels and Morton code lookup tables to resolve spatial adjacency, avoiding expensive geometric intersection tests.

### [VDB LeafNode Structure](22348-vdb-leafnode-structure.md)
The VDB LeafNode is the lowest-level block of a VDB grid, residing at a fixed tree depth and tiling index space into nonoverlapping subdomains. It serves as the fundamental unit for storing voxel data, encoding both the active voxel topology and the numerical values in a self-contained manner. Unlike internal nodes, LeafNodes do not require references to parent nodes to determine global coordinates, as the global origin is embedded directly within the node's flags. This design minimizes memory overhead and simplifies coordinate derivation for volume rendering and simulation.

### [VDB RootNode Structure](22350-vdb-rootnode-structure.md)
The VDB RootNode is the topmost, sparse, and dynamically resizable node in a Sparse Voxel Octree (VDB) structure, serving as the entry point for all tree operations. It solves the problem of supporting unbounded grid domains with minimal memory overhead by using a hash map to store child pointers or tile values, distinguishing it from fixed-domain internal nodes. Unlike sibling [Sparse Voxel Octree Neighbor Construction](21317-sparse-voxel-neighbor-construction.md) which focuses on connectivity, or [VDB LeafNode Structure](22348-vdb-leafnode-structure.md) which stores dense data, the RootNode provides the top-level sparse index for unbounded domains.

### Octree Memory Layout and Storage
This variant focuses on the storage optimization of the SVO for GPU rendering. The octree is stored in texture memory for caching, with lookup tables in constant memory and triangles/boxes in texture memory [S4, unofficial]. Each node stores 4 integers (32-bit) plus one integer for each neighbor. With an average of 7 neighbors per cell, the average storage is 44 bytes per cell [S4, unofficial]. The tree depth varies by model: 11 for Dragon, 10 for Armadillo, and 8 for Bunny [S4, unofficial]. The regularity constraint increases leaf count by 20-33% compared to unconstrained trees [S4, unofficial].

## Operating characteristics
- **Time Complexity**:
  - Insertion: $O(\log N)$ where $N$ is the number of voxels, proportional to the tree depth [S1, unofficial].
  - Traversal: Depends on the number of nodes visited. For ray tracing, it is proportional to the number of empty nodes skipped plus the number of leaf nodes intersected [S4, unofficial].
  - Simplification/LOD: $O(1)$ per node due to the constant 8 children [S1, unofficial].
- **Memory Complexity**:
  - Internal nodes: 4 integers + neighbor indices [S4, unofficial].
  - Average memory per cell: 44 bytes (4 integers for structure + 7 neighbor indices) [S4, unofficial].
  - Leaf nodes: Store data (e.g., triangle indices) [S4, unofficial].
- **Measured Performance**:
  - Hardware: NVIDIA GTX 980 GPU, Intel Core i7 3770 CPU [S4, unofficial].
  - Resolution: 1024x1024 image [S4, unofficial].
  - Leaf counts (constrained): Dragon 1144k, Armadillo 454k, Bunny 83k [S4, unofficial].
  - Average triangles per leaf: 6 [S4, unofficial].
- **Strengths**:
  - Efficient memory usage for sparse data [S1, S4, unofficial].
  - Fast traversal due to neighbor links and texture caching [S4, unofficial].
  - Dynamic simplification reduces memory for uniform regions [S1, unofficial].
- **Limitations**:
  - Regularity constraints increase leaf count and memory usage by 20-33% [S4, unofficial].
  - Neighbor construction requires additional memory [S4, unofficial].
  - Splitting and merging operations can be costly if done frequently [S1, unofficial].
- **When to Use**:
  - Real-time ray tracing of complex meshes [S4, unofficial].
  - Volume rendering of sparse data [S1, unofficial].
- **When Not to Use**:
  - Dense, uniform data where a simple grid is more efficient [S1, S4, unofficial].
  - Applications requiring frequent structural updates without simplification [S1, unofficial].

## Background
The Sparse Voxel Octree (SVO) node structure originated from the need to efficiently render complex 3D scenes using ray tracing. The concept of using octrees for ray tracing dates back to the 1980s, but the specific "Sparse Voxel Octree" terminology and structure for real-time rendering were popularized in the 2010s. The implementation details in [S1, S2, S3, unofficial] reflect modern C++ and CUDA implementations for GPU acceleration. The neighbor construction and memory layout optimizations described in [S4, unofficial] are based on research into high-performance ray tracing on GPUs, specifically targeting the GTX 980 architecture. The VDB variants ([S1, unofficial]) are derived from the OpenVDB library, originally developed by DreamWorks Animation for visual effects.

## Sources
[S1] Adam-Gleave/svo-rs, https://github.com/Adam-Gleave/svo-rs, fetched 2026-10-26 (unofficial)
[S2] mkmarek/svo-rs, https://github.com/mkmarek/svo-rs, fetched 2026-10-26 (unofficial)
[S3] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)
[S4] Lancer de rayons dans un octree., https://hal.science/hal-01281450v2, fetched 2026-10-25 (unofficial)
