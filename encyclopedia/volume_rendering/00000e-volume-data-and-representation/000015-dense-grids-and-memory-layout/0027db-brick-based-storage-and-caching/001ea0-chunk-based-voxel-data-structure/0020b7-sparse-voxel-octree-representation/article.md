# Sparse Voxel Octree Representation

Also called: Basic SVO in rust, Efficient Sparse Voxel Octrees (SVO), Octal tree based voxel representation, Octree Representation, Sparse Voxel Octree (SVO) - Basic Implementation, Sparse Voxel Octrees (SVO), pointer-based sparse octree

## Overview
A Sparse Voxel Octree (SVO) is a hierarchical, multi-resolution data structure that represents volumetric data or geometry as a sparse octree, enabling efficient ray traversal and empty-space skipping [S1, unofficial][S3, S9]. Unlike dense grids or the parent [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md) which relies on fixed-size blocks, SVOs recursively decompose space only where geometry exists, storing only nodes containing active voxels [S2, S3]. It differs from [Pointerless Sparse Voxel Octrees (PSVO)](8749-sparse-voxel-octree-svo.md) by using explicit pointers for faster traversal at the cost of larger node sizes [S3].

## How it works
### Inputs and Outputs
**Input:** A 3D scene defined on a grid of dimensions $N^3$, where $N = 2^m$ for some integer $m \ge 1$ [S3]. Each voxel in the grid has a geometry attribute (active or passive) [S3].
**Output:** An octree structure where internal nodes (INODEs) contain a Child Node Mask (CHNM) and pointers to active children, and leaf nodes (LNODEs) store voxel data or indicate passive status [S2, S3].

### Data Structures
The SVO consists of two node types: Internal Nodes (INODEs) and Leaf Nodes (LNODEs) [S3].

**1. Internal Node (INODE)**
Used for octants that contain at least one active voxel [S3].
*   **CHNM (Child Node Mask):** An 8-bit vector where each bit corresponds to one of the 8 child octants. A bit is set to 1 if the child is active (contains geometry), and 0 if passive [S3].
*   **Alignment Bits:** $p$ reserved bits added to align the CHNM to a desired boundary (e.g., 32-bit alignment). Typical value: $p=24$ [S3].
*   **PTS (Pointer Table):** A variable-length array of pointers to the active child nodes. The number of pointers $n$ ranges from 1 to 8, corresponding to the number of set bits in CHNM [S3].
*   **Pointer Size:** Each pointer is $r$ bits. Typical value: $r=32$ [S3].

**2. Leaf Node (LNODE)**
Used for octants at the maximum depth ($m-1$) or homogeneous regions [S3].
*   **CHNM:** An 8-bit vector. For LNODEs, this typically encodes the status of the $2 \times 2 \times 2$ constituent voxels directly, as child nodes are not created for single voxels [S3].
*   **Alignment Bits:** $q$ reserved bits. Typical value: $q=24$ [S3].
*   **Data:** If the node represents a single active voxel, the status is recorded in the CHNM bits. If it represents a specific voxel value, the value is stored (implementation dependent, often implicit in the traversal context or stored in a separate texture buffer in GPU variants) [S3][S4, unofficial].

**3. Voxel Data**
*   In basic implementations, leaf nodes may store a scalar value or an index to a global attribute buffer [S4, unofficial].
*   In advanced variants (e.g., [Sparse Voxel Octree with Bricks](2354-sparse-voxel-octree-with-bricks.md)), leaf nodes point to 3x3x3 bricks [S5].

### Construction Algorithm
1.  **Initialization:** Define the root node covering the $N^3$ volume [S3].
2.  **Decomposition:** Recursively divide the volume into 8 child octants. For the root, each child has dimensions $(N/2)^3$ [S3].
3.  **Classification:** For each child octant, determine if it is **passive** (all voxels have geometry attribute 0) or **active** (at least one voxel has geometry attribute 1) [S3].
4.  **Masking:** Set the corresponding bit in the parent's CHNM to 1 for active children, 0 for passive [S3].
5.  **Recursion:**
    *   If a child is **passive**, do not create a child node. The bit remains 0 [S3].
    *   If a child is **active**, create a new child node and recursively apply decomposition [S3].
    *   Stop recursion at layer $m-1$ (leaf nodes), which correspond to octants of $2 \times 2 \times 2$ voxels [S3].
6.  **Pointer Assignment:** For each INODE, store pointers to the created child nodes in the PTS array, ordered according to Morton order (or the order used for CHNM bits) [S3].

### Lookup Algorithm
To retrieve the voxel value at coordinates $(x, y, z)$:
1.  Start at the root node with size $S = N/2$ (assuming root covers $N^3$ and children are $N/2$) [S4, unofficial].
2.  Calculate the child index $i$ based on the position of $(x, y, z)$ within the current node's bounds:
    $$ i = ((x \ge S) \ll 0) \mid ((y \ge S) \ll 1) \mid ((z \ge S) \ll 2) $$
    *(Note: This bitwise formula matches the standard octree indexing convention used in implementations [S4, unofficial].)*
3.  Check the CHNM bit at index $i$.
    *   If 0: The voxel is passive. Return 0 or null.
    *   If 1: Retrieve the pointer to the child node from the PTS array at the corresponding position [S3].
4.  Update coordinates:
    $$ x \leftarrow x \pmod S $$
    $$ y \leftarrow y \pmod S $$
    $$ z \leftarrow z \pmod S $$
    $$ S \leftarrow S / 2 $$
5.  Repeat from step 2 with the new child node [S3].
6.  If the current node is a Leaf Node (LNODE), return the stored value or determine status from the CHNM bits [S3][S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Node:
    def __init__(self, is_leaf=False, value=None):
        self.is_leaf = is_leaf
        self.value = value
        self.children = [None] * 8  # Only for internal nodes
        self.chnm = 0               # 8-bit mask

    def get_child_index(self, x, y, z, size):
        # Determine which of the 8 octants contains (x, y, z)
        # size is the half-dimension of the current node's volume
        idx = 0
        if x >= size: idx |= 1
        if y >= size: idx |= 2
        if z >= size: idx |= 4
        return idx

    def get(self, x, y, z, size):
        if self.is_leaf:
            return self.value
        
        idx = self.get_child_index(x, y, z, size)
        
        # Check if child exists (bit set in CHNM)
        if not (self.chnm & (1 << idx)):
            return 0  # Passive voxel
        
        # Traverse to child
        # In a pointer-based SVO, we would follow the pointer from PTS
        # Here we assume children array is populated for active nodes
        child = self.children[idx]
        if child is None:
            return 0
            
        # Update coordinates and size for next level
        new_x = x % size
        new_y = y % size
        new_z = z % size
        new_size = size // 2
        
        return child.get(new_x, new_y, new_z, new_size)

    def insert(self, x, y, z, value, size):
        if self.is_leaf:
            # If we are at a leaf and need to insert, we might need to split
            # For basic SVO construction, leaves are created during build
            self.value = value
            return

        idx = self.get_child_index(x, y, z, size)
        
        # Ensure child node exists
        if self.children[idx] is None:
            self.children[idx] = Node()
            self.chnm |= (1 << idx)
            
        # Recurse
        self.children[idx].insert(x % size, y % size, z % size, value, size // 2)

class SparseVoxelOctree:
    def __init__(self, depth):
        self.max_depth = depth
        # Root covers volume of size 2^depth
        # Initial size passed to root is 2^(depth-1) if root children are half size
        # Or 2^depth if root is the volume itself. 
        # Standard: Root covers N^3. Children cover (N/2)^3.
        self.root = Node()
        self.initial_size = 1 << (depth - 1)

    def insert(self, x, y, z, value):
        self.root.insert(x, y, z, value, self.initial_size)

    def get(self, x, y, z):
        return self.root.get(x, y, z, self.initial_size)
```

### Parameters and Typical Values
*   **Scene Dimensions:** $N = 2^m$, $m \ge 1$ [S3].
*   **Alignment Bits ($p, q$):** Typically 24 bits to align nodes to 32-bit boundaries [S3].
*   **Pointer Size ($r$):** Typically 32 bits [S3].
*   **Viewport Resolution:** For GPU implementations, often matches the max octree depth, e.g., 512x512 for a $512^3$ octree [S5].

### Edge Cases and Pitfalls
*   **Single Voxel Nodes:** Child nodes representing single $1 \times 1 \times 1$ voxels are not created. The status is recorded directly in the CHNM of the parent LNODE [S3].
*   **Memory Overhead:** Pointer-based SVOs have significantly larger binary representations than pointerless variants. With $p=24, q=24, r=32$, an INODE with 1 child is 64 bits, growing to 288 bits for 8 children (8x to 36x larger than PSVO) [S3].
*   **Dynamic Updates:** Modifying geometry in static SVOs requires decompression, modification, and recompression, which is computationally demanding [S2].
*   **Traversal Overhead:** Tree traversal involves pointer chasing, which can be less efficient than direct index access in dense grids and maps poorly to GPU texture caching if not structured carefully [S6, S7, unofficial].

## Subtopics

### [Sparse Voxel Octree with Bricks](2354-sparse-voxel-octree-with-bricks.md)
Replaces scalar leaf nodes with 3x3x3 voxel bricks. Voxel centers are positioned at node corners to allow hardware texture interpolation without expensive border duplication, reducing memory usage by more than half compared to border-based methods.

### [Naive Octree Node Representation](2445-naive-octree-node-representation.md)
Stores explicit pointers to all 8 children and metadata for every node, regardless of sparsity. Used as a baseline for understanding memory overhead compared to compressed bitmask variants.

### [SVRaster](2464-svraster.md)
A real-time novel-view synthesis framework that renders adaptive sparse voxels using a custom rasterizer. It avoids neural networks by partitioning space into disjoint voxels and sorting them via ray direction-dependent Morton ordering, achieving >10x FPS speedup over Gaussian Splatting.

### [Dynamic Update Optimization](4120-dynamic-update-optimization.md)
Techniques to accelerate voxelization of dynamic geometry by isolating static and dynamic components, re-voxelizing only dynamic objects, and using specialized atomic operations for normals and frustum culling.

### [Sparse Voxel Octree (SVO)](8749-sparse-voxel-octree-svo.md)
A pure pointerless, bitmask-driven variant (PSVO) that eliminates explicit child pointers. It stores nodes contiguously in binary, trading traversal speed for extreme compactness. The child node's binary representation follows immediately after its parent's HT.

## Operating characteristics
*   **Time Complexity:** Lookup and insertion require tree traversal, which is less efficient than direct index access in dense grids but avoids processing empty space [S7, unofficial].
*   **Memory Complexity:** Scales with the number of active voxels and the branching factor. For a scene with $N^3$ voxels and a sparsity of 0.01%, SVOs use significantly less memory than dense grids [S3]. However, pointer-based SVOs have high per-node overhead (64-288 bits for INODEs) [S3].
*   **Performance:** Benchmarks show competitive ray casting performance with triangle-based representations [S9]. GPU implementations (e.g., Voxel Cone Tracing) achieve real-time frame rates for indirect illumination by leveraging hardware texture filtering on brick variants [S5][S8, unofficial].
*   **Strengths:** Efficient storage for sparse scenes; supports multi-resolution rendering; enables fast empty-space skipping in ray tracing [S1, unofficial][S3, S9].
*   **Limitations:** High memory overhead for pointers in binary representation compared to pointerless variants [S3]; poor cache locality compared to linear arrays [S7, unofficial]; difficult to update dynamically without recompression [S2].
*   **When to Use:** Static or semi-static scenes with high sparsity; real-time global illumination (Voxel Cone Tracing); ray tracing where empty space skipping is critical [S2, S5][S7, unofficial].
*   **When Not to Use:** Highly dense volumetric data (use dense grids or [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md)); scenes requiring frequent, fine-grained dynamic updates without rebuilding the tree [S2].

## Background
The Sparse Voxel Octree was introduced as a compact data structure for representing detail-rich scenes, notably by Laine and Karras in 2010 ("Efficient Sparse Voxel Octrees") [S1, unofficial][S2]. It was designed to enable efficient ray traversal and empty-space skipping [S1, unofficial][S3, S9]. In 2013, a two-step out-of-core algorithm for SVO construction was published, involving voxelization of triangle meshes followed by SVO construction [S2]. In 2015, an algorithm was presented enabling direct voxelization into SVO without intermediate products [S2]. Crassin later popularized its use in real-time global illumination via Voxel Cone Tracing, storing nodes in linear GPU memory grouped into tiles [S5][S8, unofficial]. The structure is an extension of the quadtree to 3D, allowing adjacent voxels to be merged [S6, unofficial].

## Sources
[S1] UNIVERSIDADE FEDERAL DE SANTA CATARINA, https://repositorio.ufsc.br/bitstream/handle/123456789/202673/TCC.pdf?sequence=1&isAllowed=y, fetched 2026-10-24 (unofficial)
[S2] Spatio-Temporal Hierarchical Data Structure Based on Sparse Voxel Octrees for Representation of the Geometry of Time-Variable Three-Dimensional Scenes, https://doi.org/10.2478/aei-2024-0004, fetched 2026-10-26
[S3] n-Dimensional Sparse Voxel Trees for Compact Representation of Dimensionally Upscaled Voxelized Three-Dimensional Scenes, https://doi.org/10.12700/aph.22.9.2025.9.1, fetched 2026-10-27
[S4] HexExecute/sparse-voxel-octree, https://github.com/HexExecute/sparse-voxel-octree, fetched 2026-10-26 (unofficial)
[S5] Interactive Indirect Illumination Using Voxel Cone Tracing, https://doi.org/10.1111/j.1467-8659.2011.02063.x, fetched 2026-10-26
[S6] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S7] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S8] Voxel Cone Traced Global Illumination - Leif Node, https://leifnode.com/2015/05/voxel-cone-traced-global-illumination/, fetched 2026-10-27 (unofficial)
[S9] Simplified voxel based visualization, https://ojs.uni-miskolc.hu/index.php/psaie/article/view/3824, fetched 2026-10-31
