# SparseVoxelOctree

## Overview
SparseVoxelOctree is a hierarchical data structure that represents 3D volumetric data by omitting empty space, solving the memory inefficiency of uniform voxel grids [S1, unofficial]. It differs from its parent [Sparse Voxel Tree (SVO Tree)](4983-sparse-voxel-tree-svo-tree.md) by implementing specific memory layouts and traversal optimizations for sparse data [S1, unofficial].

## How it works
**Inputs:** A 3D voxel grid defined by `surfaceVoxelGridSize` (grid dimensions) and a set of occupied voxel positions with associated data [S1, unofficial].
**Outputs:** An in-memory octree representation consisting of node arrays and metadata [S1, unofficial].

**Data Structures:**
The core structure is defined by the `SparseVoxelOctree` class, which inherits from `BaseModel` [S1, unofficial].
*   `treeDepth`: `int`, stores the maximum tree depth (initialized to 0) [S1, unofficial].
*   `numTreeNodes`: `size_t`, stores the total count of nodes in the structure [S1, unofficial].
*   `surfaceVoxelGridSize`: `Eigen::Vector3i`, stores the dimensions of the initial voxel grid [S1, unofficial].
*   `depthNumNodes`: `vector<size_t>`, stores the number of nodes at each tree depth level [S1, unofficial].
*   `SVONodes`: `vector<vector<SVONode>>`, a hierarchical container where each inner vector holds nodes for a specific depth [S1, unofficial].
*   `svoNodeArray`: `vector<SVONode>`, a flat array representation of all nodes [S1, unofficial].
*   `nodeVertexArray`: `vector<thrust::pair<Eigen::Vector3f, uint32_t>>`, stores vertex positions and indices [S1, unofficial].
*   `nodeEdgeArray`: `vector<thrust::pair<thrust_edge, uint32_t>>`, stores edge definitions and indices, where `thrust_edge` is `thrust::pair<Eigen::Vector3f, Eigen::Vector3f>` [S1, unofficial].
*   Node Memory Layout: Internal nodes store one pointer to the first child, accessing 8 children by adding an offset [S3, unofficial]. Leaf nodes store 4-byte truecolor data with the alpha channel reserved [S3, unofficial]. Internal nodes use 6 bytes of information but occupy 8 bytes due to 32-bit alignment [S3, unofficial]. Two 1-byte flags track validity: one byte for 'valid' children and one byte for 'leaf' children, where each byte's 8 bits represent the 8 possible children [S3, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Initialize `treeDepth` to 0 and `numTreeNodes` to 0 [S1, unofficial].
2.  **Tree Construction:** Traverse the input voxel grid and insert occupied voxels into the octree hierarchy [S3, unofficial].
3.  **Node Allocation:** For each inserted voxel, allocate nodes along the path; internal nodes store a base pointer to access 8 children via offset, while leaf nodes store 4-byte truecolor data [S3, unofficial].
4.  **Flag Management:** Update the 1-byte 'valid' and 1-byte 'leaf' flags for each internal node to mark which of the 8 octants contain children or terminate as leaves [S3, unofficial].
5.  **Metadata Update:** Increment `numTreeNodes` for each allocated node and update `depthNumNodes` to reflect the count at each depth level [S1, unofficial].
6.  **Vertex/Edge Extraction (Optional):** Iterate through leaf nodes to populate `nodeVertexArray` with vertex positions and indices, and populate `nodeEdgeArray` with edge definitions and indices [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class SVONode:
    def __init__(self, is_leaf=False, data=None):
        self.is_leaf = is_leaf
        self.data = data
        self.children_ptr = 0  # Base pointer to first child
        self.valid_flags = 0   # 8-bit mask for valid children
        self.leaf_flags = 0    # 8-bit mask for leaf children

class SparseVoxelOctree:
    def __init__(self, grid_size):
        self.treeDepth = 0
        self.numTreeNodes = 0
        self.surfaceVoxelGridSize = grid_size
        self.depthNumNodes = []
        self.SVONodes = []
        self.svoNodeArray = []
        self.nodeVertexArray = []
        self.nodeEdgeArray = []

    def insert_voxel(self, position, data):
        # [G] Standard octree insertion: compute path from root to leaf based on position
        path = self._compute_path(position)
        self._insert_recursive(path, 0, data)

    def _compute_path(self, voxel):
        # [G] Converts 3D voxel coordinates to a sequence of octant indices (0-7)
        # representing the path from root to leaf.
        path = []
        x, y, z = voxel
        max_depth = 10
        for _ in range(max_depth):
            octant = ((x & 1) << 2) | ((y & 1) << 1) | (z & 1)
            path.append(octant)
            x >>= 1
            y >>= 1
            z >>= 1
        return path

    def _insert_recursive(self, path, depth, data):
        if depth == len(path):
            node = SVONode(is_leaf=True, data=data)
            self.svoNodeArray.append(node)
            self.numTreeNodes += 1
            while len(self.depthNumNodes) <= depth:
                self.depthNumNodes.append(0)
            self.depthNumNodes[depth] += 1
            return node
        else:
            # [G] In a full implementation, this manages child pointers and flags
            pass
```

**Parameters:**
*   `treeDepth`: Initialized to 0 [S1, unofficial].
*   `surfaceVoxelGridSize`: Set to the input grid dimensions [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **GPU Performance:** Voxel raycasting imposes a huge drain on the GPU due to arithmetic and conditionals, which are costly compared to screen-space effects [S2, unofficial].
*   **Radiosity:** Multiple bounces for radiosity are not viable for scenes with millions or billions of voxels, as each ray segment takes considerable effort to bounce and composite [S2, unofficial].
*   **Pruning:** Over-pruning causes significant quality loss, and tree overhead can exceed uniform grid memory usage even with high heuristic parameters [S4, unofficial].
*   **Alignment:** Internal nodes occupy 8 bytes due to 32-bit alignment despite storing only 6 bytes of information [S3, unofficial].

## Subtopics

### [Morton-coded Sparse Voxel Tree](5212-morton-coded-sparse-voxel-tree.md)
A Morton-coded Sparse Voxel Tree (SVO) is a flat-array sparse voxel tree that uses Morton codes (Z-order curve) for spatial ordering and an 8-bit mask per node to track children. It avoids recursive pointers by storing nodes in contiguous blocks of 8 elements, indexed via `node_format::_block_index`. Unlike its sibling [Linear Octree with Z-order curve (Morton tree)](7054-linear-octree-with-z-order-curve-morton-tree.md) which flattens the tree to store only relevant data trading traversal speed for memory efficiency, this method retains a hierarchical mask structure.

### [Hashed-Octree](7486-hashed-octree.md)
The Hashed-Octree is a sparse voxel representation that combines octrees with hash tables to provide constant-time data access complexity for huge 3D environments, addressing the $O(d)$ access time of standard Sparse Voxel Octrees (SVOs). It eliminates the need for explicit pointers by storing octants in a hash map using a unique 53-bit locational code key, allowing intermediate octants to be omitted. Unlike its siblings which may rely on Morton codes or pointer trees, this method uses a direct hash of coordinate-aligned root keys for top-level access, reducing data access complexity from $O(d)$ to $O(d_b)$ where $d_b$ is the depth of internal octrees (typically $d=1$).

### [Spatio-Temporal Sparse Voxel Octree (STSVO)](7493-spatio-temporal-sparse-voxel-octree-stsvo.md)
The Spatio-Temporal Sparse Voxel Octree (STSVO) is a hierarchical data structure for representing the geometry of time-variable 3D scenes by treating the scene as a 4D static space (3 spatial dimensions + 1 time dimension). It uses a single SVO-like structure instead of a set of separate SVOs for each time frame. Compared to storing each time frame as a separate SVO (SVO set), STSVO provides a more compact binary representation, achieving 1.73 to 2.08 times more compactness.

### [n-Dimensional Sparse Voxel Tree (nD SVT)](7999-n-dimensional-sparse-voxel-tree-nd-svt.md)
The n-Dimensional Sparse Voxel Tree (nD SVT) is a hierarchical data structure that generalizes Sparse Voxel Octrees (SVOs) to $n$-dimensional grids, where $n > 3$, to achieve a more compact binary representation of voxelized scenes. It solves the problem of storage efficiency in 3D volume rendering by upscaling the dimensionality of the scene from 3D to $m$D ($m > 3$), reducing the total number of nodes and pointers required to represent the geometry. Unlike its sibling [Morton-coded Sparse Voxel Tree](5212-morton-coded-sparse-voxel-tree.md) which remains strictly 3D, or [Hashed-Octree](7486-hashed-octree.md) which uses hashing for flat storage, the nD SVT trades increased per-node complexity (larger child masks) for a significantly reduced tree depth and node count.

### [Sparse Voxel Octree Raycasting](21492-sparse-voxel-octree-raycasting.md)
Sparse Voxel Octree (SVO) Raycasting is a hierarchical traversal algorithm designed to efficiently intersect rays with sparse voxel data structures, primarily for 3D navigation and visibility analysis. Unlike uniform grid raycasting, it skips empty space by traversing only occupied nodes from the highest layer down to the leaves. It distinguishes itself by handling arbitrary ray directions through a coordinate reflection technique, ensuring the traversal logic remains consistent regardless of the ray's orientation relative to the world axes.

#### Sparse Octree Raycasting Rendering
A rendering technique using raycasting implemented in HLSL to find which voxel occupies each pixel in a sparse octree structure, setting pixel color based on node data [S2, unofficial]. The process involves building a sparse octree from a modeling tool where each cubical non-empty leaf node is a voxel [S2, unofficial]. At render time, an HLSL raycaster determines which voxel occupies each pixel, and the pixel color is set to the value stored in the corresponding node, calculated by averaging texture values from the source model during tree generation [S2, unofficial]. A major pitfall is that voxel raytracing imposes a huge drain on the GPU due to the arithmetic and conditionals necessary, which are costly compared to screen-space effects [S2, unofficial]. Multiple bounces for radiosity are not viable for scenes with millions or billions of voxels, as each ray segment takes considerable effort to bounce and composite [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Access time for standard SVOs is $O(d)$ where $d$ is the depth [S1, unofficial]. Hashed-Octree reduces this to $O(d_b)$ where $d_b$ is typically 1 [S1, unofficial].
*   **Memory Complexity:** Depends on the layout; flat arrays with Morton codes are memory efficient [S1, unofficial]. Hashed-Octrees use hash tables which may have overhead but allow omission of intermediate nodes [S2, unofficial].
*   **Performance:** ESVO achieves 153.90 Mray/s (68.51 fps) on Snake (cd 70), 2.61 Mray/s (1.18 fps) on Snake (sd 40), and 12.47 Mray/s (5.37 fps) on TNG100 (sd 40) [S4, unofficial].
*   **Strengths:** Collision detection, variable LOD, and view space culling [S2, unofficial]. Compact representation for time-variable scenes (STSVO) [S1, unofficial].
*   **Limitations:** High GPU cost for raycasting [S2, unofficial]. Not viable for multiple bounces in large scenes [S2, unofficial]. Over-pruning trades minor visual loss for smaller size but risks quality loss [S4, unofficial].

## Background
The SparseVoxelOctree structure is used in voxel-based terrain engines and 3D navigation systems [S2, unofficial]. It was discussed in the context of generating environments from modeling tools like 3DSMAX [S2, unofficial]. Implementation details include class structures and LUTs for Morton decoding [S1, unofficial]. Construction algorithms are based on prior work such as Baert, Lagae, and Dutré [S3, unofficial].

## Sources
[S1] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)
[S2] How are voxel terrain engines made?, https://gamedev.stackexchange.com/questions/16563/how-are-voxel-terrain-engines-made, fetched 2026-10-27 (unofficial)
[S3] UNIVERSIDADE FEDERAL DE SANTA CATARINA, https://repositorio.ufsc.br/bitstream/handle/123456789/202673/TCC.pdf?sequence=1&isAllowed=y, fetched 2026-10-24 (unofficial)
[S4] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
