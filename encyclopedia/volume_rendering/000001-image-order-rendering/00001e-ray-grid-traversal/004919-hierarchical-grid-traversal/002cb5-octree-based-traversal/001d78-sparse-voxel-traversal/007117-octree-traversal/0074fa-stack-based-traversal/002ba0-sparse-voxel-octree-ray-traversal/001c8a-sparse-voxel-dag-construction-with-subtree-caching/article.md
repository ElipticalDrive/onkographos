# Sparse Voxel DAG Construction with Subtree Caching

Also called: DAG-based Voxel Grid Compression, Sparse Voxel Octree (SVO) and DAG Compression, Subtree Merging Voxel Engine

## Overview
Sparse Voxel DAG Construction with Subtree Caching compresses a 3D voxel grid into a Directed Acyclic Graph (DAG) by detecting and merging identical subtrees, reducing storage overhead while maintaining real-time decoding capability [S1, unofficial]. Unlike standard Sparse Voxel Octrees that store every node explicitly, this method reuses existing nodes for identical structures, significantly lowering memory usage for scenes with repetitive geometry [S2, unofficial]. It provides a more compact data structure that traversal algorithms can efficiently decode [S1, unofficial].

## How it works
**Inputs:** A 3D voxel grid (typically binary: 0 for empty, 1 for filled) and a target recursion depth [S2, unofficial].
**Outputs:** A root `VoxelNode` representing the DAG, where identical subtrees share the same node instance [S2, unofficial].

**Data Structures:**
*   `VoxelNode`: A struct/class containing:
    *   `IsLeaf` (bool): True if the node represents a leaf voxel [S2, unofficial].
    *   `Value` (byte): 0 for empty, 1 for filled (only valid if `IsLeaf` is true) [S2, unofficial].
    *   `Children` (VoxelNode[8]): Array of 8 child pointers [S2, unofficial].
    *   `Position` (Vector3): World-space position of the voxel/cube center [S2, unofficial].
    *   `Size` (float): Side length of the voxel/cube [S2, unofficial].
    *   `NodeColor` (Color): Optional material/emission color for the voxel [S2, unofficial].
*   `subtreeCache`: A `Dictionary<string, VoxelNode>` mapping a unique subtree key to its corresponding `VoxelNode` instance [S2, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Create a voxel grid of size $(1 \ll \text{gridDepth})^3$ and fill it with scene or test data [S2, unofficial]. Call `BuildDAG(voxelGrid, gridDepth)` to generate the `rootNode` [S2, unofficial].
2.  **Key Generation (`GenerateSubtreeKey`):** Check if the current grid sub-volume is homogeneous (all voxels have the same value) [S2, unofficial]. If homogeneous, return a simple key: `"Homogeneous_{grid[0,0,0]}"` [S2, unofficial]. If not homogeneous, iterate through all voxels in the sub-volume in z, y, x order and append each voxel's value to a string builder [S2, unofficial]. Compute the SHA256 hash of the UTF-8 byte representation of the built string [S2, unofficial]. Convert the hash byte array to a hexadecimal string (two characters per byte) and return it as the key [S2, unofficial].
3.  **Cache Lookup:** Call `subtreeCache.TryGetValue(key, out VoxelNode existingNode)` [S2, unofficial]. If true, return `existingNode` immediately to merge identical subtrees [S2, unofficial].
4.  **Base Case (Leaf):** If `depth == 0` or the grid is homogeneous, create a new `VoxelNode` [S2, unofficial]. Set `IsLeaf = true` and `Value = grid[0,0,0]` [S2, unofficial]. Store this node in `subtreeCache[key] = node` and return it [S2, unofficial].
5.  **Recursive Case (Internal Node):** Create a new `VoxelNode` with `IsLeaf = false` [S2, unofficial]. Calculate `newDepth = depth - 1` and `size = 1 << newDepth` [S2, unofficial]. Iterate `i` from 0 to 7: extract the octant sub-grid using `GetOctant(grid, i, size)`, recursively call `BuildDAG(octant, newDepth)`, and assign the result to `node.Children[i]` [S2, unofficial]. Store the new node in `subtreeCache[key] = node` and return it [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import hashlib

class Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

class VoxelNode:
    def __init__(self, is_leaf=False, value=0, children=None, position=None, size=1.0, color=None):
        self.IsLeaf = is_leaf
        self.Value = value
        self.Children = children if children else [None] * 8
        self.Position = position
        self.Size = size
        self.NodeColor = color

class SparseVoxelDAG:
    def __init__(self, grid_depth):
        self.grid_depth = grid_depth
        self.subtree_cache = {}
        self.root_node = None
        self.vertices_list = []
        self.triangles_list = []

    def build_dag(self, grid, depth):
        key = self.generate_subtree_key(grid)
        if key in self.subtree_cache:
            return self.subtree_cache[key]
        if depth == 0 or self.is_homogeneous(grid):
            node = VoxelNode(is_leaf=True, value=grid[0, 0, 0])
            self.subtree_cache[key] = node
            return node
        node = VoxelNode(is_leaf=False)
        new_depth = depth - 1
        size = 1 << new_depth
        for i in range(8):
            octant = self.get_octant(grid, i, size)
            node.Children[i] = self.build_dag(octant, new_depth)
        self.subtree_cache[key] = node
        return node

    def generate_subtree_key(self, grid):
        if self.is_homogeneous(grid):
            return f"Homogeneous_{grid[0, 0, 0]}"
        key_builder = []
        grid_size = grid.shape[0]
        for z in range(grid_size):
            for y in range(grid_size):
                for x in range(grid_size):
                    key_builder.append(str(grid[x, y, z]))
        key_string = "".join(key_builder)
        hash_obj = hashlib.sha256(key_string.encode('utf-8'))
        return hash_obj.hexdigest()

    def is_homogeneous(self, grid):
        first_val = grid[0, 0, 0]
        grid_size = grid.shape[0]
        for z in range(grid_size):
            for y in range(grid_size):
                for x in range(grid_size):
                    if grid[x, y, z] != first_val:
                        return False
        return True

    def get_octant(self, grid, octant_index, size):
        x_start = (octant_index & 1) * size
        y_start = (octant_index & 2) * size
        z_start = (octant_index & 4) * size
        return grid[x_start:x_start+size, y_start:y_start+size, z_start:z_start+size]

    def traverse_and_render(self, node, position, size):
        if node is None:
            return
        if node.IsLeaf:
            if node.Value == 1:
                self.add_voxel_mesh_data(position, size, node.NodeColor)
        else:
            child_size = size * 0.5
            for i in range(8):
                child_position = self.calculate_child_position(position, child_size, i)
                self.traverse_and_render(node.Children[i], child_position, child_size)

    def calculate_child_position(self, parent_position, child_size, octant_index):
        offset_x = (octant_index & 1) * child_size
        offset_y = (octant_index & 2) * child_size / 2
        offset_z = (octant_index & 4) * child_size / 4
        return Vec3(parent_position.x + offset_x, parent_position.y + offset_y, parent_position.z + offset_z)

    def add_voxel_mesh_data(self, position, size, color):
        local_vertices = [
            (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)
        ]
        vertex_start_index = len(self.vertices_list)
        for vx, vy, vz in local_vertices:
            self.vertices_list.append((position.x + vx * size, position.y + vy * size, position.z + vz * size))
        indices = [
            0, 2, 1, 0, 3, 2,
            2, 3, 6, 3, 7, 6,
            1, 2, 6, 1, 6, 5,
            0, 7, 3, 0, 4, 7,
            0, 1, 5, 0, 5, 4,
            4, 5, 6, 4, 6, 7
        ]
        for idx in indices:
            self.triangles_list.append(vertex_start_index + idx)
```

**Edge Cases and Pitfalls:**
*   **Construction Order:** When inserting nodes into a storage array, children must be inserted before parents because the parent node's complete information, including its child pointers, must be available upon insertion [S3, unofficial]. The recursive `BuildDAG` naturally handles this by returning child nodes before creating the parent [S3, unofficial].
*   **Memory Overhead of Cache:** The `subtreeCache` dictionary stores all unique subtrees, which may consume significant memory for highly unique scenes [S2, unofficial]. The method sacrifices some practicality for compression [S1, unofficial].

## Subtopics

### Sparse Voxel Octree DAG Transformation
A method to reduce the tree's size by transforming the SVO into a DAG [S3, unofficial]. It stores a mapping of each unique Node to a pointer in the tree's storage array [S3, unofficial]. Construction order: 1. Determine if the node will be split. 2. If so, recursively construct its children. 3. Insert the node into the tree if it does not exist yet [S3, unofficial]. Pitfall: Children must be inserted before parents because the parent's complete information, including child pointers, must be available upon insertion [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Construction is $O(N)$ where $N$ is the number of voxels, assuming hash map operations are $O(1)$ [S2, unofficial]. Generating the subtree key requires iterating over all voxels in the subtree, making it $O(S)$ where $S$ is the subtree size [S2, unofficial].
*   **Memory Complexity:** Significantly reduced compared to SVO for scenes with repetitive geometry [S1, unofficial]. The cache itself adds overhead [S2, unofficial].
*   **Performance:** Real-time decoding is maintained because the DAG structure is similar to an SVO, allowing standard traversal algorithms to work with minimal modification [S1, unofficial].
*   **Strengths:** High compression ratio for repetitive volumes; efficient memory usage [S1, unofficial].
*   **Limitations:** Slower construction time due to hashing and cache lookups [S2, unofficial].

## Background
The concept of Sparse Voxel Octrees (SVO) was introduced to address the memory inefficiency of dense 3D voxel grids [S1, unofficial]. The transformation of SVOs into DAGs to merge identical subtrees was realized by Kampe et al. [13] (cited as [KSA13] in [S3, unofficial]), who noted that merging identical leaves and subtrees could significantly reduce memory usage [S3, unofficial]. This method is particularly useful for offline storage and real-time applications where decoding speed is critical [S1, unofficial].

## Sources
[S1] On sparse voxel DAGs and memory efficient compression of surface ..., https://research.chalmers.se/publication/528795/file/528795_Fulltext.pdf, fetched 2026-10-27 (unofficial)
[S2] Building a High-Performance Voxel Engine in Unity: A Step ..., https://medium.com/@adamy1558/building-a-high-performance-voxel-engine-in-unity-a-step-by-step-guide-part-6-high-resolution-e0217efd56d2, fetched 2026-10-27 (unofficial)
[S3] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
