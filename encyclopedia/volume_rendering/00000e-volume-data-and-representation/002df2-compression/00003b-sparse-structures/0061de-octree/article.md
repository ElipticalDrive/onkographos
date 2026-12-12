# Octree
Also called: Octree Storage
## Overview
An octree is a hierarchical spatial partitioning structure that recursively subdivides 3D space into eight child nodes to efficiently represent sparse volumetric data [S1, unofficial][S2][S3, unofficial]. It solves the memory inefficiency of dense voxel grids by allocating storage only to occupied regions and omitting unoccupied branches entirely [S3, unofficial][S6, unofficial]. Unlike KD-trees, which use adaptive splitting planes, octrees maintain a regular, fixed subdivision pattern (8 children per node) that maps directly to regular-spaced grids, offering predictable memory consumption and easier neighbor traversal [S1, unofficial][S5, unofficial]. This regularity makes octrees particularly suitable for volume rendering, where multi-resolution traversal (mipmapping) allows efficient rendering of large-scale scenes by limiting traversal depth [S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of occupied voxels or a dense voxel grid defining a 3D domain [S2][S3, unofficial].
*   **Output:** A tree structure where internal nodes represent subdivided space and leaf nodes store voxel data or pointers to child nodes [S6, unofficial].

**Data Structures:**
The octree is a non-balanced tree where each node has up to 8 children [S1, unofficial].
*   **Node Layout:** Each node contains:
    *   A bounding box defined by a center coordinate $\mathbf{c} = (c_x, c_y, c_z)$ and a side length $s$.
    *   Pointers to parent and/or children nodes to enable traversal [S5, unofficial].
    *   Leaf nodes store the actual voxel values when subdivision stops [S6, unofficial].
*   **Bit Packing:** To reduce overhead, coordinates can be referenced relative to sub-cubes, reducing the average bit-length required for position data [S2].

**Algorithm Steps:**
1.  **Initialization:** Define the root node covering the 3D domain [G].
2.  **Subdivision:** Recursively subdivide the 3D space into 8 equal-sized cubes (children) for any node that contains data requiring higher resolution [S2][S3, unofficial]. Split points are determined by the center of the current node, cutting space along the X, Y, and Z axes [S1, unofficial].
3.  **Occupancy Check:** For each node, determine if it contains relevant data. If a node is empty, it is not expanded further, and memory is not allocated for its children [S2][S3, unofficial].
4.  **Leaf Storage:** When a node reaches a minimum resolution or contains no further subdivision benefit, it becomes a leaf node storing the voxel values [S6, unofficial].
5.  **Traversal:** To access data, traverse from the root to the appropriate leaf. This can be done via stack-based or stackless algorithms [S1, unofficial]. Mipmapping optimizes rendering by coarsening the tree and limiting traversal depth to avoid costly branching [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OctreeNode:
    def __init__(self, center, size):
        self.center = center  # (x, y, z)
        self.size = size      # side length of the cube
        self.children = [None] * 8  # 8 children, indexed by octant
        self.data = None      # Stored in leaf nodes only
        self.parent = None    # Pointer to parent node

    def is_leaf(self):
        return all(child is None for child in self.children)

    def contains(self, position):
        half = self.size / 2
        return (self.center[0] - half <= position[0] <= self.center[0] + half and
                self.center[1] - half <= position[1] <= self.center[1] + half and
                self.center[2] - half <= position[2] <= self.center[2] + half)

    def get_octant_index(self, position):
        # [G]: Standard octree indexing based on signs of (pos - center)
        idx = 0
        if position[0] > self.center[0]: idx |= 1
        if position[1] > self.center[1]: idx |= 2
        if position[2] > self.center[2]: idx |= 4
        return idx

    def get_child_center(self, octant_index, size):
        # [G]: Standard octree child center calculation
        half = size / 2
        dx = half if (octant_index & 1) else -half
        dy = half if (octant_index & 2) else -half
        dz = half if (octant_index & 4) else -half
        return (self.center[0] + dx, self.center[1] + dy, self.center[2] + dz)

    def subdivide(self):
        child_size = self.size / 2
        for i in range(8):
            child_center = self.get_child_center(i, child_size)
            self.children[i] = OctreeNode(child_center, child_size)
            self.children[i].parent = self
        self.data = None

    def insert(self, voxel_data, position, resolution):
        if not self.contains(position):
            return
        if self.is_leaf():
            if self.size > resolution:
                self.subdivide()
            else:
                self.data = voxel_data
                return
        octant_index = self.get_octant_index(position)
        if self.children[octant_index] is None:
            child_size = self.size / 2
            child_center = self.get_child_center(octant_index, child_size)
            self.children[octant_index] = OctreeNode(child_center, child_size)
            self.children[octant_index].parent = self
        self.children[octant_index].insert(voxel_data, position, resolution)

    def traverse(self, ray_origin, ray_direction, max_depth=0, current_depth=0):
        if current_depth > max_depth or not self.contains(ray_origin):
            return None
        if self.is_leaf():
            return self.data
        octant_index = self.get_ray_octant(ray_origin, ray_direction)
        if self.children[octant_index] is not None:
            return self.children[octant_index].traverse(ray_origin, ray_direction, max_depth, current_depth + 1)
        return None

    def get_ray_octant(self, origin, direction):
        # [G]: Determine which octant a ray enters first based on direction signs
        idx = 0
        if direction[0] > 0: idx |= 1
        if direction[1] > 0: idx |= 2
        if direction[2] > 0: idx |= 4
        return idx
```

**Parameters:**
*   **Resolution:** The size of the leaf voxels. Finer resolution increases detail but also memory overhead [S6, unofficial].
*   **Max Depth:** The maximum number of subdivision levels. Limiting this prevents excessive traversal costs [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Overhead at Fine Resolutions:** If many leaf cells are located at the finest resolutions, the octree incurs huge overhead due to pointer storage and node management [S6, unofficial].
*   **GPU Memory Limits:** GPUs generally lack the memory capacity to handle extremely large octrees (e.g., Earth-sized maps with trillions of voxels). Implementation should be done on the CPU to avoid system bus bottlenecks [S5, unofficial].
*   **Traversal Cost:** Deep trees (e.g., 24 levels for large scales) result in gargantuan branching costs for both GPUs and CPUs. Mipmapping is necessary to limit effective traversal depth [S5, unofficial].
*   **Memory Complexity:** Memory usage is proportional to the number of occupied nodes, not the total volume [S3, unofficial].

## Subtopics

### [Spherical Binoctree](18953-spherical-binoctree.md)
A spatial partitioning structure that represents 3D data within a spherical volume bound by near and far spheres. It prevents radial sphoxel elongation by using binary subdivision in the radial direction while subdividing polar and azimuthal directions, making it suitable for omnidirectional volume rendering.

## Operating characteristics
*   **Time Complexity:** Traversal is $O(\log N)$ in the best case for sparse data, but can degrade to $O(N)$ if the tree is deep and unbalanced [S5, unofficial][S6, unofficial]. Mipmapping reduces effective traversal depth [S5, unofficial].
*   **Memory Complexity:** Memory usage is proportional to the number of occupied nodes, not the total volume. It can reduce memory usage by orders of magnitude compared to dense arrays for sparse data [S3, unofficial]. However, overhead from pointers and node structures can be significant if leaf nodes are at the finest resolution [S6, unofficial].
*   **Performance:** Efficient for sparse scenes and maps easily to regular-spaced grids [S1, unofficial]. Better than 3D arrays for representing surfaces, which are inherently sparse [S6, unofficial]. For dense data, 3D arrays might be preferable due to lower traversal overhead [S6, unofficial].
*   **Strengths:** Predictable memory consumption, regular structure, easy neighbor traversal, supports multi-resolution rendering [S1, unofficial][S3, unofficial][S6, unofficial].
*   **Limitations:** High overhead for fine-grained data, difficult to implement stackless traversal on GPUs, limited GPU memory for very large scales [S1, unofficial][S5, unofficial][S6, unofficial].
*   **When to Use:** Sparse volumetric data, large-scale scenes requiring mipmapping, surface representations [S1, unofficial][S5, unofficial][S6, unofficial].
*   **When Not to Use:** Dense volumetric data, scenarios where traversal overhead dominates computation, or when GPU memory is severely constrained for very large datasets [S5, unofficial][S6, unofficial].

## Background
The octree was introduced as a spatial partitioning technique for computer graphics [S2]. It has been successfully applied to point cloud compression [S2] and speeding up Neural Radiance Field (NeRF) rendering [S2]. Laine's paper is referenced for sparse octree implementation [S5, unofficial]. The structure is commonly used in GPU ray casters alongside KD-trees [S1, unofficial].

## Sources
[S1] Rendering Large Volumetric, https://forceflow.be/wp-content/uploads/2012/02/vr_overview.pdf, fetched 2026-10-24 (unofficial)
[S2] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S3] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S4] Voxel Compression: A Detailed Overview - flyriver.com, https://www.flyriver.com/g/voxel-compression, fetched 2026-10-27 (unofficial)
[S5] What kind of hardware would be required to render an Earth sized minecraft like map?, https://gamedev.stackexchange.com/questions/21951, fetched 2026-10-28 (unofficial)
[S6] How do you store voxel data?, https://stackoverflow.com/questions/27810937/how-do-you-store-voxel-data, fetched 2026-10-28 (unofficial)
