# Bottom-up Octree Construction

Also called: Bottom-up Octree, Bottom-up Octree Building

## Overview
Bottom-up octree construction is a spatial domain compression technique that organizes quantized volume data into an adaptive-resolution octree by recursively fusing neighboring voxels with identical values or low variance into macro voxels [S1, S2, unofficial][S5, S6][S7, S8, S10, unofficial]. It solves the problem of storing and processing large 3D scalar grids by reducing memory footprint and serving as an acceleration structure for ray tracing and isosurface extraction [S1, S2, unofficial][S5, S6][S7, S8, S10, unofficial]. Unlike top-down approaches, this method visits each data value only once, avoiding recalculations and offering approximately two times faster construction [S1, unofficial]. It differs from [Min/Max Tree Construction](1623-min-max-tree-construction.md) by focusing on data consolidation and tree topology rather than static bounding volume acceleration, and from [Velasco and Torres](1623-min-max-tree-construction.md) by encapsulating actual individual voxels rather than eight-voxel cells [S1, S2, unofficial][S5, S6][S7, S8, S10, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar array of volume data. The data is typically zero-padded to a power-of-two size $N$ to facilitate generalized preprocessing [S2, unofficial][S5][S7, S8, unofficial].
*   **Output:** A hierarchically compressed octree volume where leaf nodes contain original resolution data and interior nodes represent lower-resolution versions or structure [S2, unofficial][S5][S7, S8, S10, unofficial].

**Data Structures:**
The implementation uses a node structure containing metadata and children pointers [S3, unofficial]. A common layout includes:
*   `m_min`: The minimum corner coordinate of the node's spatial extent (e.g., `glm::ivec3`) [S3, unofficial].
*   `m_size`: The side length of the node's cubic extent in world units (e.g., `int`) [S3, unofficial].
*   `m_leaf`: A boolean flag indicating if the node is a leaf [S3, unofficial].
*   `m_children`: A pointer to an `OctreeChildren` structure [S3, unofficial].
*   `OctreeChildren` layout:
    *   `field`: A `uint8_t` bitmask where bit $i$ is set if the $i$-th child exists [S3, unofficial].
    *   `children`: An array of 8 pointers to child `Octree` nodes [S3, unofficial].

For compact storage, pointers may be replaced by a 32-bit child start index and a single-byte offset per child, or an array indicating the offset of each child (or -1 if the child is a leaf) alongside a second array containing the scalar values of the children [S8, unofficial].

**Parameters:**
*   **Preprocessing:** Quantize the input data [S1, unofficial].
*   **Variance Threshold:** A value below which 8-voxel groups are consolidated [S5]. Used for lossy compression. No specific numerical value is given in the sources, but it is described as "below a desired threshold" [S7, S10, unofficial].
*   **Isovalue Clamping Range:** A user-specified range of isovalues; data outside this range is clamped to reduce memory footprint (e.g., 64-127) [S9].
*   **Resolution:** The base resolution of the input data [S3, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Create two arrays of node containers, `currentSizeNodes` and `parentSizeNodes`, initialized to null [S3, unofficial]. The size of these arrays corresponds to the number of nodes at the current and next coarser levels, respectively [S3, unofficial]. Initialize `cubeSize` to $2 \times \text{resolution}$ (the size of the leaf blocks) [S3, unofficial].
2.  **Bottom-Up Iteration:** Loop while `cubeSize` is less than the total volume size $N$:
    a. Iterate through the volume in blocks of size `cubeSize` using indices $x, y, z$ [S3, unofficial].
    b. Calculate the child indices ($childIdxX, childIdxY, childIdxZ$) and parent indices ($parentIdxX, parentIdxY, parentIdxZ$) for each block [S3, unofficial].
    c. Calculate the linear indices for the current and parent arrays using an index function, e.g., $index(x, y, z) = x + y \cdot C_x + z \cdot C_x \cdot C_y$, where $C$ is the count per axis [S3, unofficial].
    d. **Leaf Level Handling:** If `cubeSize` equals $2 \times \text{resolution}$, process the leaf voxels [S3, unofficial]. Group 8 voxels into a parent. If the voxels are identical (lossless) or their combined variance is below the threshold (lossy), compute their average and consolidate them into a single node at the previous depth level [S6]. If they do not meet the criteria, keep them as separate leaves or handle according to the specific variant [S5][S7, S8, S10, unofficial].
    e. **Interior Level Handling:** If `cubeSize` is greater than $2 \times \text{resolution}$, check if `currentSizeNodes[childIdx]` exists [S3, unofficial]. If it exists and its `field` is non-zero, create a new `Octree` node moving the children from `currentSizeNodes[childIdx]` [S3, unofficial].
    f. **Parent Assembly:** Use a helper function `buildChildren` to add the new node to the `parentSizeNodes` array at `parentIdx` [S3, unofficial]. If the parent slot is empty, create a new `OctreeChildren` structure with the `field` set to $(1 \ll cornerIdx)$ and the child pointer set [S3, unofficial]. If the parent slot exists, update the `field` with $(1 \ll cornerIdx)$ and set the child pointer at `cornerIdx` [S3, unofficial].
    g. **Min/Max Tree (Optional):** Simultaneously, compute the minimum and maximum values for the parent node [S7, unofficial]. This involves considering not only the 8 child voxels but also their forward-neighbors (27 voxels total) to support isovalue rejection [S8, unofficial]. Store these min/max pairs in the parent nodes [S8, unofficial].
    h. **Advance Level:** Double `cubeSize`. Recalculate `childCountPerAxis`, `parentCountPerAxis`, `childCount`, and `parentCount` [S3, unofficial]. Move all nodes from `parentSizeNodes` into `currentSizeNodes` [S3, unofficial]. Reset `parentSizeNodes` to a new vector of null pointers [S3, unofficial].
3.  **Completion:** When the loop finishes, the root node is in `currentSizeNodes[0]` [S3, unofficial]. Assign it to the octree root [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_bottom_up_octree(volume_data, resolution, variance_threshold):
    import math
    # Determine N, the smallest power of 2 encompassing the largest dimension
    max_dim = max(volume_data.shape)
    N = 1
    while N < max_dim:
        N *= 2
    d_max = int(math.log2(N))
    
    # Initialize node arrays
    cube_size = 2 * resolution
    child_count_per_axis = N // cube_size
    parent_count_per_axis = child_count_per_axis // 2
    
    current_size_nodes = [None] * (child_count_per_axis ** 3)
    parent_size_nodes = [None] * (parent_count_per_axis ** 3)
    
    while cube_size < N:
        for xi in range(0, N, cube_size):
            for yi in range(0, N, cube_size):
                for zi in range(0, N, cube_size):
                    child_idx_x = xi // cube_size
                    child_idx_y = yi // cube_size
                    child_idx_z = zi // cube_size
                    child_idx = child_idx_x + child_idx_y * child_count_per_axis + child_idx_z * (child_count_per_axis ** 2)
                    
                    parent_idx_x = child_idx_x // 2
                    parent_idx_y = child_idx_y // 2
                    parent_idx_z = child_idx_z // 2
                    parent_idx = parent_idx_x + parent_idx_y * parent_count_per_axis + parent_idx_z * (parent_count_per_axis ** 2)
                    
                    corner_idx = child_idx_x % 2 + (child_idx_y % 2) * 2 + (child_idx_z % 2) * 4
                    
                    node = None
                    
                    if cube_size == 2 * resolution:
                        # Leaf level: process raw voxels
                        voxels = []
                        for dx in range(resolution):
                            for dy in range(resolution):
                                for dz in range(resolution):
                                    voxels.append(volume_data[xi+dx, yi+dy, zi+dz])
                        
                        # Check consolidation criteria
                        if len(set(voxels)) == 1 or compute_variance(voxels) <= variance_threshold:
                            avg_value = sum(voxels) / len(voxels)
                            node = OctreeNode(value=avg_value, min_corner=(xi, yi, zi), size=cube_size, is_leaf=True)
                    else:
                        # Interior level: process existing nodes
                        if current_size_nodes[child_idx] is not None:
                            if current_size_nodes[child_idx].field != 0:
                                node = OctreeNode(children=current_size_nodes[child_idx], min_corner=(xi, yi, zi), size=cube_size, is_leaf=False)
                    
                    if node is not None:
                        build_children(parent_size_nodes, corner_idx, node, parent_idx)
        
        cube_size *= 2
        child_count_per_axis = N // cube_size
        parent_count_per_axis = child_count_per_axis // 2
        
        current_size_nodes = parent_size_nodes
        parent_size_nodes = [None] * (parent_count_per_axis ** 3)
        
    return current_size_nodes[0]

class OctreeChildren:
    def __init__(self, field, children):
        self.field = field
        self.children = children

class OctreeNode:
    def __init__(self, value=None, min_corner=(0,0,0), size=1, is_leaf=True, children=None):
        self.value = value
        self.min_corner = min_corner
        self.size = size
        self.is_leaf = is_leaf
        self.children = children
        self.field = children.field if children else 0

def build_children(parent_size_nodes, corner_idx, node, parent_idx):
    if parent_size_nodes[parent_idx] is None:
        children = [None] * 8
        children[corner_idx] = node
        parent_size_nodes[parent_idx] = OctreeChildren(field=(1 << corner_idx), children=children)
    else:
        parent_size_nodes[parent_idx].field |= (1 << corner_idx)
        parent_size_nodes[parent_idx].children[corner_idx] = node

def compute_variance(values):
    if len(values) == 0: return 0.0
    mean = sum(values) / len(values)
    return sum((x - mean) ** 2 for x in values) / len(values)
```

**Edge Cases and Pitfalls:**
*   **Memory Leaks:** The destructor for the octree may not be implemented, leading to memory leaks if children are not manually deleted [S3, unofficial].
*   **Thread Safety:** In parallel implementations, setting the `field` directly in the parallel loop is not thread-safe. The field update should be deferred to the main thread after joining futures [S3, unofficial].
*   **Visualization Quality:** For 8-bit data, fusing voxels based on error tolerance (rather than exact equality) can produce images generally not acceptable for visualization [S1, unofficial].
*   **Memory Footprint:** The build process can create an expanded full octree structure occupying a footprint of four times the raw volume size, requiring significant RAM for large data [S10, unofficial].

## Subtopics

### [Min/Max Tree Construction](1623-min-max-tree-construction.md)
Min/Max Tree Construction builds an acceleration structure embedded within an octree to accelerate volume rendering and isosurface extraction by enabling early rejection of nodes whose scalar value ranges do not contain the target isovalue. It adds approximately 22% memory overhead to the compressed octree data.

### [Octree Construction from Structured Volumes](1854-octree-construction-from-structured-volumes.md)
This method compresses large structured scalar volumes into an adaptive-resolution octree to reduce memory footprint while serving as an acceleration structure for ray tracing. It generates an octree from a 3D grid by consolidating voxels with zero inter-voxel variance, extending the principle of quadtree generation from 2D grids (consolidating pixels with zero inter-pixel variance) to 3D. Unlike [Min/Max Tree Construction](1623-min-max-tree-construction.md) which focuses on the hierarchy bounds, this method focuses on the data consolidation and tree topology. It differs from [Velasco and Torres](1623-min-max-tree-construction.md) by encapsulating actual individual voxels rather than eight-voxel cells.

### [Hierarchical Partition Optimization](1953-hierarchical-partition-optimization.md)
Hierarchical Partition Optimization (HPO) is a bottom-up dynamic programming algorithm that constructs an optimal adaptive-resolution octree partition for volume data by minimizing a global Lagrangian cost function balancing extraction or rendering time against memory usage. It solves the problem of finding the best trade-off between computational speed and storage footprint for isosurface extraction or rendering, turning a complex global optimization problem into a collection of manageable local fitting tasks. Unlike [Min/Max Tree Construction](1623-min-max-tree-construction.md) which focuses on static data compression, HPO explicitly optimizes for a specific performance metric and is designed as an offline preprocessing step that can be reused for different memory constraints.

### [Omnitree Refinement](2222-omnitree-refinement.md)
Omnitree Refinement converts an initial omnitree into a target omnitree with higher anisotropic resolution by propagating dimension-specific refinement markers through the hierarchy. It solves the problem of updating a sparse voxel representation to capture finer details in specific dimensions without globally increasing the tree depth. Unlike standard octree refinement which treats all dimensions uniformly, Omnitree Refinement uses binary splitting labels to allow independent refinement rates per axis.

### [Octree Compaction & Construction](2857-octree-compaction-construction.md)
This method compacts a logically built, pointer-based octree into a contiguous array layout to accelerate traversal. It differs from sibling methods by focusing on physical memory layout and compact relative/far pointer encoding rather than bit-stream storage or bounding volume acceleration alone.

### [Octree Encoding](5851-octree-encoding.md)
Octree encoding is a spatial domain compression technique that organizes quantized volume data hierarchically using recursive spatial subdivision to fuse immediate neighboring voxels with identical values into macro voxels. It solves the problem of storing and processing 3D grids of arbitrary size by representing empty areas in larger cells and object surfaces in smaller cells, allowing rays to reach object surfaces by traversing fewer cells compared to uniform spatial enumeration.

### [Unbalanced Octree Construction](7230-unbalanced-octree-construction.md)
This method constructs an unbalanced octree for a 3-manifold mesh (the "Solid") by recursively grouping bounding spheres into clusters of up to eight. It is preferred over an unbalanced quadtree for 3-manifolds because the higher average branching factor reduces the number of interior nodes, thereby decreasing memory footprint and traversal time. It builds on [Bottom-up Octree Construction](1590-bottom-up-octree-construction.md) by implementing recursive spatial partitioning for 3D data.

### DMC Octree Build
Builds the DMC octree from a scalar field, using a QEF solver and various split policies [S11, unofficial]. It validates that `root_size` is greater than 0 and a power of two, throwing `std::invalid_argument` if not [S11, unofficial]. It initializes `BuildArgs` with the field, solver, `scaled_epsilon`, split policies, and a seeded `mt19937` RNG [S11, unofficial]. It collapses the root node, then calls `buildNode` on the root with `min_corner = (-m_rootSize/2, -m_rootSize/2, -m_rootSize/2)` and size `m_rootSize` [S11, unofficial]. The epsilon is scaled according to the QEF scale: $scaled\_epsilon = \epsilon / (m\_globalScale \times m\_globalScale)$ [S11, unofficial].

## Operating characteristics
*   **Time Complexity:** The bottom-up octree build algorithm is $O(N)$ with regard to the total number of voxels $N$ [S10, unofficial]. It is approximately two times faster than the top-down method [S1, unofficial].
*   **Memory Complexity:** The space overhead is generally acceptable if large macro voxels are created. The maximum overhead is approximately $v \times b$, where $v$ is the total number of voxels and $b$ is the number of bytes used to store information about each internal tree node [S1, unofficial]. The build can create an expanded full octree structure occupying a footprint of four times the raw volume size [S10, unofficial]. The min/max tree adds approximately 22% additional footprint on top of raw scalar octree-compressed data [S8, unofficial].
*   **Measured Performance:** On a single core of a 16-core 2.4 GHz Opteron workstation, building a single timestep of the $30^{23}$ heptane volume requires 8 seconds and negligible memory footprint [S10, unofficial]. Building a timestep of the Richtmy-Meshkov data requires 45 minutes and a footprint of nearly 40 GB [S10, unofficial].
*   **Strengths:** Visits each data value only once, avoids recalculating evaluation data, and is computationally efficient [S1, unofficial]. Reduces I/O costs and allows selective rendering [S1, unofficial].
*   **Limitations:** For 8-bit data, lossy fusion based on error tolerance may produce unacceptable visualization results [S1, unofficial]. The expanded structure during build can require significant memory (4x raw size) [S10, unofficial].
*   **When to Use:** When efficient construction time is critical and the data has coherent structures that can be compressed into macro voxels [S1, unofficial].
*   **When Not to Use:** When the data is 8-bit and requires high-fidelity visualization without lossy compression artifacts [S1, unofficial].

## Background
Bottom-up octree construction was introduced as a method for efficient encoding and rendering of time-varying volume data [S1, unofficial]. It is based on the principle of spatial domain compression using octrees, where neighboring voxels are fused into macro voxels [S1, unofficial]. The method was further developed for interactive isosurface ray tracing of large octree volumes, where it serves as an acceleration structure [S5, S6][S7, S8, S10, unofficial]. The approach extends the concept of quadtree generation from 2D grids to 3D octrees by consolidating voxels with low inter-voxel variance [S2, unofficial][S5, S6][S7, S8, S10, unofficial]. It is used in various graphics and visualization problems for faster searching, data packing, and algorithmic optimization [S1, unofficial].

## Sources
[S1] DTIC ADA349761: Efficient Encoding and Rendering of Time-Varying Volume Data, https://archive.org/details/DTIC_ADA349761, fetched 2026-10-26 (unofficial)
[S2] Interactive Multiresolution and Multiscale Visualization of Large Volume Data, https://doi.org/10.2312/diss.20138322, fetched 2026-10-26 (unofficial)
[S3] Tsarpf/procgen, https://github.com/Tsarpf/procgen, fetched 2026-10-26 (unofficial)
[S4] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S5] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~wald/Publications/2006/OctIso/octiso.pdf, fetched 2026-10-27
[S6] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~knolla/octiso-rt06.pdf, fetched 2026-10-28
[S7] Interactive isosurface ray tracing of large octree volumes, https://www.researchgate.net/publication/310054812_Interactive_isosurface_ray_tracing_of_large_octree_volumes, fetched 2026-10-29 (unofficial)
[S8] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.researchgate.net/publication/261082346_Interactive_Isosurface_Ray_Tracing_of_Large_Octree_Volumes, fetched 2026-10-29 (unofficial)
[S9] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://pdfs.semanticscholar.org/aef9/6e0dd17920d0c70cbf0dd43f494cab1c0bcc.pdf, fetched 2026-10-28
[S10] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S11] Svenny/isomesh, https://github.com/Svenny/isomesh, fetched 2026-10-27 (unofficial)
