# Hierarchical Traversal

Also called: SVO Traversal, Sparse Voxel Octree (SVO) Traversal

## Overview
Hierarchical traversal accelerates volume rendering by navigating a multi-resolution spatial hierarchy (such as an octree or SVO) where higher-level cells cover larger volumes (e.g., $2 \times 2$ or $2 \times 2 \times 2$ cells of the level below), allowing rays to take larger steps through empty space [S1, unofficial]. It solves the performance bottleneck of non-hierarchical grid walks by reducing the total number of intersection tests required to reach active data [S1, unofficial]. It builds on [Stack-based traversal](23146-stack-based-traversal.md) by managing the descent and ascent through the tree levels [G].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, root node of the hierarchical structure (Octree or SVO) [G].
**Outputs:** Sequence of active leaf nodes (voxels) intersected by the ray, or a boolean indicating if any active data exists [G].

**Data Structures:**
The hierarchy is defined by levels where Level $L$ cells cover a $2^L \times 2^L \times 2^L$ area of Level 0 cells [S1, unofficial].
*   **Cell Naming:** Level 0 cells are $1 \times 1$, Level 1 are $2 \times 2$, Level 2 are $4 \times 4$ [S1, unofficial]. Coordinates are defined by the area they occupy in Level 0 [S1, unofficial].
*   **SVO Layout:** Only the highest level is stored initially; nodes are subdivided on demand to represent the grid, enabling sparse storage [S1, unofficial].
*   **Node Structure:** A node contains an `is_active` flag (or occupancy bit) and indices to its 8 children [S7, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Start at the root node (highest level) [G]. Determine the initial intersection point or entry cell of the ray into the root's bounding volume [G].
2.  **Traversal Loop:** While the stack is not empty:
    a.  **Pop Node:** Retrieve the top node from the stack [S3, unofficial].
    b.  **Check Activity:** If the node is null or marked as inactive/empty, skip it [S7, unofficial].
    c.  **Leaf Check:** If the node is a leaf, process it (e.g., ray march or shade) and continue [S4, unofficial].
    d.  **Descend:** If the node is a branch, compute intersection distances to its 8 children. Push intersecting children onto the stack sorted by entry distance [S3, unofficial].
    e.  **Step Size:** The distance to the next node boundary increases exponentially with the level depth [G]. At Level $L$, the step size is $2^L$ times the base voxel size [G].
3.  **Backtracking:** If using a stack-based approach, nodes are implicitly backtracked when the stack empties or when all children of a node have been visited or determined to be empty [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_traverse(ray_origin, ray_direction, root_node):
    """Traverses a hierarchical grid (Octree/SVO) for a given ray. Returns a list of active leaf nodes."""
    active_leaves = []
    stack = [(root_node, 0.0)]
    
    while stack:
        current_node, entry_dist = stack.pop()
        
        if current_node is None or not current_node.is_active:
            continue
            
        if current_node.is_leaf:
            active_leaves.append(current_node)
            continue
            
        children_to_visit = []
        for i in range(8):
            child = current_node.children[i]
            if child is None or not child.is_active:
                continue
            child_entry = compute_child_entry(child, ray_origin, ray_direction)
            if child_entry >= 0:
                children_to_visit.append((child_entry, child))
                
        children_to_visit.sort(key=lambda x: x[0])
        for entry, child in children_to_visit:
            stack.append((child, entry))
            
    return active_leaves

def compute_child_entry(child, ray_origin, ray_direction):
    """Computes the distance from the ray origin to the child's entry plane."""
    min_b, max_b = child.min_bounds, child.max_bounds
    t1 = [(min_b[i] - ray_origin[i]) / ray_direction[i] for i in range(3)]
    t2 = [(max_b[i] - ray_origin[i]) / ray_direction[i] for i in range(3)]
    t_enter = max(min(t1), min(t2))
    t_exit = min(max(t1), max(t2))
    if t_exit < 0:
        return -1.0
    return t_enter
```

**Parameters:**
*   **Termination Object:** A convex volume used to stop traversal early if the ray exits the region of interest [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Empty Leaves:** Unifying empty leaves in the traversal sequence simplifies the structure and improves performance [S2, unofficial].
*   **Stack Depth:** Deep hierarchies may exceed GPU stack limits, requiring stackless techniques like ropes or kd-restart [S6, unofficial].
*   **Boundary Handling:** Rays entering exactly on a node boundary require consistent octant selection logic to avoid missing nodes [G].

## Subtopics

### [Leaf Collection](899-leaf-collection.md)
Leaf Collection identifies and gathers all terminal nodes (leaves) intersected by a ray grid during hierarchical traversal, converting a sparse traversal path into a contiguous list of active volumetric blocks for subsequent ray marching or shading. It separates node identification from radiance computation to enable efficient memory compaction and parallel processing.

### [Point Plane Test Traversal](982-point-plane-test-traversal.md)
Point Plane Test Traversal is a method for locating the specific child tetrahedron within a TET-AMR (Tetrahedral Adaptive Mesh Refinement) refinement tree that contains a given query point. It solves the in-element lookup problem by traversing from the coarse root to the leaf (or max depth) using geometric half-space tests against planes defined by edge midpoints, avoiding the redundancy of checking all eight children individually. It is distinguished from [Leaf Collection](899-leaf-collection.md) by its on-the-fly vertex computation and from [VolumeHDDA](2353-volumehdda.md) by its reliance on explicit geometric plane tests rather than incremental rasterization logic.

### [Multi-Resolution Rendering with K-D Tree](1942-multi-resolution-rendering-with-k-d-tree.md)
Multi-resolution rendering with K-D Tree is a hierarchical volume rendering technique that accelerates image-order ray casting by storing approximations of the underlying data within K-D tree nodes. It solves the performance bottleneck of rendering large, high-resolution datasets by allowing the renderer to skip detailed traversal when the data within a spatial region can be represented by a simple model within a user-specified error threshold. Unlike wavelet-based methods which store only detail coefficients, this method stores a complete model for each region, enabling fast "preview" images and adaptive detail. It builds on [Hierarchical Traversal](896-hierarchical-traversal.md).

### [Coarse Mesh Traversal](3062-coarse-mesh-traversal.md)
Coarse Mesh Traversal is a hierarchical rendering technique that accelerates volume rendering by decoupling the global search for active data regions from the local sampling of fine-grained geometry [G]. It solves the problem of inefficiently traversing large, sparse, or multi-resolution datasets by first identifying which coarse elements (macrocells) a ray intersects, and then performing detailed rendering only within those specific regions [G]. What sets it apart from its siblings is the explicit construction of a coarse mesh (typically a BVH) from the underlying adaptive or hierarchical data structure, allowing the renderer to skip empty or irrelevant volumes entirely before entering the fine-level traversal loop [G].

### [Node Omission in Ray-Tree Traversal](3305-node-omission-in-ray-tree-traversal.md)
Node Omission is an optimization for hierarchical ray-tree traversal that prevents adding child nodes to the traversal stack if it is mathematically certain they will not intersect the current ray. By filtering out non-intersectable nodes before the stack push operation, it reduces the total number of intersection tests performed. This method complements sorting-based optimizations by focusing on spatial culling rather than traversal order.

### [Adaptive Out-of-Core Single-Pass GPU Raycasting](3440-adaptive-out-of-core-single-pass-gpu-raycasting.md)
An out-of-core, full volume rendering technique that uses a KD-restart algorithm for stackless ray casting on consumer-level GPU hardware, achieving real-time performance. It decomposes a volumetric dataset into small cubical bricks organized into an octree structure maintained out-of-core, using an adaptive loader to update a view- and transfer function-dependent working set of bricks on GPU memory by asynchronously fetching data. Unlike separate rendering of blocks which is prone to rendering artifacts at block boundaries and does not easily allow optical models with viewing rays changing direction (refracting volumes) or non-local effects (global illumination), this method is based on a full-volume GPU ray-casting approach with a fragment shader performing the entire volume traversal in a single pass. Unlike flat multiresolution blocking techniques where the number of blocks is constant and performance depends on individual blocks being within a small range of sizes, this method relies on rapidly traversing an octree structure and adapts sampling density as the ray passes through different blocks.

### [From-Point Algorithm](18431-from-point-algorithm.md)
The From-Point Algorithm is a visibility culling method for volume rendering that uses an octree of scalar field data to generate screen-space occluders, allowing the culling of invisible octree nodes before isosurface extraction. It identifies regions where the scalar field function does not change sign relative to an isovalue to determine occlusion, exploiting the continuity of the field to define conservative visibility bounds implicitly. Unlike sibling methods that may rely on cached polygonal meshes or complex ray-tree traversals, this approach builds occluders from coarse-to-fine traversal of the multiresolution representation, enabling interactive modification of isovalues with reduced memory consumption. It builds on [Hierarchical Traversal](896-hierarchical-traversal.md).

### [Bounding Volume Hierarchy (BVH) Traversal](18487-bounding-volume-hierarchy-bvh-traversal.md)
Bounding Volume Hierarchy (BVH) Traversal is a method for accelerating ray-primitive intersection tests by organizing scene geometry (typically triangles) into a hierarchical tree of bounding volumes. It solves the problem of efficiently skipping empty space during ray traversal, replacing stride-based grid walks or linear primitive checks with a tree walk that prunes large portions of the scene. It sets itself apart from [Hierarchical Grid Traversal](896-hierarchical-traversal.md) by abandoning the flat CSR grid layout in favor of a tree structure that adapts to the geometry's spatial distribution, and from [Leaf Collection](899-leaf-collection.md) by maintaining explicit parent-child relationships for traversal control rather than collecting leaf primitives into a flat buffer.

### [Hierarchical Longest Common Traversal Sequence](21519-hierarchical-longest-common-traversal-sequence.md)
HLCTS is a hierarchical extension of the Single Longest Common Traversal Sequence (SLCTS) method. It matches traversal histories to create a common traversal history for multiple rays, allowing the incremental construction of common sequences. It sets itself apart from SLCTS by supporting the accumulation of coherence across more than two rays, enabling the reuse of traversal state for a growing group of rays rather than just a pair.

### [Traversal Order and Control Flow](21568-traversal-order-and-control-flow.md)
Traversal Order and Control Flow defines the algorithmic strategies for navigating spatial hierarchies (such as octrees or BVHs) during volume rendering, determining the sequence in which nodes are visited and how transitions between cells are managed. It solves the problem of computational overhead in deep hierarchies by optimizing the descent and ascent paths, reducing redundant intersection tests, and enabling parallel optimizations like tile-sharing. It sets itself apart from sibling methods by focusing on the *control logic* of the traversal (e.g., two-pass decoupling, iterative up-down transitions) rather than the specific spatial data structure or the shading model itself [G].

#### Surface Descendant Check
An octree traversal method inspired by Frisken & Perry (2002), designed to avoid starting the search from the root node for every wall passage [S10]. If the cell is a Leaf, it returns whether it has a sign change. If it is a Branch, it recursively checks if any of its children have a surface descendant. If it is Empty or Full, it returns false [S4, unofficial].

#### Warp-Level Intersection Caching
Optimization to delay intersection tests until enough threads in a warp have stored an intersection child node, similar to [AL09] [S8, unofficial]. When an intersection is found, the current voxel intersection data is stored. At the start of every traversal step, the algorithm checks if enough threads have a stored intersection. If so, it proceeds by doing an intersection test. Otherwise, it continues traversal with the complete warp. If threads find the next intersection test while already having an intersection stored, they stop traversing until the next intersection test is performed [S8, unofficial].

#### Packet Ray Traversal / Ray Coherence Optimization
Configures the CUDA grid and block dimensions as 2D. Maps threads such that neighboring threads (rays) are spatially coherent (similar direction), causing them to traverse the octree in similar ways, improving cache hit rates [S9, unofficial]. A known pitfall is Thread Divergence: in volumetric ray tracing or deep octree subdivisions, neighboring rays may diverge significantly in their traversal paths, causing SIMD stalls, which is a known limitation of GPU architecture for high-quality volume rendering [S9, unofficial].

#### Octree Traversal with Texture Memory Access
Binds the octree node data to a CUDA texture object. Accesses node data using the `tex1Dfetch()` function, which utilizes the texture cache for random access patterns typical in tree traversal [S9, unofficial]. Texture memory is preferred over constant memory for octree nodes because constant memory is limited in size and optimized for broadcast reads, whereas octree traversal involves random access patterns across different nodes [S9, unofficial].

#### Bookkeeping Method
An octree traversal method inspired by Frisken & Perry (2002), designed to avoid starting the search from the root node for every wall passage [S10]. Unlike the top-down method, it does not require starting the search from the root node for every passage through a wall [S10].

## Operating characteristics
**Time Complexity:** The number of steps is significantly reduced compared to non-hierarchical traversal; for example, a path that takes 11 steps in a non-hierarchical grid may take only 5 steps in an SVO [S1, unofficial].
**Measured Performance:** Results demonstrate that the technique is several times faster than other published algorithms for ray/object intersection [S5, unofficial].
**Strengths:** Efficiently skips empty space; adapts to data sparsity; reduces memory bandwidth usage by accessing only active nodes [G].
**Limitations:** Stack depth can be an issue on GPUs; requires careful handling of precision errors; dynamic subdivision in SVOs can introduce overhead [G].
**When to Use:** Sparse volumetric data; large datasets where most of the space is empty; real-time rendering where performance is critical [G].
**When Not to Use:** Dense, fully occupied volumes where the overhead of tree traversal outweighs the benefit of skipping empty space; hardware with very limited stack size and no support for dynamic stack allocation [G].

## Background
Hierarchical traversal originated from the need to accelerate ray tracing and volume rendering for complex scenes. The concept of using a hierarchy of grids to speed up ray-object intersection was introduced in the mid-1980s, with notable work by Kay and Kajiya [S5, unofficial]. The method is closely related to tree traversal in ray tracing and has been adapted for GPU architectures using techniques like stackless traversal and texture memory access [S6, unofficial].

## Sources
[S1] versal algorithm for ray tracing Hur man gör en hierarkisk ..., https://kth.diva-portal.org/smash/get/diva2:2069409/FULLTEXT01.pdf, fetched 2026-10-25 (unofficial)
[S2] LCTS: Ray Shooting using Longest Common Traversal Sequences, https://www.slideserve.com/liam/vlastimil-havran, fetched 2026-10-26 (unofficial)
[S3] mxbrt/svo, https://github.com/mxbrt/svo, fetched 2026-10-26 (unofficial)
[S4] narnia-ai-mason/isomesh, https://github.com/narnia-ai-mason/isomesh, fetched 2026-10-27 (unofficial)
[S5] (PDF) Axis‐Normalized Ray‐Box Intersection - ResearchGate, https://www.researchgate.net/publication/390921688_Axis-Normalized_Ray-Box_Intersection, fetched 2026-10-30 (unofficial)
[S6] GPU-Based Large-Scale Scientific Visualization, https://johanna-b.github.io/LargeSciVis2018/slides/LargeScaleVisualization_Architectures.pdf, fetched 2026-10-29 (unofficial)
[S7] GitHub - saurlax/model_voxelizer: A 3D model voxelization tool that ..., https://github.com/saurlax/model_voxelizer, fetched 2026-10-30 (unofficial)
[S8] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
[S9] Best way of traversing an octree in CUDA? - CUDA Programming and Performance - NVIDIA Developer Forums, https://forums.developer.nvidia.com/t/best-way-of-traversing-an-octree-in-cuda/9179, fetched 2026-10-24 (unofficial)
[S10] Using hierarchical octrees in Monte Carlo radiative transfer simulations, https://doi.org/10.1051/0004-6361/201220854, fetched 2026-10-24
