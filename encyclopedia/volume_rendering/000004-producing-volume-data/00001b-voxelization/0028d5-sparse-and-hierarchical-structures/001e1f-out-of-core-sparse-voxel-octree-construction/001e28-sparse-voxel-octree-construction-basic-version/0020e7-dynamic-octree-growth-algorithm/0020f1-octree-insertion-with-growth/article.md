# Octree Insertion with Growth
## Overview
Octree Insertion with Growth is the complete process to insert a voxel into an octree, including handling boundary conditions by growing the tree if the voxel's position falls outside the current valid range [S1, unofficial]. It solves the problem of maintaining a sparse hierarchical spatial index without pre-calculating the total scene extent, allowing the octree to dynamically expand its depth and spatial bounds as new data arrives [S1, unofficial]. Unlike static voxelization methods that require a fixed grid, this method ensures that every insertion is valid by triggering a structural growth operation when necessary [S1, unofficial].

## How it works
**Inputs:** A voxel $v$ (containing position $p$ and bitstream $b$), and an octree $o$ with root node $n$ and current depth $d$ [S1, unofficial].
**Outputs:** The updated octree $o$ with the voxel inserted and the root potentially updated if growth occurred [S1, unofficial].

**Data Structures:**
The octree consists of nodes. A naive node representation includes:
*   `children`: An array of 8 pointers to child nodes (or null if leaf) [S1, unofficial].
*   `voxelColorIndex`: An 8-bit integer storing the color or index if the node is a leaf [S1, unofficial].
*   `isLeaf`: A boolean flag indicating if the node is a leaf [S1, unofficial].
*   More compact representations exist, such as a 28-byte node layout where the first 4 bytes store a child tile index and the next 24 bytes store neighbor node byte offsets [S2, unofficial].

**Algorithm Steps:**
1.  **Extract Position and Depth:** Get the position $p$ of the voxel $v$ and the current depth $d$ of the octree $o$ [S1, unofficial].
2.  **Check Boundary:** Determine if $p$ is within the valid range for the current depth [S1, unofficial]. The valid range is defined by the source as $[-2^{d-1}, 2^{d-1})$ (corrected from source notation) [S1, unofficial].
3.  **Grow if Necessary:** If $p$ is not within the valid range, call `grow(o)` to expand the octree [S1, unofficial].
4.  **Insert Voxel:** Recursively insert the voxel into the octree starting from the root [S1, unofficial].
    *   If the current depth $d=0$, create a leaf node containing the voxel data and return it [S1, unofficial].
    *   Otherwise, determine the child index $i$ using the bitstream $b$ at depth $d$ via `group(b, d, 3)` [S1, unofficial].
    *   Retrieve or create the child node $n'$ at index $i$ [S1, unofficial].
    *   Recursively call the insertion function on $n'$ with depth $d-1$ [S1, unofficial].
    *   Set the child $i$ of the current node to the result of the recursive call [S1, unofficial].
    *   Return the current node [S1, unofficial].

**Parameters:**
*   **Range Limit:** The valid position range is defined by the depth $d$ as $[-2^{d-1}, 2^{d-1})$ [S1, unofficial].
*   **Bitstream:** Used to determine the path to the leaf, typically extracting 3 bits per level [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point coordinates should be handled carefully when determining child indices, as integer coordinates or fixed-point arithmetic are often preferred for Morton code generation [S8].
*   **Boundary Conditions:** The growth operation must correctly update the spatial bounds of all nodes, ensuring the coordinate system of children remains consistent after root replacement [S3, unofficial].
*   **Degenerate Input:** Empty voxels or voxels with undefined positions should be validated before insertion to prevent traversal errors [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def insert_voxel_with_growth(voxel, octree):
    """
    Inserts a voxel into an octree, growing the tree if the position is out of bounds.
    """
    p = voxel.position
    d = octree.depth
    
    # Check if position is within the valid range for current depth
    # Source notation corrected to [-2^(d-1), 2^(d-1))
    lower_bound = -(2 ** (d - 1))
    upper_bound = 2 ** (d - 1)
    
    if not (lower_bound <= p < upper_bound):
        octree = grow(octree, p)
        d = octree.depth
        
    new_root = insert_recursive(voxel, octree.root, d)
    octree.root = new_root
    return octree

def insert_recursive(voxel, node, depth):
    """
    Recursively inserts a voxel into the octree.
    """
    if depth == 0:
        return create_leaf_node(voxel)
    
    # Extract 3 bits for the current depth level
    child_index = extract_bits(voxel.bitstream, depth)
    
    if node.children[child_index] is None:
        node.children[child_index] = create_empty_node()
        
    node.children[child_index] = insert_recursive(voxel, node.children[child_index], depth - 1)
    return node

def grow(octree, p):
    """
    Grows the octree to accommodate a position outside the current bounds.
    Creates a new root, doubles the bounds, and re-parents the old root.
    """
    old_root = octree.root
    new_root = create_empty_node()
    
    # Determine which child slot the old root occupies in the new bounds
    # Assuming old bounds were [-B, B) and new bounds are [-2B, 2B)
    # The old root covers the quadrant containing the previous center.
    # We place the old root at the child index corresponding to the new center.
    # For simplicity and correctness, we place the old root at index 0 
    # and adjust bounds tracking externally, or reassign based on p.
    # Standard SVO growth places old root at the child index matching the new voxel's relative position.
    # Here we use a deterministic placement: old root becomes child 0.
    new_root.children[0] = old_root
    
    octree.root = new_root
    octree.depth += 1
    return octree

def extract_bits(bitstream, depth):
    """
    Extracts 3 bits from the bitstream to determine the child index.
    Assumes bitstream is an integer and bits are packed sequentially.
    """
    shift = (depth - 1) * 3
    return (bitstream >> shift) & 0x7

def create_leaf_node(voxel):
    """
    Creates a leaf node containing voxel data.
    """
    node = Node()
    node.is_leaf = True
    node.voxel_color_index = voxel.color_index
    return node

def create_empty_node():
    """
    Creates a new empty internal node.
    """
    node = Node()
    node.is_leaf = False
    node.children = [None] * 8
    return node

class Node:
    def __init__(self):
        self.children = [None] * 8
        self.voxel_color_index = 0
        self.is_leaf = False
```

## Subtopics

### Octree Building Pass
Builds the octree from a batch of voxels, averaging values when multiple voxels fall into the same leaf node [S2, unofficial].
*   **Layout:** Octree node buffer stores 8 nodes per tile. Each node is 28 bytes: 4 bytes for child tile index, 24 bytes for neighbor node byte offset [S2, unofficial]. Leaf nodes are 16 bytes: 4 bytes for bit flags (static/dynamic), 1 byte for averaging counter, and voxel data [S2, unofficial]. A 3D texture stores reflected radiance and alpha, indexed by child tile index [S2, unofficial].
*   **Process:** Uses steps from OpenGL Insights Chapter, averaging leaf node values for overlapping voxels [S2, unofficial].

### Surfel Addition to Octree
Adds a surfel to the octree by recursively descending to leaf nodes and subdividing if the leaf exceeds a maximum surfel count [S3, unofficial].
*   **Process:** Checks if the surfel is inside the node. If the node has children, it recursively adds to all 8 children, sums the results, increments the surfel count, and returns the sum [S3, unofficial].

### Octree Node Management
Manages blocks in a quadtree (2D analog), splitting full nodes or merging empty children [S4, unofficial].
*   **Layout:** `QuadtreeNode` struct contains `is_full` (bool), `children` (array of 4 nodes), `size` (i32), and `position` (IVec2) [S4, unofficial].
*   **Process:** In `add_block`, if the node is full, return. If size is 1, set `is_full=true`. If leaf and not full, split it. Determine child index based on relative position [S4, unofficial]. After recursion, if all children are full, merge them into a full node [S4, unofficial].

### Variable Error Octree Construction
Uses a variable error bound depending on distance to the surface to reduce memory consumption [S5].
*   **Formula:** Maximum allowed error is $\epsilon + \delta |f(x)|$, where $\epsilon$ is base error, $f$ is distance function, $x$ is position, and $\delta$ is hyperparameter [S5].
*   **Parameter:** $\delta$ controls the variable error term. Typical value: 0.1 [S5].
*   **Process:** During sphere marching, move forward using $f(x)(1 - \delta)$ to ensure underestimation of distance [S5].

### Voxel Tree Injection
Deterministically places voxel trees into chunks by stamping tree blocks, ensuring cross-chunk safety [S6, unofficial].
*   **Layout:** `FVoxelTreeInstance` contains `BaseVoxel` (FIntVector), `TemplateIndex` (int32), `Seed` (uint32). `FVoxelTreeVoxel` contains `GlobalVoxel` (FIntVector), `MaterialID` (uint8), `bTrunk` (bool) [S6, unofficial].
*   **Process:** Compute tree positions for chunk and neighbors. Filter by placement rules (material, biome, etc.) [S6, unofficial]. Stamp tree blocks within chunk bounds [S6, unofficial].

### OBJ Voxelization
Converts a Wavefront .obj mesh into voxels and inserts them into a SparseVoxelOctree [S7, unofficial].
*   **Layout:** OBJ loader exposes vertex positions via `obj.data.position`. Polygon vertex indices are in `poly.0` [S7, unofficial].
*   **Process:** Fan triangulation iterates over polygon vertices, creating triangles by connecting the first vertex to subsequent pairs [S7, unofficial].
*   **Pitfalls:** Fan triangulation assumes convex polygons. Polygons with <3 vertices are invalid. Vertex indices must be validated against position array length [S7, unofficial]. Large OBJ files may require batch processing [S7, unofficial].

### Dynamic Voxel Management with Octree
Allocates and searches voxels on-the-fly using an octree, where voxels are leaf nodes [S8].
*   **Process:** Initialize leaf nodes for unobserved areas as empty. Back-project depth map to 3D points, transform by camera pose [S8]. Allocate new voxels for points not in existing voxels using Morton codes for fast retrieval [S8].

### Octree Creation via Factory
Creates an OcTree using the factory pattern [S9].
*   **Parameters:** `id` (string, unique ID), `res` (double, resolution) [S9].
*   **Pitfall:** Returns NULL if the ID is unknown [S9].

## Operating characteristics
*   **Time Complexity:** Insertion is $O(d)$ where $d$ is the depth of the octree, assuming constant-time child access [S1, unofficial].
*   **Memory Complexity:** Depends on the sparsity of the data [S1, S2, unofficial]. Naive node representation uses 72 bytes (64-bit) or 40 bytes (32-bit) per node [S1, unofficial]. Compact representations can reduce this to 28 bytes per node [S2, unofficial].
*   **Strengths:** Handles arbitrary scene extents without pre-allocation. Efficient for sparse data.
*   **Limitations:** Pointer-based structures can have high memory overhead and poor cache locality compared to array-based or Morton-code-based structures [S8]. Growth operations can be costly if frequent [G].
*   **When to Use:** When the scene extent is unknown or dynamic [S1, unofficial]. When memory efficiency for sparse data is critical [S1, unofficial].
*   **When Not to Use:** When the scene is dense and fits within a fixed grid (use uniform grid) [G]. When cache performance is critical and pointer chasing is a bottleneck (consider Morton-coded SVOs [S8]).

## Background
The concept of dynamically growing octrees for voxel insertion originates from the need to handle large, sparse 3D scenes in real-time rendering and simulation [S1, S3, unofficial]. The specific algorithm described in [S1, unofficial] is part of a study on Sparse Voxel Octree compression and efficiency for global illumination calculation. The approach of using bitstreams for path determination and dynamic growth for boundary handling is a fundamental technique in SVO construction, allowing for the integration of new data without rebuilding the entire structure [S1, S3, unofficial]. Variations of this method are used in voxel cone tracing [S2, unofficial], SLAM systems [S8], and procedural generation [S6, unofficial].

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S2] Implementing Voxel Cone Tracing, http://simonstechblog.blogspot.com/2013/01/implementing-voxel-cone-tracing.html, fetched 2026-10-27 (unofficial)
[S3] cgibson/Mr-Voxel, https://github.com/cgibson/Mr-Voxel, fetched 2026-10-27 (unofficial)
[S4] Musta-Kissa/quadtree-raycast, https://github.com/Musta-Kissa/quadtree-raycast, fetched 2026-10-24 (unofficial)
[S5] Rendering piecewise approximations of SDFs through analytic intersections, https://doi.org/10.1016/j.cag.2024.103981, fetched 2026-10-27
[S6] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
[S7] Add OBJ voxelization helper, https://github.com/eliasstepanik/voxel-simulation/pull/47, fetched 2026-10-26 (unofficial)
[S8] Vox-Fusion: Dense Tracking and Mapping with Voxel-based Neural Implicit Representation, https://doi.org/10.1109/ismar55827.2022.00066, fetched 2026-10-26
[S9] octomap: octomap::OcTree Class Reference, https://octomap.github.io/octomap/doc/classoctomap_1_1OcTree.html, fetched 2026-10-24
