# Octree Insertion with Growth
## Overview
Octree Insertion with Growth is the core algorithmic step for inserting a voxel into a Sparse Voxel Octree (SVO) while dynamically handling spatial boundaries [S1, unofficial]. It solves the problem of maintaining a valid hierarchical index when a new voxel's coordinate falls outside the current octree's defined spatial extent [S1, unofficial]. Unlike static voxelization methods that pre-allocate a fixed grid, this method grows the tree structure on-demand [S1, unofficial]. It builds on [Dynamic Octree Growth Algorithm](2375-dynamic-octree-growth-algorithm.md), which handles both positive and negative coordinates by centering the root at the boundary between -1 and 0.

## How it works
**Inputs:**
*   $v$: The voxel to insert, containing position $p$ and data (e.g., color, bitstream) [S1, unofficial].
*   $o$: The current octree, containing a root node and a current depth $d$ [S1, unofficial].

**Outputs:**
*   $o'$: The updated octree with the voxel inserted and the root potentially updated if growth occurred [S1, unofficial].

**Data Structures:**
The implementation relies on a node structure where each node tracks its children, leaf status, and voxel data [S1, unofficial]. A naive node representation (Fragment 1 in [S1, unofficial]) consists of:
*   `children`: An array of 8 pointers to child nodes (or null) [S1, unofficial].
*   `voxelColorIndex`: An 8-bit integer storing the color index if the node is a leaf [S1, unofficial].
*   `isLeaf`: A boolean flag indicating if the node is a leaf [S1, unofficial].
*   On a 64-bit processor, this structure consumes 72 bytes; on a 32-bit processor, 40 bytes [S1, unofficial].

**Parameters:**
*   $d$: The current depth of the octree [S1, unofficial].
*   Range Limit: The valid spatial range for depth $d$ is defined as $[-2^{d-1}, 2^{d-1})$ [S1, unofficial]. *Note: Source [S1, unofficial] contains a typographical error writing the upper bound as $-2^{d-1}$; the correct mathematical range is $[-2^{d-1}, 2^{d-1})$.*

**Steps:**
1.  **Retrieve Position and Depth:** Get the position $p$ of the voxel $v$ and the current depth $d$ of the octree $o$ [S1, unofficial].
2.  **Boundary Check:** Check if $p$ is within the valid range $[-2^{d-1}, 2^{d-1})$ [S1, unofficial].
    *   If $p$ is **not** in this range, invoke the `grow(o)` function to expand the octree's spatial extent and update $d$ [S1, unofficial].
3.  **Insertion:** Recursively insert the voxel into the octree starting from the root [S1, unofficial]. This uses the voxel's bitstream to determine the path down the tree, creating intermediate nodes if they do not exist, and storing the voxel data at the leaf level corresponding to depth $d$ [S1, unofficial].
4.  **Return:** Return the updated octree $o'$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Node:
    def __init__(self):
        self.children = [None] * 8
        self.voxel_color_index = 0
        self.is_leaf = False

def insert_with_growth(voxel, octree):
    p = voxel.position
    d = octree.depth
    lower = -(1 << (d - 1))
    upper = (1 << (d - 1))
    # [G] Extend 1D range check from source to 3D bounds for all coordinates.
    if not (lower <= p.x < upper and lower <= p.y < upper and lower <= p.z < upper):
        octree = grow(octree)
    octree.root = insert_voxel_recursive(voxel, octree.root, voxel.bitstream, octree.depth)
    return octree

def insert_voxel_recursive(voxel, node, bitstream, depth):
    if depth == 0:
        return create_leaf_node(voxel)
    child_idx = extract_bits(bitstream, depth, 3)
    child = node.children[child_idx]
    if child is None:
        child = create_internal_node()
        node.children[child_idx] = child
    child = insert_voxel_recursive(voxel, child, bitstream, depth - 1)
    node.children[child_idx] = child
    return node

def extract_bits(bitstream, depth, num_bits):
    # [G] Extracts 3 bits from the bitstream corresponding to the coordinate offset at the current depth level.
    return (bitstream >> (depth * num_bits)) & ((1 << num_bits) - 1)

def create_leaf_node(voxel):
    node = Node()
    node.is_leaf = True
    node.voxel_color_index = voxel.color_index
    return node

def create_internal_node():
    node = Node()
    node.is_leaf = False
    return node

def grow(octree):
    # [G] Replaces the root with a new parent spanning a larger volume,
    # re-parenting the existing tree to accommodate the new position.
    new_root = create_internal_node()
    # Implementation-specific logic to re-parent old root and initialize new children
    # based on expansion direction is omitted; typically involves updating root pointer and depth.
    octree.root = new_root
    octree.depth += 1
    return octree
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point comparisons for boundary checks ($p \in [-2^{d-1}, 2^{d-1})$) must handle edge cases where $p$ is exactly on the boundary [S1, unofficial]. The interval is half-open, so $p = 2^{d-1}$ triggers growth, while $p = -2^{d-1}$ does not [S1, unofficial].
*   **Bitstream Consistency:** The bitstream used for insertion must be consistent with the coordinate system [G]. If the octree grows, the bitstream interpretation for existing nodes must remain valid relative to the new root [G].
*   **Memory Allocation:** Creating new nodes during insertion and growth can lead to memory fragmentation [G]. Efficient allocators or pool-based allocation are recommended [G].

## Subtopics

### [Octree-based Mesh Voxelization](3071-octree-based-mesh-voxelization.md)
Octree-based mesh voxelization converts a 3D triangle mesh into a sparse hierarchical voxel representation by recursively subdividing the mesh's bounding volume into eight equal sub-cubes and marking those intersecting the mesh as active. Unlike uniform grid voxelization, which wastes memory on empty space, this method builds a sparse structure where only occupied regions are stored, making it suitable for large or complex geometries. It differs from [Voxel Placement in Octree](3097-voxel-placement-in-octree.md) by focusing on the initial construction from geometry rather than dynamic insertion, and from [Dynamic Sparse Voxel Octree with Morton Codes](4099-dynamic-sparse-voxel-octree-with-morton-codes.md) by using a recursive subdivision approach rather than Morton-code-based spatial hashing for the initial fill [G].

### [Voxel Placement in Octree](3097-voxel-placement-in-octree.md)
Voxel Placement in Octree inserts a colored voxel into a Sparse Voxel Octree at a specific 3D coordinate, handling tree depth limits and node expansion. It solves the problem of dynamically maintaining a hierarchical spatial index where internal nodes may be collapsed and must be correctly expanded before further descent. It builds on [Octree Insertion with Growth](2387-octree-insertion-with-growth.md) for boundary handling and tree growth, and differs from [Dynamic Sparse Voxel Octree with Morton Codes](4099-dynamic-sparse-voxel-octree-with-morton-codes.md) by focusing on raw recursive insertion logic rather than spatial linearization.

### [Dynamic Sparse Voxel Octree with Morton Codes](4099-dynamic-sparse-voxel-octree-with-morton-codes.md)
A single-header C++ implementation of a dynamic sparse voxel octree using integer coordinates and Morton codes, designed for micro-optimized CPU-based voxel physics simulations in chunked procedural game worlds. It distinguishes itself by providing bulk allocation and deallocation operations alongside point queries, optimized for high-throughput voxel manipulation rather than just static storage. It builds on [Octree Insertion with Growth](2387-octree-insertion-with-growth.md) by providing the concrete data structures and Morton code integration required for efficient spatial indexing.

### [Octree Node Insertion and Parent Finding](12106-octree-node-insertion-and-parent-finding.md)
This method traverses a sparse voxel octree to locate or create the parent node for a specific coordinate $(x,y,z)$ at a given detail level, effectively growing the tree structure dynamically as needed. It serves as the foundational traversal logic for the broader [Octree Insertion with Growth](2387-octree-insertion-with-growth.md) process.

### [Sparse Voxel Octree Layer Construction](14731-sparse-voxel-octree-layer-construction.md)
Sparse Voxel Octree Layer Construction constructs the next hierarchical level of a sparse voxel octree by grouping eight child nodes from the current layer into a single parent node. It differs from sibling methods like [Octree Insertion with Growth](2387-octree-insertion-with-growth.md) by operating on bulk layers rather than individual dynamic insertions, and from [Voxel Placement in Octree](3097-voxel-placement-in-octree.md) by handling the structural promotion of existing nodes rather than initial placement. This method is essential for building the tree structure from leaf nodes upward.

### Octree Building Pass
*   **Definition:** Builds the octree from voxel fragments, averaging leaf node values when multiple voxels fall into the same node [S2, unofficial].
*   **Steps:** Build octree using steps described in OpenGL Insights Chapter. Average octree leaf node values when different voxels fall into the same node [S2, unofficial].
*   **Layout:**
    *   **Octree node buffer:** Stores octree/voxel node data. 8 nodes are grouped into 1 tile [S2, unofficial]. Each octree node is 28 bytes: first 4 bytes store child tile index, next 24 bytes store neighbor node byte offset from start of octree node buffer [S2, unofficial].
    *   **Octree leaf node:** Stores voxel data directly, using 16 bytes [S2, unofficial]. First 4 bytes store bit flag indicating if voxel is from static mesh (not overwritten by dynamic). 1 byte counter stored with voxel normal for averaging when different voxel fragments fall into same voxel [S2, unofficial].
    *   **3D texture:** Stores reflected radiance and alpha from direct lighting at that voxel [S2, unofficial]. Assumes all surface reflect light diffusely, so only 1 3D texture is used (different from paper storing incoming radiance) [S2, unofficial]. Indexed by child node tile index [S2, unofficial].

### Surfel Addition to Octree
*   **Definition:** Adds a surfel to the octree, recursively descending to leaf nodes, and subdividing if the leaf exceeds MAX_SURFEL_COUNT [S3, unofficial].
*   **Steps:**
    1.  Check if surfel is inside node using `inside(obj)`; if not, return 0 [S3, unofficial].
    2.  If node has children, loop over 8 children, recursively call add on each, sum results, increment `_surfelCount`, and return sum [S3, unofficial].

### [Dynamic Octree Expansion](4275-dynamic-octree-expansion.md)
*   **Definition:** Dynamic Octree Expansion is the mechanism used to grow a Sparse Voxel Octree when a voxel insertion request falls outside the current bounding volume [G]. It replaces the root node with a new parent that spans a larger volume, allowing the tree to accommodate data without pre-allocating a fixed grid [G]. It differs from static expansion by dynamically allocating a new root and re-parenting the existing tree, whereas sibling methods like [Voxel Placement in Octree](3097-voxel-placement-in-octree.md) assume the tree already has sufficient capacity [G].
*   **Steps:**
    1.  Call `EnlargeCorners(dir)` to compute `newCornerIdx`, `oldCornerIdx`, and offset based on the expansion direction [G].
    2.  Initialize an array of 8 child pointers (`rootChildren`) to `nullptr`, then assign the current root node to `rootChildren[oldCornerIdx]` [G].
    3.  Create a new empty octree node at `rootChildren[newCornerIdx]` with size `m_size`, position `m_position + offset`, and depth 1 [G].
    4.  Construct a new `OctreeChildren` struct with a bitmask containing only the old and new children, and the `rootChildren` array [G].
    5.  If expanding in a negative direction (xminus, yminus, or zminus), update the root position by adding the offset [G].
    6.  Double the octree size (`m_size *= 2`) and replace the root node with a new Octree initialized with the new children, updated size, and updated position [G].
*   **Pitfall:** The offset calculation for `xplus` uses `glm::vec3(m_size, 0, 0)` but is marked as unused in a comment, indicating a potential bug or placeholder that should be zeroed or properly utilized [G].

### Octree Node Management
*   **Definition:** Methods to add or remove blocks (filled cells) in a quadtree, automatically splitting full nodes into children or merging empty children into a full/empty node [S4, unofficial].
*   **Steps:**
    1.  In `add_block`, if node is full, return immediately [S4, unofficial].
    2.  If node size is 1, set `is_full = true` and return [S4, unofficial].
    3.  If node is a leaf (no children) and not full, split it by calling `devide(false)` (note typo in source), then recursively add to the correct child based on relative position [S4, unofficial].
    4.  Determine child index for position `pos`: calculate `rel_pos = pos - self.position` [S4, unofficial]. Child 0 if `rel_pos.x < size/2 && rel_pos.y < size/2` [S4, unofficial]. Child 1 if `rel_pos.x < size && rel_pos.y < size/2` [S4, unofficial]. Child 2 if `rel_pos.x < size/2 && rel_pos.y < size` [S4, unofficial]. Child 3 otherwise [S4, unofficial].
    5.  If node has children, recursively add to the correct child [S4, unofficial]. After recursion, check if all children are full [S4, unofficial]. If so, merge: set `is_full = true`, `children = None` [S4, unofficial].
    6.  If node size is 1, set `is_full = false` and return [S4, unofficial].
*   **Layout:** `QuadtreeNode` struct: `is_full: bool`, `children: Option<[Box<QuadtreeNode>;4]>`, `size: i32`, `position: IVec2` [S4, unofficial].

### Variable Error Octree Construction
*   **Definition:** An octree construction strategy that uses a variable error bound depending on the distance to the surface, reducing memory consumption far from the surface while maintaining accuracy near it [S5].
*   **Steps:** During sphere marching, move forward using $f(x)(1 - \delta)$ to ensure the step size is an underestimation of the real distance, preventing skipping the isosurface [S5].
*   **Formula:** The maximum allowed error is redefined as $\epsilon + \delta |f(x)|$, where $\epsilon$ is the base error, $f$ is the input distance function, $x$ is the current position, and $\delta$ is the hyperparameter [S5].
*   **Parameter:** Hyperparameter $\delta$ controls the variable error term. Typical value: 0.1 [S5].

### Voxel Tree Injection
*   **Definition:** Deterministically places voxel trees into chunks by stamping tree blocks, ensuring cross-chunk safety and gameplay consistency [S6, unofficial].
*   **Steps:** Compute tree positions for the chunk and neighboring chunks within tree extent range. Filter by per-template placement rules (material, biome, slope, elevation) [S6, unofficial]. Stamp tree blocks only within the chunk's voxel bounds [S6, unofficial].
*   **Layout:** `FVoxelTreeInstance`: BaseVoxel (FIntVector), TemplateIndex (int32), Seed (uint32). `FVoxelTreeVoxel`: GlobalVoxel (FIntVector), MaterialID (uint8), bTrunk (bool) [S6, unofficial].

### OBJ Voxelization
*   **Definition:** Converts a Wavefront .obj mesh into a set of voxels and inserts them into a SparseVoxelOctree [S7, unofficial].
*   **Layout:** The OBJ loader exposes vertex positions via `obj.data.position`, an array of 3D coordinates. Polygon vertex indices are stored in `poly.0` as a list of index tuples [S7, unofficial].
*   **Code:** Fan triangulation iterates over polygon vertices, constructing triangles by connecting the first vertex to each subsequent pair, and pushes them to a triangle buffer [S7, unofficial].
*   **Pitfalls:**
    *   Fan triangulation assumes all input polygons are convex; non-convex polygons will produce incorrect, intersecting triangles or holes [S7, unofficial].
    *   Polygons with fewer than three vertices are invalid and must be skipped to prevent indexing errors [S7, unofficial].
    *   Vertex indices in polygon definitions must be validated against the position array length to avoid out-of-bounds memory access [S7, unofficial].
    *   Large OBJ files can consume significant memory if all triangles are collected before voxelization; batch processing or streaming is recommended for production [S7, unofficial].
*   **Usage:** Implemented in `client/src/plugins/environment/systems/voxels/octree.rs` as a public method on `SparseVoxelOctree` [S7, unofficial].

### Dynamic Voxel Management with Octree
*   **Definition:** A system for on-the-fly voxel allocation and searching using an octree structure, where voxels are the leaf nodes and basic scene units, allowing dynamic growth in unexplored areas [S8].
*   **Steps:**
    1.  Initialize leaf nodes corresponding to unobserved scene areas as empty [S8].
    2.  When a new frame is tracked, back-project its depth map into 3D points and transform them by the estimated camera pose [S8].
    3.  Allocate new voxels for any point that does not fall into an existing voxel, using the octree for fast allocation and retrieval [S8].

### Octree Creation via Factory
*   **Definition:** Creates a certain OcTree using the factory pattern [S9].
*   **Parameter:** `id`: string. Unique ID of OcTree [S9]. `res`: double. Resolution of OcTree [S9].
*   **Pitfall:** Returns NULL if the ID is unknown [S9].

## Operating characteristics
*   **Time Complexity:** Insertion is $O(d)$ where $d$ is the depth of the octree, assuming constant-time node creation and bitstream extraction [S1, unofficial]. Growth operations may involve restructuring the root, which is $O(1)$ if only the root is updated, but may require updating references if the tree is shared [S1, unofficial].
*   **Memory Complexity:** Memory usage is proportional to the number of non-empty nodes [S1, unofficial]. The naive node structure uses 72 bytes (64-bit) or 40 bytes (32-bit) per node [S1, unofficial]. More compact representations (e.g., 28 bytes per node in tile-based structures) can reduce this overhead [S2, unofficial].
*   **Scaling:** The method scales well with sparse data, as it only allocates nodes for occupied regions [S1, unofficial]. However, frequent growth operations can lead to memory fragmentation if not managed with a pool allocator [S1, unofficial].
*   **Strengths:** Dynamic boundary handling allows for arbitrary scene sizes without pre-allocation [S1, unofficial]. Simple recursive structure is easy to implement [S1, unofficial].
*   **Limitations:** Naive node structures have high memory overhead [S1, unofficial]. Bitstream management can be complex [S1, unofficial]. Growth operations may invalidate existing pointers if not handled carefully [S1, unofficial].
*   **When to Use:** Suitable for dynamic scenes where the spatial extent is unknown or changes frequently [S1, unofficial].
*   **When Not to Use:** Not suitable for static scenes with known bounds where a fixed grid or pre-allocated octree would be more memory-efficient [S1, unofficial].

## Background
The concept of dynamic octree insertion with growth is rooted in the need for efficient spatial indexing in computer graphics, particularly for global illumination techniques like voxel cone tracing [S1, unofficial]. The specific algorithm described in [S1, unofficial] originates from a thesis on Sparse Voxel Octree compression and efficiency for global illumination calculation [S1, unofficial]. The approach of growing the octree dynamically to handle boundary conditions is a common technique in dynamic scene rendering, allowing for the integration of new geometry without rebuilding the entire structure [S1, unofficial]. Variants of this method are used in various rendering engines and simulation tools, often optimized with Morton codes or tile-based structures for better cache performance [S2, S4, unofficial].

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
