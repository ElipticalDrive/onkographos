# Sparse Voxel Octree Construction (Basic Version)
Also called: Basic SVO Construction, SVO Construction, basic version

## Overview
Sparse Voxel Octree Construction (Basic Version) builds a hierarchical Sparse Voxel Octree (SVO) from a stream of non-empty voxel leaves by maintaining per-depth queues and merging nodes when queues fill up [S4]. It differs from its siblings, such as [Brute Force SVO Construction](1704-brute-force-svo-construction.md) and [Sparse Voxel Octree Construction via Morton Code Sorting](2227-sparse-voxel-construction-via-morton-code-sorting.md), by processing the input in a single streaming pass without requiring the entire tree to reside in memory or pre-sorting all points globally [S4][S2, unofficial]. It is chosen for its out-of-core capability and algorithmic simplicity, but is limited by slower performance relative to optimized variants due to the overhead of processing empty nodes individually [S4].

## How it works
**Inputs and Outputs:**
- Input: A stream of non-empty voxel leaves, typically represented by their Morton codes and associated data (e.g., color) [S4].
- Output: A serialized Sparse Voxel Octree, written to disk or memory, where nodes are stored with spatial locality (siblings adjacent) [S4].

**Data Structures:**
- **Queues:** An array of queues, one for each depth level $d$ from $0$ (root) to $D$ (max depth). Each queue holds node descriptors (indices or references) [S4].
- **Node Layout:** The output SVO uses a compact representation: 24 bytes per node, consisting of a 64-bit reference to the first child, a 1-byte offset for each of the 8 children, and a 64-bit reference to the node's data (e.g., color) [S4].
- **Alternative Layout (In-Memory/Top-Down):** Some implementations use a node structure with 8 32-bit child pointers, a 32-bit RGBA emission value (alpha used for padding), and a 32-bit integer indicating leaf status and depth [S1, unofficial]. The depth field uses the most significant bit for the leaf flag and the lower 31 bits for depth [S1, unofficial]. Child index $i$ is calculated as $i = f(x) \cdot 4 + f(y) \cdot 2 + f(z)$, where $f(a)=1$ if the child resides in the upper half of axis $a$ [S1, unofficial].

**Algorithm Steps:**
1. Initialize empty queues for each depth level $d \in [0, D]$ [S4].
2. While the input stream is not empty:
    a. Consume the next leaf node $l$ from the input stream [S4].
    b. Determine the depth $d$ of leaf $l$ from its Morton code or input stream properties [S4].
    c. Push $l$ onto `queues[d]` [S4].
    d. Set a depth counter $d_{curr} = d$.
    e. While $d_{curr} > 0$ and `queues[d_{curr}]` is full:
        i. Create an internal node $p$.
        ii. Set the children of $p$ to the child offsets (or indices) of the elements currently in `queues[d_{curr}]` [S4].
        iii. Write the non-empty elements of `queues[d_{curr}]` to the output (disk) [S4].
        iv. Clear `queues[d_{curr}]` [S4].
        v. Push the new internal node $p$ onto `queues[d_{curr} - 1]` [S4].
        vi. Decrement $d_{curr}$ by 1.
3. After the input stream is exhausted, flush any remaining nodes from all queues to the output [S4].

**Parameters:**
- **Max Depth ($D$):** Determined by the world side length in voxels. For a world side length of 512 voxels, depth is 9 (levels 0-8) [S3, unofficial].
- **Queue Size:** The capacity of each queue determines when merging occurs. In the basic version, this is fixed or limited by available memory [S4].

**Edge Cases and Pitfalls:**
- **Empty Nodes:** The basic version processes empty nodes individually, leading to significant overhead if the scene is sparse [S4].
- **Boundary Conditions:** Nodes intersecting the boundary of the source volume must always be split to guarantee an accurate representation [S1, unofficial].
- **Out-of-Bounds:** If a voxel coordinate exceeds the grid size, it is treated as empty (index 0) [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_svo_basic(input_stream, world_size, queue_capacity):
    # Max depth derived from world size (power of two)
    MAX_DEPTH = world_size.bit_length() - 1
    
    # Initialize queues for each depth level
    queues = [[] for _ in range(MAX_DEPTH + 1)]
    output_buffer = []
    
    for leaf in input_stream:
        # Depth is derived from the Morton code or provided by the stream
        depth = leaf.depth
        
        # Push leaf to corresponding queue
        queues[depth].append(leaf)
        
        # Try to merge nodes up the tree
        d = depth
        while d > 0 and len(queues[d]) == queue_capacity:
            # Create internal node from full queue
            internal_node = make_internal_node(queues[d])
            
            # Write non-empty elements of current queue to output
            write_to_output(queues[d], output_buffer)
            
            # Clear current queue
            queues[d] = []
            
            # Push new internal node to parent queue
            queues[d - 1].append(internal_node)
            
            # Move up
            d -= 1
            
    # Flush remaining nodes from all queues
    for d in range(MAX_DEPTH + 1):
        if queues[d]:
            write_to_output(queues[d], output_buffer)
            
    return output_buffer

def make_internal_node(children):
    # Creates an internal node from a list of 8 child descriptors
    return {"type": "internal", "children": children}

def write_to_output(queue, output_buffer):
    # Serializes nodes in the queue to the output buffer
    for node in queue:
        output_buffer.append(node)
```

## Subtopics

### [Brute Force SVO Construction](1704-brute-force-svo-construction.md)
Brute Force SVO Construction is a top-down algorithm that builds a complete Sparse Voxel Octree (SVO) in main memory by recursively subdividing the world space, followed by a depth-first search to prune empty branches. It differs from its siblings, such as [Out-of-Core SVO Construction via Morton Order](1885-out-of-core-svo-construction-via-morton-order.md) and [Sparse Voxel Octree Construction via Morton Code Sorting](2227-sparse-voxel-construction-via-morton-code-sorting.md), by requiring the entire octree structure to reside in memory during construction and relying on post-construction pruning rather than incremental merging or sorting. This approach is chosen for its implementation simplicity and recursive clarity, but is limited by high memory consumption and poor cache coherence due to scattered node allocation.

### [Out-of-Core SVO Construction via Morton Order](1885-out-of-core-svo-construction-via-morton-order.md)
This method constructs a Sparse Voxel Octree (SVO) from voxel grid data sorted in Morton order by reading voxels in groups of eight, generating parent nodes, and flushing buffers to disk to manage memory constraints. It builds on [Sparse Voxel Octree Construction (Basic Version)](1694-sparse-voxel-octree-construction-basic-version.md) and differs from point-based global illumination methods (e.g., Tabellion EGSR2011) by leveraging the fact that voxel data spans the whole grid space, which eliminates the need for a top-down search to find parent nodes.

### [Sparse Voxel Octree Construction (Optimized Version)](1900-sparse-voxel-octree-construction-optimized-version.md)
This method constructs a Sparse Voxel Octree (SVO) from a stream of non-empty voxel Morton codes by optimizing the handling of empty space. Unlike the basic version, which inserts empty child nodes individually, this approach calculates the number of empty nodes between consecutive input leaves and directly inserts empty parent nodes into higher-level queues. This reduces the number of queue operations significantly, as pushing back $2^d$ empty nodes is equivalent to pushing back a single node at the level above. It builds on [Sparse Voxel Octree Construction (Basic Version)](1694-sparse-voxel-octree-construction-basic-version.md).

### [Sparse Voxel Octree Construction via Morton Code Sorting](2227-sparse-voxel-octree-construction-via-morton-code-sorting.md)
This method constructs a static Sparse Voxel Octree (SVO) from a set of 3D points or voxels by converting them to Z-order (Morton) codes, sorting them for spatial locality, and recursively partitioning the sorted array into octree nodes and leaf voxels. It differs from dynamic insertion methods by pre-sorting all points into Morton order, which guarantees spatial locality and allows $O(1)$ range queries via binary search instead of tree traversal during construction.

### [Dynamic Octree Growth Algorithm](2375-dynamic-octree-growth-algorithm.md)
The Dynamic Octree Growth Algorithm constructs a Sparse Voxel Octree (SVO) by dynamically increasing its depth and spatial extent as new voxels are processed, rather than pre-calculating the size from the input data. It handles both positive and negative coordinates by centering the root at the boundary between -1 and 0, ensuring the tree grows to encompass all input data without pre-calculating the scene's bounding box. It differs from static voxelization by adapting resolution locally and handling boundary conditions through recursive growth.

### [Sparse Voxel Octree Construction (Queue-Based Collapse)](2457-sparse-voxel-octree-construction-queue-based-collapse.md)
This method constructs a Sparse Voxel Octree (SVO) from a stream of indexed leaves by maintaining a fixed-size array of queues, one per tree depth level, and collapsing homogeneous subtrees into single leaf or invalid nodes to compress the structure. It differs from brute-force or sorting-based builders by processing leaves in a single pass without requiring full in-memory tree storage or pre-sorting.

### [Sparse Voxel Octree (SVO) Builder](2617-sparse-voxel-octree-svo-builder.md)
The Sparse Voxel Octree (SVO) Builder constructs a hierarchical Sparse Voxel Octree from a flat list of voxelized geometry fragments using GPU compute shaders. It solves the problem of efficiently converting triangle meshes into a compact, hierarchical voxel representation, reducing memory consumption compared to dense grids. Unlike brute-force grid approaches, it only allocates nodes for occupied regions, building the tree level-by-level from leaves to the root. It differs from [Sparse Voxel Octree Construction (Basic Version)](1694-sparse-voxel-octree-construction-basic-version.md) by relying on parallel compute shader dispatches for flagging and allocation rather than CPU-side queue merging.

### SSVDAG Construction Algorithm
SSVDAG Construction Algorithm is an out-of-core, bottom-up external-memory algorithm that reduces an SVO to a minimal Symmetry-aware Sparse Voxel DAG (SSVDAG) [S5, unofficial]. It operates by alternating phases at each level of the octree hierarchy: clustering nodes representing similar subtrees (identical up to a similarity transform) and replacing them with a single representative node; replacing pointers in the higher level with tagged pointers encoding the transform; and sorting representatives by reference count for variable-bit-rate encoding [S5, unofficial]. It assumes the original scene has geometric redundancy (many subtrees similar with respect to a reflective transformation) [S5, unofficial].

## Operating characteristics
- **Time Complexity:** Processes each non-empty voxel once; merging is bounded by tree depth $D$. The basic version spends significant time processing empty nodes, making it slower than optimized variants [S4].
- **Memory Complexity:** $O(D \cdot Q)$, where $D$ is the max depth and $Q$ is the queue capacity. The basic version uses low memory (~1.6 MB) compared to in-core methods, but more than optimized variants that batch empty nodes [S4].
- **Measured Performance:** On a Dell Precision T7500 workstation (Intel Xeon X5650 CPU, 7200 RPM SATA II disk), the out-of-core method using 128 MB or 1 GB memory is roughly as fast as an in-core method using 8 GB memory, but uses up to 64 times less memory [S4]. The optimized version is over two orders of magnitude faster than the non-optimized (basic) version because the basic version spends significant time processing empty nodes [S4].
- **Strengths:** Out-of-core capability, simplicity, streaming input support [S4].
- **Limitations:** Slow due to individual empty node processing, though memory usage remains low [S4].
- **When to use:** When memory is strictly constrained and streaming construction is required, or as a baseline for out-of-core processing [S4].
- **When not to use:** When performance is critical and the scene is sparse, or when an in-core builder is feasible [S4].

## Background
The Sparse Voxel Octree (SVO) is a hierarchical representation of a voxel grid where nodes store 8 child descriptors. Each child descriptor is either 0 (empty subtree), a high-bit set value indicating a solid leaf with packed RGB8 color in the lower 24 bits, or an index into a flat storage buffer of nodes [S3, unofficial]. The basic construction algorithm was introduced in "Out-of-Core Construction of Sparse Voxel Octrees" by Laine and Karras (2013) [S4]. It is used in volume rendering and ray tracing contexts [S1, unofficial], and serves as a foundation for compression-domain tracing of high-resolution geometric scenes [S5, unofficial]. The structure supports efficient traversal and rendering of large voxel datasets [S1, unofficial].

## Sources
[S1] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
[S2] hsafari68/Voxelerate, https://github.com/hsafari68/Voxelerate, fetched 2026-10-26 (unofficial)
[S3] scarlyle0/voxel-compare, https://github.com/scarlyle0/voxel-compare, fetched 2026-10-27 (unofficial)
[S4] Out-of-Core Construction of Sparse Voxel Octrees, https://graphics.cs.kuleuven.be/publications/BLD13OCCSVO/BLD13OCCSVO_paper.pdf, fetched 2026-10-27
[S5] Symmetry-aware Sparse Voxel DAGs (SSVDAGs) for compression-domain tracing of high-resolution geometric scenes, https://albertojaspe.net/publications/2017-JCGT-ssvdags.pdf, fetched 2026-10-24 (unofficial)
