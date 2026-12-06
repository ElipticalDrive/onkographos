# GPU-based Octree Generation

Also called: Fixed-Partition Octree Generation, GPU Octree Construction, Lauterbach/Ziegler Octree Construction

## Overview
This method generates an octree data structure on the GPU by partitioning the input volume into equal-sized cubes of $32 \times 32 \times 32$ voxels, unlike [Sparse Voxel Octree (SVO) Builder](2617-sparse-voxel-octree-svo-builder.md) which only subdivides non-empty regions [S1, unofficial]. It solves the problem of efficiently initializing hierarchical traversal structures for raycasting by allowing all GPU threads to process the volume simultaneously, albeit at the cost of generating nodes for empty space [S1, unofficial]. It differs from standard SVO builders by explicitly partitioning the volume into fixed-size blocks to simplify compute shader dispatch and memory layout, whereas variants like [FlagOctree Construction](16509-flagoctree-construction.md) or [Histogram Pyramid-based Octree Construction](20299-histogram-pyramid-based-octree-construction.md) use reduction-based approaches to handle sparsity more efficiently [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume grid of size $n \times n \times n$. A function `getData(currentVoxel)` returns the density/value at a voxel coordinate.
*   **Output:** An array of `OctreeEntry` structures representing the octree. The array simulates a linked list where each node points to its children.

**Data Structures:**
*   **OctreeEntry:** A 64-bit structure consisting of two integers (fields not explicitly named in source, but logically `hasData`/`data` and `childrenStartIndex`).
    *   `data` (or `hasData`): A bitmask indicating which child octants contain data.
    *   `childrenStartIndex`: The index in the `outputOctree` array where the children of this node begin.
*   **Array Layout:** The octree is stored in a flat array. The root is at index 0. Children of a node at index $i$ are stored contiguously starting at `outputOctree[i].childrenStartIndex`.

**Parameters:**
*   **Partition Size:** $32 \times 32 \times 32$ voxels per cube [S1, unofficial].
*   **Minimum Node Size ($\epsilon$):** 32 voxels [S1, unofficial].
*   **Max Depth:** Determined by volume size $n$ and partition size. For $n=512$, depth is derived from $\log_2(512/32) = 4$ levels of subdivision below the root partition [S1, unofficial].

**Algorithm Steps:**
1.  **Dispatch:** Launch a compute shader with a thread group size of $4 \times 4 \times 4$ (64 threads per group). The total number of threads dispatched corresponds to the volume dimensions, effectively one thread per voxel in the $n \times n \times n$ grid [S1, unofficial].
2.  **Empty Check:** Each thread reads the voxel value at its global coordinate `currentVoxel`. If `getData(currentVoxel) < 1`, the thread returns immediately [S1, unofficial].
3.  **Update Octree:** If the voxel is non-empty, call `updateOctree(currentVoxel)` [S1, unofficial].
4.  **Hierarchical Traversal:** Inside `updateOctree`:
    *   Calculate the relative octant index of the voxel at depth 1.
    *   Mark the root node (`outputOctree[0]`) as having data by setting the first bit of its `data` field.
    *   Initialize `nextIndex` to the index of the first child of the root that corresponds to the voxel's octant.
    *   Loop from `depth = 1` to `maxDepth`:
        *   Retrieve the current node at `nextIndex`.
        *   Set the first bit of the current node's `data` field to mark existence.
        *   Calculate the relative octant index for the next depth level (`depth + 1`).
        *   Calculate the `nextIndex` for the next iteration as `current.childrenStartIndex + relativeIndex`.
        *   Update the current node's `childrenStartIndex` if necessary (implied by the linked-list simulation logic, though the source code snippet primarily updates the `data` bit; the `childrenStartIndex` must be initialized or managed to point to the correct child block) [S1, unofficial].

**Formulas:**
*   **Total Array Elements:** For volume size $n$ and partition size 32, the total number of elements in the octree array is:
    $$ \sum_{i=0}^{n/32} \frac{1 - 8^{n/32 + 1}}{1 - 8} $$
    For $n=512$ and $\epsilon=32$, this results in 4681 elements [S1, unofficial].
*   **Relative Index Calculation:**
    $$ \text{calculateRelativeIndex}(v, d) = \left\lfloor \frac{v}{\text{size} \gg d} \right\rfloor $$
    where `size` is the volume dimension $n$, and `>>` is a bitwise right shift (division by power of 2) [S1, unofficial].
*   **Octant Index:**
    $$ \text{calculateOctant}(\vec{p}, d) = \text{calculateRelativeIndex}(p_x, d) + \text{calculateRelativeIndex}(p_z, d) \times 2 + \text{calculateRelativeIndex}(p_y, d) \times 4 $$
    This maps 3D coordinates to an octant index $0-7$ [S1, unofficial].
*   **Relative Octant:**
    $$ \text{calculateRelativeOctant}(\vec{p}, d) = \text{calculateOctant}(\vec{p} \pmod{\text{size} \gg (d - 1)}, d) $$
    This calculates the position within the current node's local coordinate space [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
SIZE = 512  # Volume dimension n
MAX_DEPTH = 4  # Derived from SIZE / 32

# Data Structure
class OctreeEntry:
    data: int  # Bitmask of occupied children
    children_start_index: int  # Index in output_octree array

# Global State
output_octree: List[OctreeEntry] = [OctreeEntry(0, 0)] * 4681  # Pre-allocated

def calculate_relative_index(v: int, d: int) -> int:
    # Division by power of two using bit shift
    return v // (SIZE >> d)

def calculate_octant(pos: int3, d: int) -> int:
    rx = calculate_relative_index(pos.x, d)
    rz = calculate_relative_index(pos.z, d)
    ry = calculate_relative_index(pos.y, d)
    return rx + rz * 2 + ry * 4

def calculate_relative_octant(pos: int3, d: int) -> int:
    # Modulo by power of two using bitwise AND
    mod_val = SIZE >> (d - 1)
    local_pos = int3(pos.x % mod_val, pos.y % mod_val, pos.z % mod_val)
    return calculate_octant(local_pos, d)

def update_octree(current_voxel: int3):
    # Start at root
    # Mark root as having data
    output_octree[0].data |= 1
    
    # Calculate initial child index
    # Note: The source code uses 'relativeIndex + 1' for nextIndex initially,
    # implying a specific indexing scheme where index 0 is root, and children
    # start at 1. This logic assumes the array is packed such that the first
    # child of the root is at index 1.
    relative_index = calculate_relative_octant(current_voxel, 1)
    next_index = relative_index + 1
    
    for depth in range(1, MAX_DEPTH + 1):
        current_node = output_octree[next_index]
        
        # Mark this node as having data
        current_node.data |= 1
        
        # Calculate relative octant for the next deeper level
        relative_index = calculate_relative_octant(current_voxel, depth + 1)
        
        # Move to the child node
        # The source code implies childrenStartIndex is already set or managed
        # to point to the correct block of children.
        next_index = current_node.children_start_index + relative_index

# Compute Shader Entry Point
def compute_shader(current_voxel: int3):
    if get_data(current_voxel) < 1:
        return
    update_octree(current_voxel)
```

**Edge Cases and Pitfalls:**
*   **Performance:** The algorithm performs divisions with remainder, which are expensive on GPU hardware, even though divisions by powers of two are replaced by bit shifts [S1, unofficial].
*   **Inefficiency:** The time complexity is $O(n^3)$, making it inefficient for large volumes compared to sparse methods [S1, unofficial].
*   **False Positives:** The fixed-partition approach may generate nodes for empty regions, leading to false positives during traversal if not handled correctly [S1, unofficial].
*   **Initialization:** The `childrenStartIndex` for each node must be correctly initialized to point to the contiguous block of memory reserved for its children. The source code snippet assumes this is managed, but does not show the allocation logic for `childrenStartIndex` values, only their usage [S1, unofficial].

## Subtopics

### [Histogram Pyramid-based Octree Construction](20299-histogram-pyramid-based-octree-construction.md)
This method initializes pointer-based octrees by parallelizing the construction of internal and leaf node lists using histogram pyramids. It differs from standard SVO builders by explicitly separating internal and leaf structures during the GPU-based reduction phase, allowing for efficient pointer resolution via co-traversal.

### [FlagOctree Construction](16509-flagoctree-construction.md)
A variant that uses flag-based mechanisms to determine node occupancy, differing from the fixed-partition approach by potentially adapting to sparsity more dynamically.

### [Sparse Voxel Octree Construction via GPU Coarse-to-Fine Voxelization](21316-sparse-voxel-octree-construction-via-gpu-coarse-to-fine-voxe.md)
A method that builds the octree using a coarse-to-fine voxelization strategy, contrasting with the direct fixed-partition generation.

## Operating characteristics
*   **Time Complexity:** $O(n^3)$, where $n$ is the volume dimension. This is considered inefficient for large volumes [S1, unofficial].
*   **Memory Complexity:** The array size is determined by the formula $\sum_{i=0}^{n/32} \frac{1 - 8^{n/32 + 1}}{1 - 8}$. For a $512^3$ volume with min node size 32, the array has 4681 elements, occupying approximately 37 KB [S1, unofficial].
*   **Performance:** The algorithm is designed for initial construction only. It is not suitable for dynamic updates of partial volumes because modifying part of the volume requires reconstructing or significantly updating the octree structure [S1, unofficial].
*   **Strengths:** Simple implementation on GPU compute shaders; uniform thread dispatch; easy to reason about for fixed-size partitions.
*   **Limitations:** High memory usage for empty space; slow due to $O(n^3)$ complexity and expensive division/modulo operations; not sparse.
*   **When to Use:** Initial construction of a static volume where simplicity of implementation is prioritized over performance, or for small volumes.
*   **When Not to Use:** Large dynamic volumes, sparse data sets, or when memory efficiency is critical.

## Background
The method was presented by Lauterbach et al. [27] as an efficient bottom-up generation scheme, and by Ziegler [49] as a parallel algorithm using a full volume to construct a sparse octree, based on histogram pyramids [S2, unofficial]. The specific fixed-partition implementation described here is detailed in a thesis by Enes Hergül [S1, unofficial]. It is used as a baseline or initial construction method in GPU-based volume rendering pipelines, particularly where the overhead of more complex sparse construction algorithms is not justified by the data sparsity.

## Sources
[S1] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S2] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
