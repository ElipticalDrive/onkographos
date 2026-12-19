# GPU-based Octree Generation

Also called: Fixed-Partition Octree Generation, GPU Octree Construction, Lauterbach/Ziegler Octree Construction

## Overview
This method generates an octree data structure on the GPU by partitioning the input volume into equal-sized cubes of $32 \times 32 \times 32$ voxels, unlike [Sparse Voxel Octree (SVO) Builder](2617-sparse-voxel-octree-svo-builder.md) which only subdivides non-empty regions [S1, unofficial]. It solves the problem of efficiently initializing hierarchical traversal structures for raycasting by allowing all GPU threads to process the volume simultaneously, albeit at the cost of generating nodes for empty space [S1, unofficial]. It differs from standard SVO builders by explicitly partitioning the volume into fixed-size blocks to simplify compute shader dispatch and memory layout, whereas variants like [FlagOctree Construction](16509-flagoctree-construction.md) or [Histogram Pyramid-based Octree Construction](20299-histogram-pyramid-based-octree-construction.md) use reduction-based approaches to handle sparsity more efficiently [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume grid of size $n \times n \times n$ and a function `getData(currentVoxel)` that returns the density or value at a voxel coordinate [S1, unofficial].
*   **Output:** A flat array of `OctreeEntry` structures representing the octree, where the array simulates a linked list of nodes [S1, unofficial].

**Data Structures:**
*   **OctreeEntry:** A 64-bit structure consisting of two integers: `data` (a bitmask indicating which child octants contain data) and `childrenStartIndex` (the array index where the node's children begin) [S1, unofficial].
*   **Array Layout:** The octree is stored in a flat array with the root at index 0 [S1, unofficial]. Children of a node at index $i$ are stored contiguously starting at `outputOctree[i].childrenStartIndex` [S1, unofficial].

**Parameters:**
*   **Partition Size:** $32 \times 32 \times 32$ voxels per cube [S1, unofficial].
*   **Minimum Node Size ($\epsilon$):** 32 voxels [S1, unofficial].
*   **Max Depth:** Determined by volume size $n$ and partition size, calculated as $d = \log_2(n/32)$ [S1, unofficial]. For $n=512$, the depth is 4 [S1, unofficial].

**Algorithm Steps:**
1.  **Dispatch:** Launch a compute shader with a thread group size of $4 \times 4 \times 4$, yielding 64 threads per group [S1, unofficial]. The total thread count matches the volume dimensions, assigning one thread per voxel in the $n \times n \times n$ grid [S1, unofficial].
2.  **Empty Check:** Each thread reads the voxel value at its global coordinate `currentVoxel` [S1, unofficial]. If `getData(currentVoxel) < 1`, the thread returns immediately [S1, unofficial].
3.  **Update Octree:** If the voxel is non-empty, the thread calls `updateOctree(currentVoxel)` [S1, unofficial].
4.  **Hierarchical Traversal:** Inside `updateOctree`:
    *   Calculate the relative octant index of the voxel at depth 1 [S1, unofficial].
    *   Mark the root node (`outputOctree[0]`) as having data by setting the first bit of its `data` field [S1, unofficial].
    *   Initialize `nextIndex` to `relativeIndex + 1` [S1, unofficial].
    *   Loop from `depth = 1` to `maxDepth`:
        *   Retrieve the current node at `nextIndex` [S1, unofficial].
        *   Set the first bit of the current node's `data` field to mark existence [S1, unofficial].
        *   Calculate the relative octant index for the next depth level (`depth + 1`) [S1, unofficial].
        *   Calculate the `nextIndex` for the next iteration as `current.childrenStartIndex + relativeIndex` [S1, unofficial].

**Formulas:**
*   **Total Array Elements:** For subdivision depth $d$, the total number of elements in the octree array is the sum of a geometric series:
    $$ \sum_{i=0}^{d} 8^i = \frac{8^{d+1}-1}{7} $$
    where $d = \log_2(n/32)$ [S1, unofficial]. For $n=512$ and $\epsilon=32$, this yields 4681 elements [S1, unofficial].
*   **Relative Index Calculation:**
    $$ \text{calculateRelativeIndex}(v, d) = \left\lfloor \frac{v}{\text{size} \gg d} \right\rfloor $$
    where `size` is the volume dimension $n$, and `>>` denotes a bitwise right shift (division by a power of two) [S1, unofficial].
*   **Octant Index:**
    $$ \text{calculateOctant}(\vec{p}, d) = \text{calculateRelativeIndex}(p_x, d) + \text{calculateRelativeIndex}(p_z, d) \times 2 + \text{calculateRelativeIndex}(p_y, d) \times 4 $$
    This maps 3D coordinates to an octant index between 0 and 7 [S1, unofficial].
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
output_octree = [OctreeEntry(0, 0)] * 4681  # Pre-allocated array

def calculate_relative_index(v: int, d: int) -> int:
    # Division by power of two using bit shift
    return v // (SIZE >> d)

def calculate_octant(pos: tuple, d: int) -> int:
    # pos is a 3-tuple (x, y, z)
    rx = calculate_relative_index(pos[0], d)
    rz = calculate_relative_index(pos[2], d)
    ry = calculate_relative_index(pos[1], d)
    return rx + rz * 2 + ry * 4

def calculate_relative_octant(pos: tuple, d: int) -> int:
    # Modulo by power of two using bitwise AND
    mod_val = SIZE >> (d - 1)
    local_pos = (pos[0] & (mod_val - 1), pos[1] & (mod_val - 1), pos[2] & (mod_val - 1))
    return calculate_octant(local_pos, d)

def update_octree(current_voxel: tuple):
    # Mark root as having data
    output_octree[0].data |= 1
    
    # Calculate initial child index
    relative_index = calculate_relative_octant(current_voxel, 1)
    next_index = relative_index + 1
    
    for depth in range(1, MAX_DEPTH + 1):
        current_node = output_octree[next_index]
        
        # Mark this node as having data
        current_node.data |= 1
        
        # Calculate relative octant for the next deeper level
        relative_index = calculate_relative_octant(current_voxel, depth + 1)
        
        # Move to the child node
        # Note: children_start_index must be pre-initialized to point to the
        # contiguous block of children. The sources do not provide this allocation logic.
        next_index = current_node.children_start_index + relative_index

# Compute Shader Entry Point
def compute_shader(current_voxel: tuple):
    if get_data(current_voxel) < 1:
        return
    update_octree(current_voxel)

def get_data(pos: tuple) -> int:
    # Standard volume lookup operation [G]
    return 1
```

**Edge Cases and Pitfalls:**
*   **Performance:** The algorithm performs divisions with remainder, which are expensive on GPU hardware, even though divisions by powers of two are replaced by bit shifts [S1, unofficial].
*   **Inefficiency:** The time complexity is $O(n^3)$, making it inefficient for large volumes compared to sparse methods [S1, unofficial].
*   **False Positives:** The fixed-partition approach generates nodes for empty regions, which can cause false positives during traversal if the traversal logic assumes a purely sparse structure [S1, unofficial].
*   **Initialization:** The `childrenStartIndex` for each node must be correctly initialized to point to the contiguous block of memory reserved for its children, but the source code does not provide the allocation logic for these values [S1, unofficial].

## Subtopics

### [Histogram Pyramid-based Octree Construction](20299-histogram-pyramid-based-octree-construction.md)
This method initializes pointer-based octrees by parallelizing the construction of internal and leaf node lists using histogram pyramids. It differs from standard SVO builders by explicitly separating internal and leaf structures during the GPU-based reduction phase, allowing for efficient pointer resolution via co-traversal.

## Operating characteristics
*   **Time Complexity:** $O(n^3)$, where $n$ is the volume dimension, which is considered inefficient for large volumes [S1, unofficial].
*   **Memory Complexity:** The array size is determined by the formula $\sum_{i=0}^{d} 8^i = \frac{8^{d+1}-1}{7}$ [S1, unofficial]. For a $512^3$ volume with minimum node size 32, the array contains 4681 elements, occupying approximately 37 KB [S1, unofficial].
*   **Performance:** The algorithm is designed for initial construction only and is not suitable for dynamic updates of partial volumes, as modifying part of the volume requires reconstructing or significantly updating the octree structure [S1, unofficial].
*   **Strengths:** Simple implementation on GPU compute shaders, uniform thread dispatch, and straightforward reasoning for fixed-size partitions [S1, unofficial].
*   **Limitations:** High memory usage for empty space, slow execution due to $O(n^3)$ complexity and expensive division/modulo operations, and lack of sparsity [S1, unofficial].
*   **When to Use:** Initial construction of a static volume where implementation simplicity is prioritized over performance, or for small volumes [S1, unofficial].
*   **When Not to Use:** Large dynamic volumes, sparse datasets, or scenarios where memory efficiency is critical [S1, unofficial].

## Background
The method was presented by Lauterbach et al. as an efficient bottom-up generation scheme, and by Ziegler as a parallel algorithm using a full volume to construct a sparse octree based on histogram pyramids [S2, unofficial]. The specific fixed-partition implementation described here is detailed in a thesis by Enes Hergül [S1, unofficial]. It is used as a baseline or initial construction method in GPU-based volume rendering pipelines, particularly where the overhead of more complex sparse construction algorithms is not justified by the data sparsity [S1, unofficial].

## Sources
[S1] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S2] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
