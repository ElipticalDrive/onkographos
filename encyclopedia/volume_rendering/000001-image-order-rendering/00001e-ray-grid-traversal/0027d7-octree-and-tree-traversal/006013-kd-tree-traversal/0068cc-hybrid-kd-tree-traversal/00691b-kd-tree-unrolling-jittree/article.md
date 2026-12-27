# Kd Tree Unrolling (JiTTree)
Also called: JiTTree, Just-in-Time Compilation Tree, Just-in-Time Compiled Tree, Just-in-time compiled kd tree, Kd Tree of Bricks with Partial Evaluation, Unrolled Kd Tree

## Overview
JiTTree is a data structure optimization that uses just-in-time (JIT) compilation to specialize tree traversal code for a specific dataset, eliminating type-checking overhead and pointer-chasing by unrolling the tree structure into nested conditionals [S1, unofficial]. It builds on [Hybrid Kd Tree Traversal](20234-hybrid-kd-tree-traversal.md) by grouping homogeneous brick types into leaf nodes and applying partial evaluation at runtime to inline type-specific logic, thereby shifting the performance bottleneck from memory-bound data fetches to instruction-cache-bound code execution [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A loaded 3D volume dataset organized as a Hybrid Kd Tree of bricks (Dense, Octree, Voxel List, or Empty) [S1, unofficial].
*   **Output:** A specialized, unrolled traversal function that maps 3D coordinates $(x, y, z)$ to the appropriate brick data or an empty value [S1, unofficial].

**Data Structures:**
The underlying structure is a Kd Tree where leaf nodes contain sub-volumes of a single brick type (homogeneous regions), rather than single bricks or mixed types [S1, unofficial].
*   **Internal Nodes:** Define splitting planes [S1, unofficial]. In the unrolled code, these are represented by literals (splitting axis and coordinate) rather than struct fields [S1, unofficial].
*   **Leaf Nodes:** Contain pointers to the specific brick data [S1, unofficial]. In the unrolled code, these are either literal pointers (for single-brick leaves) or local constant arrays (for multi-brick leaves) [S1, unofficial].

**Numbered Steps:**
1.  **Construct Homogeneous Kd Tree:** Build a Kd Tree where splitting planes are chosen to maximize the homogeneity of leaf nodes, grouping bricks of a single type into sub-volumes [S1, unofficial].
2.  **Partial Evaluation (Tree Unrolling):** At runtime upon data load, feed the static dataset into a partial evaluator to transform general tree traversal code into data-specific traversal code [S1, unofficial].
3.  **Apply Optimizations:** The partial evaluator applies five specific optimizations to generate the final unrolled code:
    *   **(i) Traversal Optimization:** Encode the splitting axis order directly in the conditional structure and insert splitting plane positions as literal constants, requiring no data memory fetches for traversal [S1, unofficial].
    *   **(ii) Empty Discarding:** If a coordinate $(x, y, z)$ does not match any leaf node path, return `EMPTY` (e.g., 0) as the default value, discarding empty regions without memory fetches [S1, unofficial].
    *   **(iii) Implicit Specialization:** Inline the specialized access functions (e.g., `getDense`, `getOctree`, `getVList`) directly at the leaf nodes, removing runtime type checks and switch statements [S1, unofficial].
    *   **(iv) Pointer In-baking:** For leaf nodes containing multiple bricks, store pointers as a local constant array within the generated function. For leaf nodes containing a single brick, use pointer literals directly in the function call, eliminating one memory fetch [S1, unofficial].
    *   **(v) Leaf Node Branch Removal:** Reduce Kd Tree branches that contain only a single brick type to a single-type bricking approach, simplifying the conditional logic [S1, unofficial].

**Formulas:**
The source provides example entropy values for a specific split ($p_{empty}=146/320$, $p_{list}=144/320$, $p_{dense}=30/320$, yielding $E(S_{right})=0.6775$ and weighted entropy $I(S)=0.627$) but does not state the general formula [S1, unofficial].

**Parameters:**
*   **Brick Size:** 64x64x64 voxels (typical example value) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Standard Kd Tree Inefficiency:** Standard Kd Trees split homogeneous regions unnecessarily, increasing traversal depth [S1, unofficial].
*   **Instruction Cache Pressure:** Unrolling increases program length (instruction count), which may impact instruction cache efficiency or register pressure [S1, unofficial].
*   **Code Size Growth:** The access time becomes independent of the number of elemental brick types, but the generated code size grows with the number of type-specific branches [S1, unofficial].

**Pseudocode:**
The following pseudocode represents the unrolled traversal example from the source, rewritten in Python-like syntax with all helpers defined [S1, unofficial]. Baked-in data arrays (`dense_brick_data`, etc.) represent the pointer literals or local constant arrays stored at compile/JIT time [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# JiTTree unrolled traversal for a specific dataset
# Inputs: x, y, z (integers, voxel coordinates)
# Outputs: Data value or EMPTY constant

EMPTY = 0  # Default value for empty regions [G]

def get(x, y, z):
    # Optimization (i): Traversal with literal splitting planes
    if x < 192:
        if z < 64:
            # Leaf: Dense bricks
            return getDenseSubVolume0(x, y, z)
        else:
            # Leaf: Octree bricks
            return getOctreeSubVolume0(x, y, z)
    else:
        if z < 384:
            if x < 384:
                # Leaf: Voxel List bricks
                return getVListSubVolume0(x, y, z)
            else:
                # Leaf: Dense bricks
                return getDenseSubVolume1(x, y, z)
        else:
            # Leaf: Octree bricks
            return getOctreeSubVolume1(x, y, z)

    # Optimization (ii): Empty discarding
    # If the path is not covered by the unrolled conditionals, return EMPTY
    return EMPTY

# Optimization (iii) & (iv): Implicit specialization and pointer in-baking
# These functions are inlined at compile/JIT time.
# Brick size is 64x64x64 [S1, unofficial].

def getDenseSubVolume0(x, y, z):
    # Local constant array of pointers baked into the function [S1, unofficial]
    brick_size = 64
    bx = (x % 192) // brick_size
    by = (y % 64) // brick_size
    bz = (z % 64) // brick_size
    # Access dense brick data using baked-in pointers [G]
    return dense_brick_data[bz][by][bx]

def getOctreeSubVolume0(x, y, z):
    # Access octree brick data using baked-in pointers [G]
    return octree_brick_data[x][y][z]

def getVListSubVolume0(x, y, z):
    # Access voxel list brick data using baked-in pointers [G]
    return vlist_brick_data[x][y][z]

def getDenseSubVolume1(x, y, z):
    return dense_brick_data1[x][y][z]

def getVListSubVolume1(x, y, z):
    return vlist_brick_data1[x][y][z]

def getOctreeSubVolume1(x, y, z):
    return octree_brick_data1[x][y][z]
```

## Subtopics

### Unrolled Binary Search Tree
A technique where a binary search tree's data is explicitly compiled into the code (instructions) to eliminate memory fetches during traversal, shifting the caching burden from data cache to instruction cache [S1, unofficial]. The mechanism replaces recursive function calls and pointer dereferences with explicit nested `if-else` statements comparing the search key against hardcoded node keys, returning hardcoded values [S1, unofficial]. The pitfall is that tree unrolling increases program length, potentially impacting instruction cache efficiency [S1, unofficial]. Unlike standard binary search trees which require memory fetches for `node.key` and `node.value`, the unrolled version has no memory fetches for node data, eliminating pointer overhead and cache misses associated with scattered node locations [S1, unofficial].

### Type Routing via Tree Unrolling
A technique where type-specific functions are inlined directly into the unrolled tree traversal code, eliminating switch statements and runtime type resolution overhead [S1, unofficial]. The mechanism traverses the unrolled tree using hardcoded key comparisons and directly calls the specialized function associated with the leaf node's type when reached [S1, unofficial]. The pitfall is that while access time becomes independent of the number of elemental brick types, the code size grows with the number of type-specific branches [S1, unofficial]. It differs from standard type routing (which uses a switch statement on an element's type field after a lookup) by eliminating the lookup of the type field and the switch dispatch [S1, unofficial].

### Scion DSL Optimization
Optimization passes that exploit semantic guarantees of the tree traversal DSL, specifically the immutability of BVH structures during traversal, to eliminate redundant control flow and reuse common subexpressions [S2]. The steps eliminate redundant memory operations caused by naïvely stamping in fields during tree traversal, use the immutability guarantee to aggressively eliminate redundant control flow, and reuse common subexpressions across control flow boundaries using a simpler intermediate representation [S2]. These optimizations yield approximately 1.2–1.4× speedups compared to Scion when DSL-specific compiler optimizations are disabled [S2].

## Operating characteristics
*   **Time Complexity:** Traversal time is $O(\log N)$ in terms of tree depth, but with a significantly reduced constant factor due to the elimination of pointer chasing and type checks [S1, unofficial]. The overhead depends on the homogeneity of the dataset rather than the number of elemental types [S1, unofficial].
*   **Memory Complexity:** The data structure itself (the Kd Tree) is not stored in memory during traversal; instead, the structure is stored in the instruction cache, reducing memory bandwidth requirements for traversal [S1, unofficial].
*   **Measured Performance:** In a 512x512x512 volume with 64x64x64 bricks, JiTTree shifts the algorithm from being memory-bound to being instruction-throughput-bound or compute-bound, improving performance on GPUs where memory fetches are costly [S1, unofficial].
*   **Strengths:** Eliminates type-checking overhead; removes pointer chasing; efficient discarding of empty regions; specialized access for homogeneous regions [S1, unofficial].
*   **Limitations:** Increases program length (instruction count); code size grows with the number of brick types; requires JIT compilation capability at runtime [S1, unofficial].
*   **When to Use:** When the dataset is static and loaded at runtime, and the hardware has a large instruction cache or limited memory bandwidth for traversal data [S1, unofficial].
*   **When Not to Use:** When the dataset changes frequently (requiring frequent recompilation) or when instruction cache size is severely constrained [S1, unofficial].

## Background
JiTTree was introduced in a thesis as a just-in-time compiled tree data structure [S1, unofficial]. The idea exploits information not known during earlier compilation stages (i.e., the specific dataset loaded at runtime) to optimize traversal code using partial evaluation [S1, unofficial]. It is an extension of the hybrid volume bricking approach, aiming to improve access performance by incorporating the dataset into the traversal code [S1, unofficial].

## Sources
[S1] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
[S2] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
