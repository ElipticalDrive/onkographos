# Sparse GPU Volume Data Structure with JIT Compilation

Also called: JIT Compiled Search Tree, JiTTree, JiTTree Hybrid Data Structure, Just-in-Time Compiled Sparse GPU Volume Data Structure

## Overview
JiTTree is a sparse hybrid volume data structure that uses just-in-time (JIT) compilation to generate GPU code tailored to a specific dataset, combining multiple elemental data structures (empty, voxel list, octree, dense) to minimize memory consumption and traversal overhead [S1, unofficial]. It solves the problem that conventional hybrid structures suffer from increased traversal overhead when combining multiple elemental types [S1, unofficial]. Unlike its siblings, JiTTree inlines the comparison logic and return addresses into the generated code, shifting the burden from the GPU's memory cache to the instruction cache and eliminating memory fetches for node keys [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D volume dataset, a set of candidate brick sizes $m$ (powers of two), and optimization criteria (memory, performance, or both) [S1, unofficial].
- Output: A JIT-compiled kernel for data access and the memory layout of the hybrid data structure [S1, unofficial].

**Data Structures:**
The volume is divided into bricks of size $m^3$ [S1, unofficial]. Each brick points to an elemental leaf node [S1, unofficial]. The root level stores a tuple `(type, pointer)` for each brick [S1, unofficial].
1.  **Empty:** No storage required [S1, unofficial].
2.  **Dense Volume:** Stores a pointer into a global dense volume array [S1, unofficial]. The array size is $m^3 \times N_{dense}$, where $N_{dense}$ is the number of dense bricks [S1, unofficial].
3.  **Voxel List:** Stores a 4-byte pointer to the last element in a list offset array [S1, unofficial]. Each list element stores one data value and three 2-byte coordinate values [S1, unofficial]. Coordinates require $\lceil \log_2(m) \rceil$ bits per axis [S1, unofficial].
4.  **Octree:** The brick pointer points to the root of the tree in a global octree pointer array [S1, unofficial]. Internal nodes store eight 4-byte pointers [S1, unofficial]. Leaf nodes store eight data values [S1, unofficial]. The leaf block size is $2^3=8$ voxels [S1, unofficial].

**Steps:**
1.  **Memory Optimization:** Compute the memory requirement for each brick for every candidate brick size $m$ [S1, unofficial]. Select the minimal elemental data structure for each brick [S1, unofficial]. Select the global minimum across all considered brick sizes as the memory optimal solution [S1, unofficial].
2.  **JIT Tree Construction:** Use a kd-tree to index the elemental bricks [S1, unofficial]. Split the set of bricks at brick boundaries into large homogeneous regions containing only one elemental type [S1, unofficial]. The splitting criterion maximizes information gain (entropy reduction) [S1, unofficial].
3.  **Data Initialization:** Initialize voxel lists on the GPU using histogram pyramids, resulting in voxel lists sorted in Morton order [S1, unofficial]. Generate octree nodes using a variant of OcPyramids, which combines multiple histogram pyramids [S1, unofficial].
4.  **JIT Compilation:** Transform the kd-tree and the memory optimal data structure configuration into GPU code [S1, unofficial].
    -   **Dead Code Removal:** Remove code branches for elemental types not present in the optimal configuration (e.g., remove voxel list code if no voxel lists exist) [S1, unofficial].
    -   **Inlining:** Incorporate the data (keys and structure) directly into the code to eliminate memory fetches for node keys [S1, unofficial].
5.  **Access:**
    -   **Dense:** Direct array access using the brick pointer [S1, unofficial].
    -   **Voxel List:** Retrieve start offset from the offset array, then perform binary search on the sorted list [S1, unofficial].
    -   **Octree:** Traverse the tree from the root pointer until a leaf or empty node is reached [S1, unofficial].
    -   **Empty Space Skipping:** Use a simplified kd-restart algorithm [S1, unofficial]. When hitting an empty brick, advance directly to the most distant point on the empty brick bounding box [S1, unofficial].

**Pseudocode:**
The following pseudocode illustrates the JIT-compiled search tree concept, where data is incorporated into the code to eliminate memory fetches for node keys [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# JIT-compiled find function with look-up key k
# k is assumed to exist in the tree
def jit_find(key):
    # Compare key to root key
    if key < 106:
        # Traverse left subtree
        if key < 8:
            # Traverse left-left subtree
            if key < 4:
                return 0
            elif key > 4:
                return 2
            else:
                return 1
        else:
            # Traverse left-right subtree
            if key < 13:
                return 4
            elif key > 13:
                return 6
            else:
                return 5
    else:
        # Traverse right subtree
        # Code omitted for brevity in source [S1, unofficial]
        return 7
```

**Parameters:**
-   $m$: Side length of a data block (brick). Must be a power of two [S1, unofficial].
-   $n$: Number of non-zero elements inside a data block [S1, unofficial].
-   $d$: Size of one data entry in bits [S1, unofficial].
-   $p$: Pointer size, sufficiently large to address elements [S1, unofficial].
-   Leaf node block size: $2^3$ (8 voxels) [S1, unofficial].

**Edge Cases and Pitfalls:**
-   The implementation assumes the lookup key exists in the tree; if the key is missing, the behavior is undefined or requires additional handling [S1, unofficial].
-   JIT compilation is limited to 32,768 leaf nodes due to exhausting current OpenCL compiler capabilities; higher node counts cause inconsistent compile times [S1, unofficial].
-   The approach performs poorly for ray casting on large datasets with high brick counts due to branch divergence from ray access patterns [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** Traversal overhead depends on the homogeneity of the dataset rather than the number of elemental data structures used [S1, unofficial]. The number of leaf nodes in the JIT-generated kd-tree does not grow linearly with the number of bricks because the kd-tree groups bricks of the same type together [S1, unofficial].
-   **Memory Complexity:** The overhead lies between 1.8 and 27.7 bits per non-zero voxel for tested datasets [S1, unofficial]. JiTTree never exceeded three times the size of the theoretical lower bound solution in experiments [S1, unofficial].
-   **Performance:** Tested on NVIDIA GeForce GTX TITAN X, Intel Core i7-4770K @ 3.50 GHz, 16 GB RAM, 768x768 resolution [S1, unofficial]. JIT compilation provides an average speedup factor of 1.29 over direct volume bricking for mean filtering, with a highest speedup of 1.79 for the stag beetle dataset at brick size $32^3$ [S1, unofficial]. A performance decrease was observed for the kingsnake dataset with brick size $128^3$ (factor 0.96) [S1, unofficial].
-   **Strengths:** Superior memory usage for datasets with locally varying sparsity; reduces traversal overhead by shifting burden from memory cache to instruction cache [S1, unofficial].
-   **Limitations:** Poor performance for ray casting on large, heterogeneous datasets due to branch divergence; limited by OpenCL compiler capacity (max 32,768 leaf nodes) [S1, unofficial].
-   **When to use:** Mean filtering (stencil access) and small, homogeneous volume ray casting [S1, unofficial].
-   **When not to use:** Large datasets with high brick counts and ray casting, where branch divergence causes performance degradation [S1, unofficial].

## Background
The work is based on partial evaluation of programs described by Jones et al. [12] and data-aware compilation approaches by Rompf et al. [20, 21] and Sujeeth et al. [25] [S1, unofficial]. It was presented in 2016 [S1, unofficial]. It is used for mean filtering and volume ray casting on sparse GPU volumes [S1, unofficial].

## Sources
[S1] A Just-in-Time Compiled Sparse GPU Volume Data Structure, https://vis.uib.no/wp-content/papercite-data/pdfs/Labschuetz-2016-JJC.pdf, fetched 2026-10-29 (unofficial)
