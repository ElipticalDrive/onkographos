# Sparse Voxel Octree Construction (Bottom-Up)

Also called: Bottom-Up SVO, SVO Construction

## Overview
This method constructs a Sparse Voxel Octree (SVO) from surface voxels using a bottom-up approach on the GPU [S1, unofficial]. It groups compacted surface voxels by their Morton codes to identify parent-child relationships, creating internal nodes that represent occupied regions [S1, unofficial]. It differs from top-down methods by starting with leaf voxels and merging them upwards, and from hash-table approaches by explicitly building the hierarchical tree structure rather than relying on dynamic hashing for traversal [S1, unofficial].

## How it works
**Inputs:** A list of surface voxels represented by their 32-bit Morton codes [S1, unofficial].
**Outputs:** A Sparse Voxel Octree structure containing internal nodes and leaf nodes [S1, unofficial].

**Data Structures:**
*   `d_pactDataArray`: Device array of compacted Morton codes [S1, unofficial].
*   `d_isValidArray`: Device array of booleans indicating valid voxels before compaction [S1, unofficial].
*   `d_esumDataArray`: Device array of exclusive sums used for compaction offsets [S1, unofficial].
*   `d_parentMortonArray`: Device array storing Morton codes of identified parent nodes [S1, unofficial].
*   `d_nNodesArray`: Device array storing node counts (8 for new parents, 0 for continuations) [S1, unofficial].
*   `d_sumNodesArray`: Device array of prefix sums for node offsets [S1, unofficial].

**Parameters:**
*   `E_MORTON_32_FLAG`: Bit 31 (value $2^{31}$) used as a flag to indicate a valid node or surface voxel in the Morton code [S1, unofficial].

**Steps:**
1.  **Compact Surface Voxels:** Use a parallel kernel (`compactArray`) to gather valid voxels from `d_isValidArray` into `d_pactDataArray` using precomputed exclusive sums `d_esumDataArray` [S1, unofficial].
2.  **Identify Parent Nodes:** In `cpNumNodes`, iterate through the compacted array `d_pactDataArray`. For each voxel at index `tid > 0`, check if it shares a parent with the previous voxel (`tid - 1`) using `isSameParent(d_pactDataArray[tid], d_pactDataArray[tid - 1])` [S1, unofficial].
3.  **Mark Parent Nodes:** If a new parent is found, compute its Morton code: `const uint32_t parentMorton = getParentMorton(d_pactDataArray[tid])` and write it to `d_parentMortonArray` with the `E_MORTON_32_FLAG` set [S1, unofficial]. Set `d_nNodesArray[tid] = 8` for each new parent (representing 8 children), or 0 if it's a continuation of the same parent [S1, unofficial].
4.  **Create Nodes:** In `createNode_1`, iterate through compacted data to build the SVO structure, using `d_sumNodesArray` to calculate offsets [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
E_MORTON_32_FLAG = 0x80000000

def get_parent_morton(morton_code: int) -> int:
    """Returns the Morton code of the parent node."""
    return (morton_code >> 3) & 0xfffffff

def is_same_parent(m1: int, m2: int) -> bool:
    """Checks if two voxels share the same parent."""
    return get_parent_morton(m1) == get_parent_morton(m2)

def compact_array(tid: int, d_isValidArray, d_esumDataArray, original_morton_codes, d_pactDataArray):
    """Kernel: compactArray"""
    if d_isValidArray[tid]:
        dest_idx = d_esumDataArray[tid]
        d_pactDataArray[dest_idx] = original_morton_codes[tid]

def identify_and_mark_parents(tid: int, d_pactDataArray, d_parentMortonArray, d_nNodesArray):
    """Kernel: cpNumNodes"""
    if tid > 0:
        if not is_same_parent(d_pactDataArray[tid], d_pactDataArray[tid - 1]):
            parent_m = get_parent_morton(d_pactDataArray[tid])
            d_parentMortonArray[tid] = parent_m | E_MORTON_32_FLAG
            d_nNodesArray[tid] = 8
        else:
            d_nNodesArray[tid] = 0
    else:
        parent_m = get_parent_morton(d_pactDataArray[tid])
        d_parentMortonArray[tid] = parent_m | E_MORTON_32_FLAG
        d_nNodesArray[tid] = 8

def create_nodes(tid: int, d_pactDataArray, d_nNodesArray, d_sumNodesArray):
    """Kernel: createNode_1"""
    # Iterate through compacted data to build the SVO structure using d_sumNodesArray for offsets.
    # Not given in the sources.
    pass
```

## Operating characteristics

## Background
The specific implementation details (Morton code manipulation, compaction kernels) are found in open-source GPU SVO construction projects [S1, unofficial].

## Sources
[S1] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)
