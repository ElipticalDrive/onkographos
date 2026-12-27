# Sparse Voxel Directed Acyclic Graph (SVDAG)
Also called: Sparse Voxel Directed Acyclic Graph (SVDAG) with Common Subtrees Merge (CSM), Common Subtrees Merge

## Overview
A Sparse Voxel Directed Acyclic Graph (SVDAG) is a hierarchical data structure that transforms a Sparse Voxel Octree (SVO) into a Directed Acyclic Graph (DAG) by identifying identical subtrees and representing them as a single fully expanded instance, which is multi-referenced from parent nodes [S5, unofficial][S11]. This reduces the number of nodes, particularly at leaf layers, achieving significant compression while enabling quick traversal during visualization [S2][S3]. Unlike an SVO, which only encodes empty regions efficiently, the DAG additionally encodes identical regions of space by sharing pointers to identical subtrees [S5, unofficial]. It builds on [Bottom-up SVO to DAG Reduction](898-bottom-up-svo-to-dag-reduction.md) by explicitly storing pointers to enable this merging, distinguishing it from pointerless variants like PSVDAG [S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A Sparse Voxel Octree (SVO) or a raw voxel grid of resolution $N^3$, where $N \ge 2$ and $N = 2^m$ [S2][S3]. The grid contains binary geometry (active/passive voxels) [S6].
*   **Output:** A Sparse Voxel Directed Acyclic Graph (SVDAG) data structure [S1][S3].

**Data Structures:**
The SVDAG consists of two node types: Internal Nodes (INODE) and Leaf Nodes (LNODE) [S1, S2].

1.  **Internal Node (INODE):**
    *   **Child Node Mask (CHNM):** An 8-bit field containing 1-bit Header Tags (HT) for each of the 8 potential children [S1, S2].
        *   $HT = 0$: The sub-DAG is homogeneously filled with passive voxels (pruned, no pointer needed) [S2].
        *   $HT = 1$: At least one voxel is active (child node present, pointer included in PTS) [S2].
    *   **Reserved Bits ($p$):** Concatenated after CHNM for alignment [S1, S2].
    *   **Pointer Table (PTS):** An array of 1 to 8 child node pointers (PT) [S1, S2].
        *   Pointers are arranged in the same order as the HTs in the CHNM [S1].
        *   Each pointer $PT$ is $r$ bits long [S2].
    *   **Constraint:** An INODE must have at least one active child node (1 to 8 pointers) [S1].

2.  **Leaf Node (LNODE):**
    *   Consists of a CHNM only [S1, S2].
    *   Does not contain an array of child node pointers because it is not further decomposed [S1].
    *   Represents a homogeneous block of voxels (e.g., $2^3$ voxels) [S1].

**Formal Layout (BNF):**
$$
\begin{aligned}
\text{SVDAG} &::= (n) \ \text{NODE} \\
\text{NODE} &::= \text{INODE} \mid \text{LNODE} \\
\text{INODE} &::= \text{CHNM} \ (p) \ \text{PTS} \\
\text{LNODE} &::= \text{CHNM} \ (q) \\
\text{CHNM} &::= (8) \ \text{HT} \\
\text{PTS} &::= (1) \dots (8) \ \text{PT} \\
\text{PT} &::= (r) \ \text{BIT} \\
\text{HT} &::= \text{BIT} ::= "0" \mid "1"
\end{aligned}
$$
Where juxtaposition denotes concatenation, $(n)$ denotes $n$ repetitions, and $(1)\dots(8)$ denotes 1 to 8 repetitions [S2].

**Parameters:**
*   **Standard Alignment:** $p = 24$ bits, $r = 32$ bits [S1, S2]. This ensures 32-bit alignment for the CHNM (8b + 24b) and pointers (32b) [S2].
*   **Pointer Size:** Typically 32 bits, allowing 32-bit addressing word length [S1].
*   **CHNM Order:** The order of HTs in the CHNM and pointers in PTS is determined by a space-filling curve, such as the Morton Space Filling Curve (MSFC) or Hilbert Space Filling Curve (HSFC) [S1].
*   **Leaf Uniqueness:** There are at most 255 different versions of leaf nodes (a $(00000000)_2$ configuration does not exist as it represents a passive octant with no separate node) [S1].

**Algorithm (Bottom-Up Reduction):**
The reduction algorithm proceeds from leaves upward, searching the tree for common subtrees and referencing only unique instances [S3].

1.  **BuildDAG(grid, depth):**
    *   **Base Case (Leaf Creation):** If `depth == 0` OR `IsHomogeneous(grid)` is true:
        *   Create a Leaf Node (LNODE).
        *   Set `IsLeaf = true`.
        *   Set `Value = grid[0, 0, 0]`.
        *   Assign color based on homogeneity (e.g., green if homogeneous, red if not) [S6].
        *   Generate a unique string key for the current grid section using `GenerateSubtreeKey(grid)` [S9, unofficial].
        *   **Cache Check:** If `subtreeCache.TryGetValue(key, out VoxelNode existingNode)` returns true, return `existingNode` immediately to merge identical subtrees [S9, unofficial].
        *   **Cache Insertion:** Add the new node to the cache: `subtreeCache[key] = node` [S9, unofficial].
        *   Return the created or cached node [S9, unofficial].
    *   **Recursive Step (Internal Node):**
        *   Create an Internal Node (INODE) with `IsLeaf = false` and color blue [S6].
        *   Initialize `CHNM` to 0.
        *   Initialize `PTS` as an empty list.
        *   Loop `i` from 0 to 7:
            *   Extract the octant using `GetOctant(grid, i, newSize)` [S6].
                *   Calculate start indices: `xStart = (i & 1) * size`, `yStart = (i & 2) * size / 2`, `zStart = (i & 4) * size / 4` [S6].
            *   Recursively call `BuildDAG(octant, depth - 1)` to get `childNode` [S6].
            *   If `childNode` is not null (i.e., the octant is active):
                *   Set the $i$-th bit of `CHNM` to 1 [S2].
                *   Add `childNode` to `PTS`.
        *   **Cache Check:** Generate a key for the current internal node (based on CHNM and PTS content) [S9, unofficial].
        *   If the key exists in `subtreeCache`, return the cached node [S9, unofficial].
        *   Add the new INODE to `subtreeCache` [S9, unofficial].
        *   Return the node [S9, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VoxelNode:
    _next_id = 0
    def __init__(self, is_leaf, value=None, children=None, chnm=0):
        self.id = VoxelNode._next_id
        VoxelNode._next_id += 1
        self.IsLeaf = is_leaf
        self.Value = value
        self.Children = children if children else []
        self.CHNM = chnm

def is_homogeneous(grid):
    if grid.size == 0:
        return False
    first = grid[0, 0, 0]
    return bool((grid == first).all())

def get_octant(grid, octant_idx, size):
    x_off = (octant_idx & 1) * size
    y_off = ((octant_idx >> 1) & 1) * size
    z_off = ((octant_idx >> 2) & 1) * size
    return grid[x_off:x_off+size, y_off:y_off+size, z_off:z_off+size]

def build_dag(grid, depth, subtree_cache):
    if depth == 0 or is_homogeneous(grid):
        chnm = 0
        if is_homogeneous(grid):
            chnm = 0xFF if grid[0, 0, 0] == 1 else 0x00
        else:
            size = grid.shape[0]
            for i in range(8):
                x = (i & 1)
                y = (i >> 1) & 1
                z = (i >> 2) & 1
                if grid[x, y, z] == 1:
                    chnm |= (1 << i)
        if chnm == 0:
            return None
        node = VoxelNode(is_leaf=True, value=int(grid[0,0,0]), chnm=chnm)
        key = (chnm, ())
        if key in subtree_cache:
            return subtree_cache[key]
        subtree_cache[key] = node
        return node

    new_size = grid.shape[0] // 2
    chnm = 0
    children = []
    for i in range(8):
        octant = get_octant(grid, i, new_size)
        child = build_dag(octant, depth - 1, subtree_cache)
        if child is not None:
            chnm |= (1 << i)
            children.append(child)
    if not children:
        return None
    node = VoxelNode(is_leaf=False, children=children, chnm=chnm)
    key = (chnm, tuple(c.id for c in children))
    if key in subtree_cache:
        return subtree_cache[key]
    subtree_cache[key] = node
    return node
```

**Edge Cases and Pitfalls:**
*   **Memory Layout:** Identical pointers exist because nodes can have multiple parents. Rearranging nodes could potentially share pointers and amortize their cost, but this is an open issue [S6].
*   **Attributes:** Adding extra bits of information (e.g., color, material) to leaf nodes reduces the number of identical elements, abolishing compression because previously identical leaves become unique [S5, unofficial][S11]. Materials hurt DAGs significantly; subtrees only match if shape and material are identical [S11].
*   **Subtree Key Generation:** The method relies on `GenerateSubtreeKey(grid)` to create a unique identifier. The implementation is critical for the caching mechanism but is not provided in the sources [S6].
*   **Passive Octants:** A leaf node with a $(00000000)_2$ configuration does not exist, as it represents a passive octant with no separate node being created [S1].

## Subtopics

### [Symmetry-aware Sparse Voxel DAG (SSVDAG)](1285-symmetry-aware-sparse-voxel-dag-ssvdag.md)
SSVDAG is a compact, lossless representation of voxelized geometry that achieves higher compression than standard Sparse Voxel DAGs (SVDAG) by merging subtrees that are identical through similarity transforms, specifically planar reflections along the main grid directions. It solves the problem of limited GPU memory for high-resolution voxel data by reducing the memory footprint while maintaining real-time traversal performance. Unlike SVDAG, which only shares identical subtrees, SSVDAG exploits reflective symmetry to further reduce node count, and unlike Sparse Voxel Octrees (SVO), it uses variable-bit-rate encoding for pointers to exploit the skewed distribution of node references. [See [Symmetry-aware Sparse Voxel DAG (SSVDAG)](1285-symmetry-aware-sparse-voxel-dag-ssvdag.md)]

### [PSVDAG–SVDAG Conversion Algorithm](1727-psvdag-svdag-conversion-algorithm.md)
The PSVDAG–SVDAG Conversion Algorithm transforms a Pointerless Sparse Voxel Directed Acyclic Graph (PSVDAG) into a Sparse Voxel Directed Acyclic Graph (SVDAG). While PSVDAGs use variable-length Labels/Callers and intermittent binary encoding to minimize storage, SVDAGs use constant-length 32-bit pointers and uninterrupted binary sequences to enable efficient rendering and editing. This conversion replaces the pointerless structure with a pointer-based one, allowing for Child Subtree Merging (CSM) and random access, at the cost of increased memory usage (inflation factor 3.01x–3.70x). [See [PSVDAG–SVDAG Conversion Algorithm](1727-psvdag-svdag-conversion-algorithm.md)]

### Encoding Occupancy in Memory Location
A novel encoding for SVDAGs that utilizes the memory location of nodes to carry data about their internal geometric structure, eliminating the need for an explicit mask to define the node's geometric structure [S6]. It stores node data in memory such that the address/location implicitly encodes the geometric structure (e.g., which children are present) [S6]. During traversal, the node's structure is derived directly from its memory location without performing additional memory accesses for a mask [S6]. This reduces size and improves traversal performance by avoiding memory accesses for the mask [S6]. It is demonstrated compatible with HashDAG data structures and methods for storing voxel attributes such as colours [S6].

### PSVDAG Child Node Mask Compression
Compresses the 8-octant child node mask by replacing a fixed 32-bit representation with a variable-length encoding consisting of an Active Child Node Count and a compacted mask [S12]. It counts the number of active (non-empty) child nodes, encodes the count using a 3-bit Active Child Node Count (ACHNC), and encodes the identities of the active children using a binary Child Node Mask (CHNM) with 2 bits per potential child node [S12]. The total size ranges from 5 bits (1 active child) to 19 bits (8 active children), achieving a compression ratio compared to SVDAG ranging from 1.68 to 6.4 [S12].

## Operating characteristics
**Time and Memory Complexity:**
*   **Node Reduction:** The CSM reduces node counts by one to three orders of magnitude [S3][S11]. For example, the CRYSPONZA scene achieved a 576x reduction in node count at the highest built resolution, while the HAIRBALL scene achieved a 28x reduction despite lacking obvious regularities [S5, unofficial].
*   **Memory Consumption:** The DAG consumes 8 to 36 bytes per node [S3]. It reduces total memory consumption by up to 38x compared to ESVO and up to 26x compared to a minimal pointer-less SVO [S5, unofficial].
*   **Geometry Cost:** Geometry alone costs 0.08–2.24 bits per Voxel across test scenes [S11].

**Measured Performance:**
*   **EPICCITADEL Scene (128K³, 19 billion voxels):** The SVDAG stores the scene in 945 MB of GPU memory. An SVO would require 5.1 GB (excluding pointers) [S5, unofficial].
*   **Ray Tracing:** On an NVIDIA GTX680, ray tracing in the sparse voxel DAG achieves 170 MRays/sec for ambient occlusion and 240 MRays/sec for shadows [S5, unofficial].
*   **Build Time:** Building the DAG for CRYSPONZA at 512³ takes 8.4ms total (1.9ms sorting). At 8K³, it takes 4.5s total (0.6s sorting). For HAIRBALL at 8K³, it takes 40.6s total (4.5s sorting) [S5, unofficial].

**Scaling:**
*   The method scales to resolutions as high as 128K³ [S6].
*   The probability of finding identical subtrees increases with the depth at which their root nodes are located, maximizing compression at leaf nodes [S1].

**Strengths and Limitations:**
*   **Strengths:** Lossless compression without decompression overhead; efficient traversal; supports real-time rendering and interactive editing [S2, S6].
*   **Limitations:** Adding attributes (color, material) to leaves reduces compression significantly [S5, unofficial][S11]. Memory layout optimization (sharing pointers among multiple parents) is not fully optimized [S6].

**When to Use:**
*   Use for high-resolution voxel geometry where sparsity and repetitive structures are present [S6].
*   Use when real-time traversal and ray tracing are required [S2][S6].
*   Do not use if the scene has high attribute variation that prevents subtree merging, or if memory layout optimization is critical and not implemented [S5, unofficial][S11][S6].

## Background
**Origin:**
High Resolution Sparse Voxel Directed Acyclic Graphs (SVDAGs) were proposed by Viktor Kämpe, Erik Sintorn, and Ulf Assarsson in 2013 [S2][S5, unofficial]. The paper "High Resolution Sparse Voxel DAGs" was published in the ACM SIGGRAPH proceedings [S5, unofficial].

**History and Development:**
*   The method generalizes the Sparse Voxel Octree (SVO) by allowing nodes to share pointers to identical subtrees [S3].
*   Subsequent variants include Symmetry-aware SVDAG (SSVDAG) in 2016, which incorporates pointers of varying lengths (0b, 16b, 32b, 33b) and 2-bit header tags [S2].
*   Parameter optimizations for SVDAGs (SVDAG1-SVDAG6) were explored in 2025, introducing 16-bit CHNMs and varying pointer types [S1].
*   Encoding Occupancy in Memory Location was introduced by Modisett and Billeter in 2025, reducing geometric data size by 13%-18% compared to the original SVDAG [S6].

**Usage:**
*   Used for real-time ray tracing of hard and soft shadows, ambient occlusion, and primary rays in extremely high-resolution voxel scenes [S5, unofficial].
*   Used in interactive editing of voxel models, with GPU editing on an RTX 4080 placing spheres of 1140–1820 Voxel radius in 15–18 ms [S11].

## Sources
[S1] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
[S2] Parameter Optimization in Sparse Voxel DAGs for Efficient Geometry Representation of Voxelized 3D Scenes, https://doi.org/10.12700/aph.22.7.2025.7.11, fetched 2026-10-27
[S3] Transforming Hierarchical Data Structures – a PSVDAG–SVDAG Conversion Algorithm, https://doi.org/10.12700/aph.18.8.2021.8.3, fetched 2026-10-30
[S4] ON DATA HIDING USING DOMAIN SPECIFIC HIERARCHICAL DATA STRUCTURE SVDAG FOR GEOMETRY REPRESENTATION OF VOXELIZED THREEDIMENSIONAL SCENES, https://doi.org/10.15546/aeei-2019-0027, fetched 2026-10-26
[S5] PDF High Resolution Sparse Voxel DAGs - Chalmers, https://www.cse.chalmers.se/~uffe/HighResolutionSparseVoxelDAGs.pdf, fetched 2026-10-27 (unofficial)
[S6] (PDF) High resolution sparse voxel DAGs - ResearchGate, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
[S7] PDF On sparse voxel DAGs and memory efficient compression of surface ..., https://research.chalmers.se/publication/528795/file/528795_Fulltext.pdf, fetched 2026-10-27 (unofficial)
[S8] Transform-Aware Sparse Voxel Directed Acyclic Graphs, https://publications.graphics.tudelft.nl/rails/active_storage/blobs/redirect/eyJfcmFpbHMiOnsibWVzc2FnZSI6IkJBaHBBdjBUIiwiZXhwIjpudWxsLCJwdXIiOiJibG9iX2lkIn19--3e9c1bfab97521b420d59c348403286749dcf70d/I3D_authors_version.pdf, fetched 2026-11-01
[S9] Building a High-Performance Voxel Engine in Unity: A Step ..., https://medium.com/@adamy1558/building-a-high-performance-voxel-engine-in-unity-a-step-by-step-guide-part-6-high-resolution-e0217efd56d2, fetched 2026-10-27 (unofficial)
[S10] Voxel Compression - GitHub Pages, https://eisenwave.github.io/voxel-compression-docs/introduction.html, fetched 2026-10-27
[S11] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
[S12] PSVDAG: Compact Voxelized Representation of 3D Scenes Using Pointerless Sparse Voxel Directed Acyclic Graphs, https://doi.org/10.31577/cai_2020_3_587, fetched 2026-10-26
