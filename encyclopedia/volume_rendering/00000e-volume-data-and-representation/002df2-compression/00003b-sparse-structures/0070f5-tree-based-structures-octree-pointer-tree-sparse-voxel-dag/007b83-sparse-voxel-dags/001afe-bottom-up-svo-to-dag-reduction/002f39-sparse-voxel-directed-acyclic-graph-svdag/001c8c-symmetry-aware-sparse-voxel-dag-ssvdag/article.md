# Symmetry-aware Sparse Voxel DAG (SSVDAG)

Also called: Symmetry-Aware Sparse Voxel Directed Acyclic Graph (SSVDAG)

## Overview
SSVDAG is a compact, lossless representation of voxelized geometry that achieves higher compression than standard Sparse Voxel DAGs (SVDAGs) by merging subtrees that are identical through similarity transforms, specifically planar reflections along the main grid axes [S1, S2, unofficial]. It solves the limitation of SVDAGs, which only share identical subtrees, by exploiting geometric symmetry to reduce memory footprint while maintaining GPU-friendly traversal performance [S1, S2, unofficial]. Unlike SVDAGs, SSVDAGs use variable-bit-rate encoding for child pointers to exploit the skewed distribution of node references [S1, S2, unofficial].

## How it works
**Inputs:** A Sparse Voxel Octree (SVO) or an existing SVDAG representing a voxelized scene [S2, unofficial].
**Outputs:** A Symmetry-aware Sparse Voxel DAG (SSVDAG) stored in a GPU-friendly format [S1, unofficial].

**Data Structures:**
1.  **Leaf Node:** Represents a $2^3$ voxel grid [S1, unofficial].
    *   **Canonical Representation ($G^*$):** The unique binary grid among all 8 reflections that yields the maximum integer value when bits are concatenated [S1, S2, unofficial][S3].
    *   **Canonical Transformation ($T^*$):** The specific reflection combination (encoded in 3 bits: X, Y, Z) that maps the original grid $G$ to $G^*$ [S1, S2, unofficial].
    *   **Invariant Bits:** A 3-bit mask indicating invariance to reflections along X, Y, and Z axes [S1, unofficial].
2.  **Inner Node:**
    *   **Header:** 16 bits. Contains a 2-bit code for each of the 8 potential children [S2, unofficial]. Tag `00` indicates a null pointer (not stored) [S2, unofficial]. Other tags indicate the format of the following child pointer [S2, unofficial].
    *   **Child Pointers:** Variable-length tagged pointers [S1, unofficial].
        *   **Tag `01` (2 bytes):** 3 bits encode the transformation $T_{x,y,z}$; 13 bits encode the offset (in level-words) from the start of the next level array [S2, unofficial]. A level-word is 2 bytes for inner levels and 8 bytes for leaf levels [S2, unofficial]. This allows referencing nodes within the first $2^{14}$ bytes of an inner level or $2^{16}$ bytes of the leaf level [S2, unofficial].
3.  **Indexing Structure:**
    *   Maximum level $L$.
    *   Three 32-bit offsets indicating the start of each level in the inner level array [S2, unofficial].

**Construction Algorithm (Bottom-Up):**
The construction reduces an SVO to a minimal SSVDAG by alternating phases at each level, starting from the finest level $L-1$ up to the root at level 0 [S1, S2, unofficial].

1.  **Leaf Clustering:**
    *   For each leaf node (a $2^3$ voxel grid $G$), compute its canonical representation $G^*$ and transformation $T^*$ using a precomputed lookup table of 256 entries [S1, S2, unofficial][S3].
    *   Sort leaves by $G^*$.
    *   Perform a streaming pass: merge nearby leaves with identical $G^*$ into a single representative [S1, unofficial]. The tag for each non-representative leaf is the transformation $T$ that maps the original grid to the representative's canonical grid [S1, S2, unofficial].
    *   Compute invariant bits for leaves: a leaf is invariant to axis $A$ if $G^*$ is identical to the reflection of $G$ across axis $A$ [S1, unofficial].
2.  **Inner Node Clustering:**
    *   Sort inner nodes by the lexicographically sorted set of their child pointers [S1, S2, unofficial].
    *   Perform a streaming pass to group nodes with identical pointer sets [S1, unofficial].
    *   For each group, verify self-similarity under the 8 possible reflection transformations $T_{x,y,z}$ [S1, unofficial].
    *   **Similarity Check:** Two nodes $n_1$ and $n_2$ are similar under $T$ if for every tagged pointer $(tag, p)$ in $n_1$, the corresponding pointer in $n_2$ is $(T(tag), p)$ if $p$ is not invariant to $T$, or $(T(tag) \oplus T, p)$ if $p$ is invariant [S1, S2, unofficial].
    *   **Invariant Bit Propagation:** An inner node is invariant to axis $A$ if all its children are invariant to $A$, or if the left and right children are mirrors of each other across $A$ [S1, unofficial]. Pull these bits up from children during merging [S1, unofficial].
    *   Select one representative per group. The tag for each non-representative node in the group is the transformation $T$ that maps it to the representative [S1, S2, unofficial].
    *   Repeat for all 8 transformations, stopping at the first match [S1, unofficial].
3.  **Pointer Update:** Replace pointers in the immediately higher level with tagged pointers to the single representative [S1, S2, unofficial].
4.  **Encoding (Variable Bit-Rate):**
    *   **Frequency-Based Compaction:** Sort representatives at each level by their reference count (most referenced first) [S1, S2, unofficial].
    *   **Offset Encoding:** Replace child pointers with offsets from the beginning of the level array [S2, unofficial]. Use the smallest available bit-width (e.g., 2-byte format) that covers the maximum offset [S1, S2, unofficial].
    *   **Leaf Grouping (Coarsening):** Group $2^3$ leaves into $4^3$ inner nodes at level $L-2$ without new matching, encoding them as simple grids in a single array of bricks (64 bits each) [S1, S2, unofficial].

**Formulas:**
*   Canonical transformation: $T^*_{x,y,z} = \arg \max_{T_{x,y,z}} B(T_{x,y,z}(G))$, where $B(G)$ is the binary number obtained by concatenating all voxel occupancy bits of grid $G$ in linear order. $G^*$ is the canonical representation with the largest integer value [S1, S2, unofficial][S3].
*   Transformation property: $T_{x,y,z}^{-1} = T_{x,y,z}$. It is encoded using 3 bits corresponding to reflections along the X, Y, and Z axes [S2, unofficial].

**Parameters:**
*   Symmetry transform: Planar reflections along the main grid directions are selected to achieve good building and tracing performance [S1, S2, unofficial].
*   Leaf size for construction: $2^3$ voxels. A precomputed table of 256 entries maps all possible $2^3$ voxel combinations to the canonical transformation and the unique canonical representation (one of 46 possible ones) [S1, S2, unofficial][S3].

**Edge Cases and Pitfalls:**
*   **Out-of-core construction:** When the model exceeds available memory, an SSVDAG of depth $L$ is constructed by estimating a level $L_0 < L$ where subtrees fit in memory. For each voxel at $L_0$, a separate and independent reduction process is performed confined to their spatial regions. Processing subtrees separately finds symmetries only within the spatial region of each subtree, not globally. This is not a limitation because subsequent bottom-up merges restart reduction from the leaf level of merged subtrees, eventually capturing global symmetries [S1, unofficial].
*   **Invariance assumption:** Original SSVDAG assumes invariance along x and y axes implies xy invariance. This is false; a grid can be invariant under xy but not x or y individually. A 7-bit mask storing invariance for x, y, z, xy, yz, xz, and xyz symmetries corrects this [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Precomputed constant: 256 entries mapping 2^3 voxel bitmasks to (canonical_rep, canonical_transform)
PRECOMPUTED_TABLE = [...] 

def construct_ssvdag(levels):
    # levels: list of node lists, from finest (L-1) to root (0)
    for level in range(len(levels) - 1, -1, -1):
        nodes = levels[level]
        
        if level == len(levels) - 1:
            # Leaf Clustering
            for node in nodes:
                grid_bits = node.grid_to_bits()
                node.canonical_rep, node.canonical_transform = PRECOMPUTED_TABLE[grid_bits]
                node.invariant_bits = compute_leaf_invariants(node.grid, node.canonical_transform)
            
            nodes.sort(key=lambda n: n.canonical_rep)
            
            representatives = []
            for node in nodes:
                if not representatives or representatives[-1].canonical_rep != node.canonical_rep:
                    rep = copy_node(node)
                    rep.is_representative = True
                    representatives.append(rep)
                else:
                    node.tag = node.canonical_transform
                    node.pointer = representatives[-1]
            
            levels[level] = representatives
        else:
            # Inner Node Clustering
            nodes.sort(key=lambda n: tuple(sorted((p.tag, p.pointer) for p in n.children)))
            
            representatives = []
            for node in nodes:
                matched_rep = None
                for rep in representatives:
                    if pointers_match_set(node.children, rep.children):
                        for t in range(8):
                            if check_similarity(node, rep, t):
                                matched_rep = rep
                                node.tag = t
                                node.pointer = rep
                                break
                        if matched_rep:
                            break
                
                if not matched_rep:
                    rep = copy_node(node)
                    rep.is_representative = True
                    rep.invariant_bits = compute_inner_invariants(rep)
                    representatives.append(rep)
                    node.pointer = rep
                    node.tag = 0 # Identity transform
            
            levels[level] = representatives
        
        # Frequency-based compaction and encoding
        nodes.sort(key=lambda n: -n.reference_count)
        encode_pointers(nodes)

def compute_leaf_invariants(grid, transform):
    inv = 0
    for axis in range(3):
        if reflect(grid, axis) == grid:
            inv |= (1 << axis)
    return inv

def pointers_match_set(children1, children2):
    return sorted((p.pointer for p in children1)) == sorted((p.pointer for p in children2))

def check_similarity(node1, node2, transform):
    for i in range(8):
        p1 = node1.children[i]
        j = reflect_index(i, transform)
        p2 = node2.children[j]
        
        if p1.pointer != p2.pointer:
            return False
            
        tag1 = p1.tag
        tag2 = p2.tag
        
        if is_invariant(p1.pointer, transform):
            if tag2 != (tag1 ^ transform) and tag2 != tag1:
                return False
        else:
            if tag2 != (tag1 ^ transform):
                return False
    return True

def compute_inner_invariants(node):
    inv = 0
    for axis in range(3):
        all_inv = all(is_invariant(child.pointer, axis) for child in node.children)
        mirror_inv = is_mirror_symmetry(node.children, axis)
        if all_inv or mirror_inv:
            inv |= (1 << axis)
    return inv

def is_invariant(pointer, axis_or_transform):
    return (pointer.invariant_bits & axis_or_transform) != 0

def is_mirror_symmetry(children, axis):
    idx1 = axis * 2
    idx2 = axis * 2 + 1
    c1 = children[idx1]
    c2 = children[idx2]
    return c1.pointer == c2.pointer and c1.tag == (c2.tag ^ (1 << axis))

def reflect_index(child_idx, transform):
    idx = child_idx
    if transform & 1: idx = 1 - (idx % 2) + (idx // 2) * 2
    if transform & 2: idx = idx % 2 + ((idx // 2) % 2) * 2
    if transform & 4: idx = idx % 4 + (idx // 4) * 4
    return idx

def encode_pointers(nodes):
    for i, node in enumerate(nodes):
        node.offset = i
        node.pointer = None
```

## Subtopics

### [SSVDAG Node Layout and Tagged Pointer Encoding](1349-ssvdag-node-layout-and-tagged-pointer-encoding.md)
This method defines the memory layout and pointer encoding scheme for Symmetry-aware Sparse Voxel Directed Acyclic Graphs (SSVDAGs) to minimize memory consumption while maintaining GPU-friendly traversal performance. It replaces fixed-size child pointers with variable-length tagged pointers (2 or 4 bytes) that embed transformation codes, addressing a key limitation of standard SVDAGs where all non-null pointers consume 4 bytes.

### [SSVDAG Ray Traversal](5175-ssvdag-ray-traversal.md)
SSVDAG Ray Traversal is a shader-based ray traversal algorithm designed for Symmetry-aware Sparse Voxel Directed Acyclic Graphs (SSVDAGs). It solves the problem of efficiently rendering high-resolution, compressed voxel data on the GPU by handling variable-size tagged pointers and symmetry transformations (planar reflections) during the traversal process. It sets itself apart from standard SVDAG traversal by supporting 0, 2, and 4-byte pointers and applying mirror masks to access child nodes, while distinguishing itself from sibling methods by its specific integration of Level of Detail (LOD) and beam optimization tailored to the SSVDAG memory layout.

### [Transform-Aware Sparse Voxel Directed Acyclic Graph (TSVDAG)](8405-transform-aware-sparse-voxel-directed-acyclic-graph-tsvdag.md)
TSVDAG extends Sparse Voxel Directed Acyclic Graphs (SVDAG) by detecting and encoding repeating geometry that aligns with node boundaries through destructive translations, mirror symmetries, and axis permutations. It solves the limitation of standard SVDAGs, which only merge subtrees that are identical in position and orientation, by allowing voxels to be translated out of a subtree (disappearing) to match translated counterparts. This enables significantly higher compression ratios for scenes with repetitive structures, at the cost of increased preprocessing complexity and rendering overhead due to variable-length pointer encoding and additional traversal state.

### Out-of-core SSVDAG Construction
A process to construct an SSVDAG of depth $L$ when the full model exceeds available memory, by recursively reducing subtrees and merging them bottom-up [S1, unofficial].
1. Estimate level $L_0 < L$ where subtrees fit in memory [S1, unofficial].
2. For each voxel at $L_0$, perform independent reduction: (a) Create in-core voxelized representation of depth $L-L_0$ (stream triangles if needed); (b) Reduce to SSVDAG using the in-core algorithm and store on disk [S1, unofficial].
3. Recursively merge reduced representations bottom-up: (a) Load SSVDAGs of relevant voxels, construct DAG up to common root; (b) Apply reduction to union of SSVDAGs, store on disk [S1, unofficial].
4. Repeat until root is a single SSVDAG.
Parallelization: On a machine with `num_procs` processors, divide max available in-core memory by `num_procs` to set memory budget per subtree, then perform `num_procs` reductions in parallel [S1, unofficial].
Pitfall: Processing subtrees separately finds symmetries only within the spatial region of each subtree, not globally. This is not a limitation because subsequent bottom-up merges restart reduction from the leaf level of merged subtrees, eventually capturing global symmetries [S1, unofficial].

### Canonical Representation for Symmetry-Aware SVDAG Leaves
A deterministic method to select a single representative grid from a set of grids equivalent under symmetry transformations, used to detect duplicate leaves in SVDAGs [S3].
For each grid $g$, apply all symmetry transformations $S_{x,y,z}$ [S3]. Compute $B(S_{x,y,z}(g))$ for each. Select the grid with the maximum $B$ value as $g^\star$ [S3]. Store $g^\star$ and the transformation that produced it [S3].
Formula: $g^\star = \arg\max_{S_{x,y,z}} B(S_{x,y,z}(g))$, where $B(g)$ is the binary number obtained by concatenating all voxels of $g$ [S3].
Layout: Precomputed look-up table storing the canonical representation $g^\star$ and the accompanying transformation for each possible $2^3$ voxel grid [S3].

### Recursive Symmetry Detection for Inner Nodes
A bottom-up algorithm to find duplicate inner nodes by recursively applying mirror symmetry transformations to child subtrees [S3].
Process the tree from the bottom up. For each inner node, swap its children along the respective symmetry axis and apply the same transformation to those subtrees [S3]. Ensure that child subtrees equivalent under a symmetry transformation have the same child pointer addresses. This is guaranteed by the bottom-up processing order [S3]. Reduce search space by clustering nodes with the same child pointers [S2, unofficial]. Perform an exhaustive search for the eight possible transformations $S_{x,y,z}$ to find representative inner nodes and compute their mirror invariance [S3].
Layout: Each subtree maintains a temporary 3-bit mask storing its invariance to x, y, or z symmetry ($g \equiv_{S_{x,y,z}} g$) [S3].

### Improved Invariance Mask for SSVDAG
An extension of the SSVDAG invariance mask to capture combined symmetries (e.g., xy invariance) that are not implied by individual axis invariances [S3].
Layout: A 7-bit mask storing invariance for: x, y, z, xy, yz, xz, and xyz symmetries [S3].
Pitfall: Original SSVDAG assumes invariance along x and y axes implies xy invariance. This is false; a grid can be invariant under xy but not x or y individually [S3]. The 7-bit mask corrects this [S3].

## Operating characteristics
**Time and Memory Complexity:**
*   Construction is an external-memory process, alternating clustering, pointer update, and encoding phases at each level [S1, S2, unofficial].
*   Memory usage is significantly lower than SVOs and SVDAGs. On the PowerPlant scene (256K$^3$ resolution, ~100 billion non-empty voxels), SSVDAG storage is <575 MB (0.048 bits/voxel). An SVO would require 31.1 GB (55x more), and an SVDAG would require 1.0 GB (2x more) [S1, unofficial].
*   On the PowerPlant scene (64K$^3$ resolution, ~6 billion non-empty voxels), SSVDAG stores data in <86 MB (0.123 bits/voxel), compared to 16.2 GB for SVO and 167 MB for SVDAG [S2, unofficial].

**Measured Performance:**
*   Real-time GPU in-core visualization with shading and shadows is achieved for the full Boeing 777 model at sub-millimetric precision [S1, S2, unofficial].
*   Tracing overhead for SSVDAG compared to standard SVO/SVDAG is less than 15% [S2, unofficial].
*   The most common 10% of nodes account for nearly 90% of references at level 14 and nearly 50% at level 11 in the Powerplant dataset (64K$^3$), justifying variable-bit-rate encoding [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** High compression ratio for scenes with reflective symmetry; GPU-friendly traversal; out-of-core construction support.
*   **Limitations:** Compression gain depends on the presence of reflective symmetry; preprocessing complexity is higher than SVO/SVDAG due to symmetry detection and variable-bit encoding [S1, S2, unofficial].

## Background
SSVDAG was introduced by Alberto Jaspe Villanueva, Fabio Marton, and Enrico Gobbetti from CRS4 [S1, S2, unofficial]. It is based on the earlier work "SSVDAGs: Symmetry-aware Sparse Voxel DAGs" presented at the 20th ACM SIGGRAPH Symposium on Interactive 3D Graphics and Games in 2016 [S1, unofficial]. The method extends the concept of Sparse Voxel DAGs (SVDAGs) by incorporating symmetry-aware merging and variable-bit-rate pointer encoding to achieve superior compression for high-resolution voxelized scenes [S1, S2, unofficial].

## Sources
[S1] Symmetry-aware Sparse Voxel DAGs (SSVDAGs) for compression-domain tracing of high-resolution geometric scenes, https://albertojaspe.net/publications/2017-JCGT-ssvdags.pdf, fetched 2026-10-24 (unofficial)
[S2] PDF SSVDAGs: Symmetry-aware Sparse Voxel DAGs - CRS4, https://www.crs4.it/vic/data/papers/i3d2016-symmetry-dags.pdf, fetched 2026-10-27 (unofficial)
[S3] Transform-Aware Sparse Voxel Directed Acyclic Graphs, https://publications.graphics.tudelft.nl/rails/active_storage/blobs/redirect/eyJfcmFpbHMiOnsibWVzc2FnZSI6IkJBaHBBdjBUIiwiZXhwIjpudWxsLCJwdXIiOiJibG9iX2lkIn19--3e9c1bfab97521b420d59c348403286749dcf70d/I3D_authors_version.pdf, fetched 2026-11-01
