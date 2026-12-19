# Pointerless Sparse Voxel Directed Acyclic Graph (PSVDAG)

Also called: Pointerless Sparse Voxel DAG

## Overview
The Pointerless Sparse Voxel Directed Acyclic Graph (PSVDAG) is a hierarchical data structure that represents a 3D voxel grid as a directed acyclic graph without using explicit pointers to child nodes [S1]. It solves the memory overhead problem of standard Sparse Voxel Directed Acyclic Graphs (SVDAGs) [2791-sparse-voxel-dags.md] by replacing fixed-width pointers with a compact, variable-length binary encoding of child references via Labels and Callers [S1]. Unlike standard SVDAGs, which use 32-bit pointers and 32-bit aligned masks, PSVDAG eliminates pointers entirely, achieving significant compression (up to 5.33-fold) through frequency-based compaction and the omission of trailing passive children [S1]. It sets itself apart from Pointerless Sparse Voxel Octrees (PSVOs) by allowing Common Subtree Merging (CSM) via Labels/Callers, while distinguishing itself from SVDAGs by being pointerless, making it more suitable for archiving and streaming than for immediate traversal [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid $R$ of size $N \times N \times N$ voxels, where $N = 2^n$ for some integer $n$ [S1]. Each voxel is binary: active ('1') or passive ('0') [S1].
*   **Output:** A linearized binary stream representing the PSVDAG structure, consisting of Inner Nodes (INODEs) and Leaf Nodes (LNODEs) stored in $n$ levels [S1].

**Data Structures and Layout:**
The structure is defined by the following Backus-Naur Form (BNF) [S1]:

$$
\begin{aligned}
\text{PSVDAG} &::= \langle \text{NODE} \rangle \\
\text{NODE} &::= \langle \text{INODE} \rangle \mid \langle \text{LNODE} \rangle \\
\text{INODE} &::= \langle \text{ACHNC} \rangle \langle \text{CHNM} \rangle \\
\text{ACHNC} &::= (3)\langle \text{BIT} \rangle \\
\text{CHNM} &::= (1)^*(8)\langle \text{HT} \rangle \\
\text{HT} &::= \text{"00"} \mid \text{"01"}\langle \text{LAB} \rangle \langle \text{NODE} \rangle \mid \text{"10"}\langle \text{CAL} \rangle \mid \text{"11"}\langle \text{NODE} \rangle \\
\text{LAB} &::= \langle \text{SIZ} \rangle \langle \text{VAL} \rangle \\
\text{CAL} &::= \langle \text{SIZ} \rangle \langle \text{VAL} \rangle \\
\text{SIZ} &::= (5)\langle \text{BIT} \rangle \\
\text{VAL} &::= (1)^*(32)\langle \text{BIT} \rangle \\
\text{LNODE} &::= (8)\langle \text{BIT} \rangle \\
\text{BIT} &::= \text{"0"} \mid \text{"1"}
\end{aligned}
$$

*   **Levels:** Nodes are stored in $n$ levels, marked by $l \in \{0, \dots, n-1\}$ [S1]. The root is at $l=0$ [S1]. Inner nodes exist at $l \le n-2$ [S1]. Leaf nodes exist at $l = n-1$ [S1].
*   **ACHNC (Active Child Node Count):** A 3-bit unsigned integer representing the number of active child nodes minus one ($c-1$) [S1]. Range: 0–7 (representing 1–8 active children) [S1].
*   **CHNM (Child Node Mask):** A sequence of 1 to 8 Header Tags (HT) [S1]. Passive children (HT '00') appearing after the last active child are omitted to save space [S1].
*   **Header Tags (HT):** 2-bit identifiers for child octants [S1]:
    *   `'00'`: Passive child. No further data follows [S1].
    *   `'01'`: Unique node serving as a template. Followed by a Label (LAB) and the Node (NODE) data [S1].
    *   `'10'`: Non-unique node (referenced elsewhere). Followed by a Caller (CAL) [S1].
    *   `'11'`: Unique node. Followed by the Node (NODE) data directly [S1].
*   **Label (LAB) and Caller (CAL):** Both have the structure $\langle \text{SIZ} \rangle \langle \text{VAL} \rangle$ [S1].
    *   **SIZ:** 5-bit unsigned integer (0–31) [S1]. Represents the number of bits in VAL minus 1 [S1].
    *   **VAL:** Variable-length bit vector of length $\text{SIZ} + 1$ bits [S1]. Range: $0$ to $2^{\text{SIZ}+1}-1$ [S1]. If $\text{SIZ}=0$, VAL is 1 bit [S1].
    *   **Uniqueness:** Labels and Callers are unique within a level [S1]. The level index is not stored but derived during traversal [S1]. A Caller references the same node as a Label if they share the same level, SIZ, and VAL [S1].
*   **Leaf Node (LNODE):** Stored at level $l = n-1$ [S1]. Consists of exactly 8 bits representing the 8 voxels in the $2 \times 2 \times 2$ octant [S1]. Bit 0 is passive, Bit 1 is active [S1]. Bits are ordered according to the selected space-filling curve (z-order or Hilbert) [S1].

**Numbered Steps:**
1.  **Voxelization:** Convert the input scene into a binary voxel grid $R$ of size $N \times N \times N$ ($N=2^n$) [S1].
2.  **Tree Construction:** Recursively subdivide the grid [S1]. If an octant contains only passive voxels, it becomes a leaf or is marked passive [S1]. If it contains active voxels and is not a leaf level, it becomes an Inner Node [S1]. If it is at level $n-1$, it becomes a Leaf Node [S1].
3.  **SVDAG Identification:** Identify common subtrees (nodes referenced by multiple parents) to form the DAG structure [S1].
4.  **Frequency Analysis:** For each level $l$, count the reference frequency of each unique node [S1]. Create a set $\text{NOD}$ of nodes referenced more than once, sorted by descending frequency [S1]:
    $$ \text{NOD} = \{nod_0, nod_1, \dots, nod_{p-1}\} $$
5.  **Label Assignment (Frequency-Based Compaction):** Generate a set of labels $\text{LAB}$ with ascending binary lengths [S1]. Assign the shortest label to the most frequent node [S1]:
    $$ \text{LAB} = \{lab_0, lab_1, \dots, lab_{p-1}\} $$
    Node $nod_i$ is assigned label $lab_i$ [S1]. The label $lab_i$ has length $\text{len}_i$, and any corresponding Caller also has length $\text{len}_i$ [S1].
6.  **Encoding Inner Nodes:** For each Inner Node at level $l$:
    *   Determine the number of active children $c$ [S1]. Encode $c-1$ into ACHNC (3 bits) [S1].
    *   Iterate through octants $i=0$ to $7$:
        *   If octant $i$ is passive:
            *   If it is the last active child or before it, encode HT `'00'` [S1].
            *   If it is after the last active child, omit it (implied by ACHNC) [S1].
        *   If octant $i$ is active:
            *   If the node is unique (referenced once): Encode HT `'11'`, then encode the child NODE recursively [S1].
            *   If the node is non-unique (referenced $>1$ times):
                *   If this is the first reference (template): Encode HT `'01'`, then the assigned Label LAB, then the child NODE recursively [S1].
                *   If this is a subsequent reference: Encode HT `'10'`, then the Caller CAL (same SIZ/VAL as the template's Label) [S1].
7.  **Encoding Leaf Nodes:** For each Leaf Node at level $n-1$:
    *   Encode the 8 voxel bits into LNODE [S1].
8.  **Linearization:** Concatenate the binary representations of all nodes in Depth-First order [S1]. This ensures Labels are processed before their corresponding Callers [S1].

**Formulas:**
*   Uncompressed space size for grid $R$: $S = 2^{3n}$ [b], where $n$ is the level count such that $N = 2^n$ [S1].

**Parameters:**
*   $n$: Grid depth, where $N=2^n$ [S1]. Typical values depend on resolution (e.g., $n=8$ for $256^3$) [S1].
*   SIZ: 5-bit field, range 0–31 [S1].
*   Space-filling curve: Z-order or Hilbert [S1].

**Edge Cases and Pitfalls:**
*   **Pointer Reconstruction:** Header Tags in the CHNM do not form a continuous bit vector if passive children are omitted [S1]. The ACHNC is required to reconstruct the full mask or convert to SVDAG [S1].
*   **Traversal Order:** Depth-First traversal is mandatory to ensure Labels (templates) are processed before Callers referencing them [S1].
*   **Precision:** VAL is limited to 32 bits (SIZ up to 31) [S1]. If a node requires more than 32 bits for its label, the structure cannot represent it directly [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def int_to_bits(value: int, width: int) -> str:
    """Converts an integer to a fixed-width binary string."""
    return format(value, f'0{width}b')

def flatten_octant(grid: list) -> list:
    """Flattens a 3D grid into a 1D list of bits."""
    return [v for x in grid for y in x for v in y]

def is_passive(grid: list) -> bool:
    """Checks if all voxels in a grid are 0."""
    return all(v == 0 for x in grid for y in x for v in y)

def split_octant(grid: list) -> list:
    """Splits a 2^k x 2^k x 2^k grid into 8 sub-grids of size 2^(k-1)."""
    size = len(grid)
    half = size // 2
    children = []
    for z in range(2):
        for y in range(2):
            for x in range(2):
                sub = [[[grid[x*half+dx][y*half+dy][z*half+dz] for dz in range(half)] 
                        for dy in range(half)] for dx in range(half)]
                children.append(sub)
    return children

def encode_label(siz: int, val: int) -> str:
    """Encodes a Label or Caller: <SIZ><VAL>."""
    siz_bits = int_to_bits(siz, 5)
    val_len = siz + 1
    val_bits = int_to_bits(val, val_len)
    return siz_bits + val_bits

def encode_psvdag(voxel_grid: list, level: int, max_level: int, 
                  label_map: dict, caller_map: dict) -> str:
    """
    Recursively encodes a voxel grid into PSVDAG binary stream.
    voxel_grid: 3D array of bits (0 or 1)
    level: current depth (0 is root)
    max_level: total depth n (leaf level is n-1)
    label_map: dict mapping node_id -> (siz, val) for templates [S1]
    caller_map: dict mapping node_id -> (siz, val) for callers [S1]
    """
    # Base case: Leaf Node
    if level == max_level - 1:
        bits = flatten_octant(voxel_grid)
        return ''.join(str(b) for b in bits)

    # Check if octant is passive (all zeros)
    if is_passive(voxel_grid):
        return "00" # Passive Header Tag

    # Determine active children and their sub-grids
    children_grids = split_octant(voxel_grid)
    active_indices = [i for i, g in enumerate(children_grids) if not is_passive(g)]
    achnc = len(active_indices) - 1
    
    # Encode ACHNC (3 bits)
    achnc_bits = int_to_bits(achnc, 3)
    
    chnm_bits = ""
    last_active_idx = active_indices[-1] if active_indices else -1
    
    for i in range(8):
        if i > last_active_idx:
            # Trailing passive children are omitted [S1]
            break
            
        child_grid = children_grids[i]
        
        if is_passive(child_grid):
            chnm_bits += "00"
        else:
            # Active child
            node_id = tuple(flatten_octant(child_grid)) + (level + 1,)
            node_type = label_map.get(node_id, caller_map.get(node_id, 'unique'))
            
            if node_type == 'unique':
                chnm_bits += "11"
                # Encode the node directly
                chnm_bits += encode_psvdag(child_grid, level + 1, max_level, label_map, caller_map)
            elif node_type == 'template':
                chnm_bits += "01"
                # Encode Label
                siz, val = label_map[node_id]
                chnm_bits += encode_label(siz, val)
                # Encode the node recursively
                chnm_bits += encode_psvdag(child_grid, level + 1, max_level, label_map, caller_map)
            elif node_type == 'caller':
                chnm_bits += "10"
                # Encode Caller
                siz, val = caller_map[node_id]
                chnm_bits += encode_label(siz, val)
                
    return achnc_bits + chnm_bits
```

## Subtopics

### [PSVDAG Label/Caller Encoding with Frequency-Based Compaction](1152-psvdag-label-caller-encoding-with-frequency-based-compaction.md)
Replaces fixed 32-bit pointers with variable-length binary labels/callers to minimize memory footprint through frequency-based sorting and level-wise label space reset. It sets itself apart from standard SVDAG by achieving significant compression (up to 5.33-fold) at the cost of requiring label reconstruction during traversal. Choose it when maximum compression is required over traversal speed.

## Operating characteristics
*   **Time Complexity:** Construction requires frequency analysis and label assignment, which adds overhead compared to standard SVDAG construction [S1]. Traversal is slower than pointer-based structures because labels must be decoded and matched to nodes, preventing direct pointer dereferencing [S2].
*   **Memory Complexity:** Significantly reduced compared to SVDAG [S1]. By eliminating 32-bit pointers and using variable-length labels, it achieves compression ratios up to 5.33-fold over standard SVDAGs [S1]. The space for an uncompressed grid is $S = 2^{3n}$ bits [S1].
*   **Performance:** Suitable for archiving and streaming due to compact binary representation [S2]. Unsuitable for real-time rendering or immediate traversal where pointer-based SVDAGs or PSVOs are preferred [S2].
*   **Strengths:** High compression via CSM and pointerless encoding [S1]. ACHNC allows quick conversion to SVDAG if traversal is needed later [S2].
*   **Limitations:** Slower traversal [S2]. Complex construction due to frequency compaction [S1]. No direct random access to children without decoding [S2].

## Background
PSVDAGs were proposed in 2020 [S1][S2]. They were developed to combine the space-saving advantages of Pointerless Sparse Voxel Octrees (PSVOs) with the Common Subtree Merging (CSM) capabilities of Sparse Voxel Directed Acyclic Graphs (SVDAGs) [S2]. Out-of-core construction of Sparse Voxel Octrees (SVOs) from triangle meshes was introduced in prior research [S2].

## Sources
[S1] PSVDAG: Compact Voxelized Representation of 3D Scenes Using Pointerless Sparse Voxel Directed Acyclic Graphs, https://doi.org/10.31577/cai_2020_3_587, fetched 2026-10-26
[S2] Transforming Hierarchical Data Structures – a PSVDAG–SVDAG Conversion Algorithm, https://doi.org/10.12700/aph.18.8.2021.8.3, fetched 2026-10-30
