# Pointerless Sparse Voxel Directed Acyclic Graph (PSVDAG)

Also called: Pointerless Sparse Voxel DAG

## Overview
The Pointerless Sparse Voxel Directed Acyclic Graph (PSVDAG) is a hierarchical data structure that represents a 3D voxel grid as a directed acyclic graph without using memory pointers [S1]. It solves the high memory overhead of standard Sparse Voxel DAGs (SVDAGs) by replacing fixed-width child pointers with variable-length binary labels and callers, enabling Common Subtree Merging (CSM) while significantly reducing storage size [S1, S2]. Unlike standard SVDAGs, which use 32-bit pointers, PSVDAG achieves compression ratios up to 5.33-fold by omitting trailing passive children and applying frequency-based compaction to label lengths, at the cost of requiring label reconstruction during traversal [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid $R$ of size $N \times N \times N$ voxels, where $N = 2^n$ and $n \in \mathbb{N}$. Each voxel is binary: active ('1') or passive ('0') [S1].
*   **Output:** A binary bit-stream representing the PSVDAG structure, stored in $n$ levels [S1].

**Data Structures and Layout:**
The PSVDAG is defined by Backus-Naur Form (BNF) [S1]:
$$
\begin{aligned}
\text{PSVDAG} &::= \langle \text{NODE} \rangle \\
\text{NODE} &::= \langle \text{INODE} \rangle \mid \langle \text{LNODE} \rangle \\
\text{INODE} &::= \langle \text{ACHNC} \rangle \langle \text{CHNM} \rangle \\
\text{ACHNC} &::= (3)\langle \text{BIT} \rangle \\
\text{CHNM} &::= (1)^*(8)\langle \text{HT} \rangle \\
\text{HT} &::= "00" \mid "01"\langle \text{LAB} \rangle \langle \text{NODE} \rangle \mid "10"\langle \text{CAL} \rangle \mid "11"\langle \text{NODE} \rangle \\
\text{LAB} &::= \langle \text{SIZ} \rangle \langle \text{VAL} \rangle \\
\text{CAL} &::= \langle \text{SIZ} \rangle \langle \text{VAL} \rangle \\
\text{SIZ} &::= (5)\langle \text{BIT} \rangle \\
\text{VAL} &::= (1)^*(32)\langle \text{BIT} \rangle \\
\text{LNODE} &::= (8)\langle \text{BIT} \rangle \\
\text{BIT} &::= "0" \mid "1"
\end{aligned}
$$

**Fields:**
1.  **Inner Node (INODE):**
    *   **ACHNC (Active Child Node Count):** A 3-bit unsigned integer storing $c - 1$, where $c$ is the number of active children (1–8) [S1]. Active children are those with Header Tags (HT) '01', '10', or '11' [S1].
    *   **CHNM (Child Node Mask):** A sequence of 1 to 8 Header Tags (HT) [S1]. Passive children ('00') appearing after the last active child are omitted from the CHNM to save space [S1].
2.  **Header Tag (HT):** 2 bits.
    *   `'00'`: Passive child. No following data [S1].
    *   `'01'`: Non-unique node serving as a template. Followed by Label (LAB) and the Node (NODE) data [S1].
    *   `'10'`: Non-unique node not serving as a template. Followed by Caller (CAL) [S1].
    *   `'11'`: Unique node (referenced only once). Followed directly by the Node (NODE) data [S1].
3.  **Label (LAB) / Caller (CAL):**
    *   **SIZ:** 5-bit unsigned integer (0–31). Represents the number of bits in VAL minus 1 [S1].
    *   **VAL:** Variable-length bit vector of length $SIZ + 1$ bits. Range: $0$ to $2^{SIZ+1} - 1$. If $SIZ=0$, VAL is 1 bit [S1].
    *   Labels and Callers are unique within a specific level $l$ [S1]. The level index is not stored but derived during traversal [S1].
    *   A Caller references the same node as a Label if they share the same level, SIZ, and VAL [S1].
4.  **Leaf Node (LNODE):**
    *   Stored at level $l = n - 1$ [S1].
    *   Consists of exactly 8 bits representing the 8 voxels in the $2 \times 2 \times 2$ octant [S1].
    *   Bit 0 is passive, Bit 1 is active [S1].
    *   Bits are ordered according to a space-filling curve (z-order or Hilbert) [S1].

**Algorithm Steps:**

1.  **Grid Linearization:**
    Map the 3D voxel grid $R$ to a 1D sequence using a space-filling curve (z-order or Hilbert) [S1].
2.  **Tree Construction:**
    Recursively subdivide the grid. If an octant contains only passive voxels, it is a leaf (passive) [S1]. If it contains active voxels and is not at the base level ($l < n-1$), it becomes an Inner Node [S1]. If it is at the base level ($l = n-1$), it becomes a Leaf Node [S1].
3.  **DAG Reduction (Common Subtree Merging):**
    Identify identical subgraphs (nodes with identical voxel content and structure) across the tree [S1]. Replace multiple pointers to the same subgraph with a single Label and multiple Callers [S1].
    *   The first occurrence (in Depth-First traversal order) is marked with HT `'01'` and assigned a Label [S1].
    *   Subsequent occurrences are marked with HT `'10'` and assigned a Caller referencing the Label [S1].
    *   Unique nodes (referenced once) use HT `'11'` and store the node data directly [S1].
4.  **Frequency-Based Compaction:**
    For each level $l$, collect all nodes referenced more than once into a set $\text{NOD}$, sorted by descending reference frequency [S1]:
    $$ \text{NOD} = \{nod_0, nod_1, \dots, nod_{p-1}\} $$
    Generate a set of labels $\text{LAB}$ sorted by ascending binary length [S1]:
    $$ \text{LAB} = \{lab_0, lab_1, \dots, lab_{p-1}\} $$
    Assign $lab_i$ to $nod_i$. This minimizes the total bit-length of labels and callers [S1].
    *   Label generation starts with $SIZ=0, VAL=0$ [S1]. Increment VAL until $2^{SIZ+1}-1$, then increment SIZ and reset VAL [S1].
5.  **Binary Encoding:**
    Serialize the nodes level by level.
    *   For each Inner Node, write ACHNC (3 bits) [S1].
    *   Write CHNM: iterate octants 0–7. If active, write HT. If HT is `'01'`, write LAB then NODE. If `'10'`, write CAL. If `'11'`, write NODE. If passive and before the last active child, write `'00'` [S1]. If passive and after the last active child, omit [S1].
    *   For Leaf Nodes, write the 8 bits [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_psvdag(grid, n):
    """
    Encodes a 3D voxel grid into a PSVDAG bit-stream.
    grid: 3D array of bits (0 or 1), size 2^n x 2^n x 2^n
    n: level count (N = 2^n)
    Returns: list of bits representing the PSVDAG
    """
    # [G] Step 1: Build initial octree from grid, then merge identical subgraphs into a DAG.
    # Assign each distinct node a unique ID.
    root = build_and_merge_dag(grid, n)
    
    # [G] Step 2: Traverse DAG to count parent references for each node per level.
    level_nodes = {}
    for node in dag_traversal(root):
        level = node.level
        level_nodes.setdefault(level, []).append(node)
        for parent in node.parents:
            node.ref_count += 1
            
    # Step 3: Frequency-based compaction per level
    for level in range(n):
        nodes = level_nodes.get(level, [])
        # Sort nodes by reference frequency descending
        sorted_nodes = sorted(nodes, key=lambda x: x.ref_count, reverse=True)
        
        # Generate labels sorted by length ascending
        labels = generate_labels(len(sorted_nodes))
        
        # Assign labels to nodes
        for i, node in enumerate(sorted_nodes):
            node.label = labels[i]
            
    # Step 4: Serialize to bit-stream
    bits = []
    serialize_node(root, 0, bits)
    return bits

def serialize_node(node, current_level, bits):
    if node.is_leaf:
        bits.extend(node.voxel_bits)
        return

    # Determine last active child index to handle trailing passive child omission
    active_indices = [i for i, c in enumerate(node.children) if not c.is_passive]
    last_active_idx = active_indices[-1] if active_indices else -1
    
    # Write ACHNC (3 bits)
    achnc = len(active_indices) - 1
    bits.extend(integer_to_bits(achnc, 3))
    
    for octant_idx in range(8):
        child = node.children[octant_idx]
        
        if child.is_passive:
            if octant_idx > last_active_idx:
                break  # Omit trailing passive children
            else:
                bits.extend("00")  # Passive child before last active
                continue
        
        # Active child
        if child.ht_type == "01":  # Template
            bits.extend("01")
            bits.extend(label_to_bits(child.label))
            serialize_node(child, current_level + 1, bits)
        elif child.ht_type == "10":  # Caller
            bits.extend("10")
            bits.extend(label_to_bits(child.label))
        elif child.ht_type == "11":  # Unique
            bits.extend("11")
            serialize_node(child, current_level + 1, bits)

def label_to_bits(label):
    bits = integer_to_bits(label.siz, 5)
    val_bits = integer_to_bits(label.val, label.siz + 1)
    bits.extend(val_bits)
    return bits

def integer_to_bits(value, num_bits):
    return [(value >> i) & 1 for i in range(num_bits - 1, -1, -1)]

def generate_labels(count):
    labels = []
    siz = 0
    val = 0
    while len(labels) < count:
        length = siz + 1
        max_val = (1 << length) - 1
        while val <= max_val and len(labels) < count:
            labels.append(Label(siz, val))
            val += 1
        siz += 1
        val = 0
    return labels

class Label:
    def __init__(self, siz, val):
        self.siz = siz
        self.val = val
```

**Edge Cases and Pitfalls:**
*   **Trailing Passive Children:** Passive children ('00') after the last active child are omitted from the CHNM [S1]. The ACHNC is required to determine how many active children exist and where the CHNM ends [S1].
*   **Label Uniqueness:** Labels are unique only within a level [S1]. A label with the same SIZ and VAL in a different level refers to a different node [S1].
*   **Traversal Order:** Depth-First traversal is required to ensure that a Label (template) is processed before any Callers referencing it [S1].
*   **Precision:** SIZ is limited to 5 bits, allowing VAL up to 32 bits. This limits the maximum number of unique nodes per level to $2^{32}$, which is sufficient for most practical grids [S1].

## Subtopics

### [PSVDAG Label/Caller Encoding with Frequency-Based Compaction](1152-psvdag-label-caller-encoding-with-frequency-based-compaction.md)
This method replaces the fixed 32-bit child node pointers used in Sparse Voxel Directed Acyclic Graphs (SVDAG) with variable-length binary labels (callers) to enable pointerless traversal while minimizing memory footprint. It sets itself apart from standard SVDAG by achieving significant compression (up to 5.33-fold) through frequency-based sorting and level-wise label space reset, at the cost of requiring label reconstruction during traversal.

## Operating characteristics
*   **Time Complexity:** Construction requires identifying common subtrees (CSM) and sorting nodes by frequency, which is more complex than standard SVO construction [S2]. Traversal is slower than pointer-based SVDAGs because labels must be resolved, and the structure is not optimized for immediate random access [S2].
*   **Memory Complexity:** Significantly lower than SVDAGs due to the elimination of 32-bit pointers and the use of variable-length labels [S1]. Compression ratios up to 5.33-fold have been reported [S1].
*   **Performance:** Suitable for archiving and streaming due to compact binary representation [S2]. Unsuitable for real-time rendering or quick traversal where pointer chasing is preferred [S2].
*   **Scaling:** The number of unique labels per level is limited by the 5-bit SIZ field (max 32 bits for VAL).
*   **Strengths:** High compression, support for CSM, pointerless design simplifies memory management.
*   **Limitations:** Slower traversal, complex construction, requires ACHNC for reconstruction.

## Background
PSVDAGs were proposed in 2020 [S2]. They were developed to combine the space-saving advantages of Pointerless Sparse Voxel Octrees (PSVOs) with the Common Subtree Merging (CSM) capabilities of Sparse Voxel Directed Acyclic Graphs (SVDAGs) [S2]. Standard SVDAGs use 32-bit pointers, which consume significant memory, while PSVOs lack CSM support [S2]. PSVDAGs address this by using variable-length labels and callers, enabling CSM without pointers [S1, S2].

## Sources
[S1] PSVDAG: Compact Voxelized Representation of 3D Scenes Using Pointerless Sparse Voxel Directed Acyclic Graphs, https://doi.org/10.31577/cai_2020_3_587, fetched 2026-10-26
[S2] Transforming Hierarchical Data Structures – a PSVDAG–SVDAG Conversion Algorithm, https://doi.org/10.12700/aph.18.8.2021.8.3, fetched 2026-10-30
