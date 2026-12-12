# Isomorphic Node Recycling (DAOG)

Also called: Reciclaje de nodos isomorfos

## Overview
Isomorphic Node Recycling is a compression method that converts a Sparse Voxel Octree into a Directed Acyclic Octal Graph (DAOG) by reusing structurally identical (isomorphic) nodes [S1, unofficial]. It differs from standard tree-based representations by eliminating redundant memory allocations for identical substructures, thereby reducing the overall data size [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel $v$, a current node $n$, a bitstream $b$, a depth counter $d$, and a hash table $ht$ [S1, unofficial].
*   **Output:** The processed node and the updated hash table [S1, unofficial].

**Data Structures:**
1.  **Node:** Pointer-based internal nodes use `Node * children[8]` and `int64_t leafs` [S1, unofficial]. Serialized GPU nodes use `int32_t children[8]` (indices into a contiguous vector) and `int64_t leafs` [S1, unofficial].
2.  **Hash Table:** Stores references to unique node structures to enable reuse [S1, unofficial].

**Algorithm Steps:**
The method traverses the tree recursively [S1, unofficial]. For each node, it determines if the structure already exists in the hash table [S1, unofficial]. If it does, the existing node is reused; otherwise, a new node is created and inserted into the table [S1, unofficial].
1.  **Check Depth:** If $d > 0$ (internal node), retrieve the child index from the bitstream group: $c_{idx} = \text{group}(b, d, 3)$ [S1, unofficial]. Get the child node $c$ from the current node $n$ using $c_{idx}$ [S1, unofficial]. If $c$ exists and is already in the hash table, replace $c$ with the found node instance from the hash table [S1, unofficial]. If $c$ does not exist, create a new empty node [S1, unofficial]. Recursively process the child with depth $d+1$ [S1, unofficial]. Attach the processed child back into $n$ at position $c_{idx}$ [S1, unofficial]. Return the updated node and hash table [S1, unofficial].
2.  **Leaf Level:** If $d = 0$ (leaf level), create a new node $n'$ containing the voxel $v$ [S1, unofficial]. If $n'$ is in the hash table, replace $n'$ with the found node [S1, unofficial]. Otherwise, insert $n'$ into the hash table [S1, unofficial]. Return $n'$ and the updated hash table [S1, unofficial].

**Formulas:**
*   **Structure-Dependent Hash:** For an internal node, initialize $h = 0$ [S1, unofficial]. For all children $c$ in the node, XOR the recursive hash of the child into $h$: $h \leftarrow h \oplus \text{recursive}(c)$ [S1, unofficial]. For a leaf node, return its voxel information $\text{info}(n)$ [S1, unofficial].
*   **Uniform Distribution:** A secondary hash function distributes nodes uniformly into buckets to prevent collisions: $k \leftarrow (a \cdot k + b) \pmod p$ [S1, unofficial]. Here, $a$, $b$, and $p$ are constants, and $k$ is the accumulated XOR hash [S1, unofficial].

**Parameters:**
*   **Hash Table:** Used to store references to unique node structures to enable reuse [S1, unofficial].
*   **Constants:** $a$, $b$, $p$ for the uniform distribution step [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Precision and boundary handling for bitstream extraction are not specified in the sources [S1, unofficial].
*   The source specifies incrementing depth ($d+1$) during recursion, which deviates from standard decreasing-depth octree traversal but is implemented as documented [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for uniform distribution hash
HASH_A = 31
HASH_B = 17
HASH_P = 1000000007

class Node:
    def __init__(self, children=None, leafs=0):
        self.children = children if children is not None else [None] * 8
        self.leafs = leafs
    def is_voxel(self):
        return self.children[0] is None and self.leafs != 0
    def __hash__(self):
        return id(self)
    def __eq__(self, other):
        return self is other

def group(b, d, bits):
    """Extract `bits` from bitstream `b` starting at offset `d * bits`."""
    return (b >> (d * bits)) & ((1 << bits) - 1)

def isomorphic_recycle(v, n, b, d, ht):
    """
    Recursively process a node, reusing isomorphic structures.
    v: voxel data
    n: current node
    b: bitstream
    d: current depth
    ht: hash table mapping node -> node
    """
    if d > 0:
        c_idx = group(b, d, 3)
        c = n.children[c_idx] if n.children[c_idx] is not None else Node()
        if c in ht:
            c = ht[c]
        c, ht = isomorphic_recycle(v, c, b, d + 1, ht)
        n.children[c_idx] = c
        return n, ht
    else:
        n_prime = Node(leafs=v)
        if n_prime in ht:
            n_prime = ht[n_prime]
        else:
            ht[n_prime] = n_prime
        return n_prime, ht

def compute_hash(n):
    """Compute structural hash for isomorphism detection."""
    if not n.is_voxel():
        h = 0
        for c in n.children:
            if c is not None:
                h ^= compute_hash(c)
        h = (HASH_A * h + HASH_B) % HASH_P
        return h
    else:
        return n.leafs
```

## Subtopics

### Octree Serialization for GPU
A method to convert the sparse Octree/DAOG into a contiguous memory buffer for GPU transmission [S1, unofficial]. It replaces memory pointers with indices into a contiguous vector, ensuring the first entry is always the root node [S1, unofficial]. Serialization follows a Depth-First traversal [S1, unofficial]. The serialized node layout is: `struct Node { int32_t children[8]; int64_t leafs; }` [S1, unofficial].

## Operating characteristics
*   **Complexity:** Time complexity is dominated by hash table operations and recursive traversal [S1, unofficial]. The use of hash tables reduces efficiency compared to simple tree traversal due to lookup overhead [S1, unofficial].
*   **Memory:** Significantly reduces memory usage by eliminating duplicate node structures [S1, unofficial].
*   **Strengths:** Reduces memory footprint by eliminating duplicate node structures [S1, unofficial].
*   **Limitations:** Hash table overhead can impact performance [S1, unofficial]. Serialization order (Depth-First) was chosen arbitrarily without verified impact on rendering efficiency [S1, unofficial].

## Background
Introduced in a study titled "Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global" [S1, unofficial]. The method leverages the implicit position deduction of voxels in Octrees to identify and reuse similar nodes, converting the structure into a Directed Acyclic Octal Graph (DAOG) [S1, unofficial].

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
