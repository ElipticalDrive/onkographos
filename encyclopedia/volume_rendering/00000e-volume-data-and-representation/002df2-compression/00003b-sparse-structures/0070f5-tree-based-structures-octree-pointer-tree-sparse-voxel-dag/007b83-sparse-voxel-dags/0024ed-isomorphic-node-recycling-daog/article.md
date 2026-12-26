# Isomorphic Node Recycling (DAOG)

Also called: Reciclaje de nodos isomorfos

## Overview
Isomorphic Node Recycling is a compression method that converts a sparse octree into a Directed Acyclic Octal Graph (DAOG) by reusing structurally identical nodes [S1, unofficial]. It differs from standard octrees by merging identical subtrees into single instances, reducing memory usage through structural redundancy elimination rather than relying solely on sparsity [S1, unofficial]. This builds on [Sparse Voxel DAGs](2791-sparse-voxel-dags.md) by implementing the DAG property via hash-based structural comparison [S1, unofficial].

## How it works
**Inputs:** A voxel $v$, a current node $n$, a bitstream $b$ encoding the spatial position, a depth counter $d$, and a hash table $ht$ mapping structural hashes to unique node instances [S1, unofficial].
**Outputs:** The resulting node (either a new unique node or a reference to an existing isomorphic one) and the updated hash table [S1, unofficial].

**Data Structures:**
1.  **Node:** Represents a voxel or an internal node [S1, unofficial].
    *   `children`: Array of 8 pointers to child nodes in the in-memory representation, or `int32_t` indices into a contiguous vector in the serialized representation [S1, unofficial].
    *   `leafs`: 64-bit integer containing packed leaf data (e.g., color, opacity, or existence flags) [S1, unofficial].
2.  **Hash Table:** Maps a computed structural hash to a unique node instance to detect isomorphism [S1, unofficial].

**Algorithm Steps:**
1.  **Internal Node ($d > 0$):**
    a.  Extract 3 bits from the bitstream $b$ corresponding to the current depth level to determine the octant [S1, unofficial].
    b.  Retrieve the child node $c$ from the current node $n$ [S1, unofficial].
    c.  **Reuse Check:** If $c$ exists and its structural hash is in the hash table, replace $c$ with the unique instance found in the hash table [S1, unofficial].
    d.  **Create New:** If $c$ does not exist, create a new empty node [S1, unofficial].
    e.  **Recurse:** Recursively process the child with depth $d+1$ (the source specifies incrementing depth, which is retained for implementation fidelity) [S1, unofficial].
    f.  Return the updated node with the new child and the updated hash table [S1, unofficial].
2.  **Leaf Level ($d = 0$):**
    a.  Create a new node $n'$ containing the voxel data $v$ [S1, unofficial].
    b.  **Reuse Check:** If $n'$ is in the hash table, replace $n'$ with the found instance [S1, unofficial].
    c.  **Insert:** Otherwise, insert $n'$ into the hash table [S1, unofficial].
    d.  Return $n'$ and the updated hash table [S1, unofficial].

**Hash Function (Structure-Dependent):**
To ensure isomorphic nodes map to the same hash bucket, a recursive hash function is used [S1, unofficial]:
1.  Initialize $k = 0$.
2.  If the node is not a voxel (internal):
    a.  For each child $c$ in the node's children:
        i.  Compute the recursive hash of $c$.
        ii. XOR the result into $k$: $k \leftarrow k \oplus \text{recursive}(c)$ [S1, unofficial].
        iii. Apply uniform distribution: $k \leftarrow (a \cdot k + b) \pmod p$ [S1, unofficial].
    b.  Return $(a \cdot k + b) \pmod p$ [S1, unofficial].
3.  If the node is a voxel:
    a.  Set $k$ to the node's information (e.g., packed leaf data) [S1, unofficial].
    b.  Return $(a \cdot k + b) \pmod p$ [S1, unofficial].

**Optimizations:**
1.  **Memoization:** An external hash table stores computed hashes to avoid redundant recursive calculations [S1, unofficial]. If a node's memory address is registered, the stored value is returned; otherwise, the calculation is performed and stored [S1, unofficial]. When a node's structure is modified, its entry is removed from the external table [S1, unofficial].
2.  **Uniform Distribution:** A secondary hash function distributes nodes uniformly into buckets [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Node:
    def __init__(self, leafs=None):
        self.children = [None] * 8
        self.leafs = leafs  # 64-bit packed data or None for internal nodes

def compute_hash(n, memo=None):
    """Recursive structure-dependent hash with uniform distribution optimization [S1, unofficial]."""
    if memo is None:
        memo = {}
    if id(n) in memo:
        return memo[id(n)]
    k = 0
    if n.leafs is not None:
        k = n.leafs
    else:
        for c in n.children:
            if c is not None:
                k = k ^ compute_hash(c, memo)
                # Uniform distribution step from source [S1, unofficial]
                k = (HASH_A * k + HASH_B) % HASH_P
    k = (HASH_A * k + HASH_B) % HASH_P
    memo[id(n)] = k
    return k

def insert_voxel(v, n, bitstream, d, ht, bit_offset=0):
    """Insert a voxel into the DAOG, reusing isomorphic nodes [S1, unofficial]."""
    if d > 0:
        # Extract 3 bits for the current depth level [S1, unofficial]
        child_idx = (bitstream >> bit_offset) & 7
        c = n.children[child_idx]
        if c is not None:
            h = compute_hash(c)
            if h in ht:
                c = ht[h]
        else:
            c = Node()
        # Recurse with depth increment as specified in source [S1, unofficial]
        c, ht = insert_voxel(v, c, bitstream, d + 1, ht, bit_offset + 3)
        n.children[child_idx] = c
        return n, ht
    else:
        n_prime = Node(leafs=v)
        h = compute_hash(n_prime)
        if h in ht:
            n_prime = ht[h]
        else:
            ht[h] = n_prime
        return n_prime, ht

# Constants for uniform distribution hash (values not given in the sources)
HASH_A = 1103515245
HASH_B = 12345
HASH_P = 2**31
```

**Edge Cases and Pitfalls:**
*   **Depth Logic:** The source text specifies incrementing depth ($d+1$) during recursion, which is atypical for octree traversal (usually $d-1$) [S1, unofficial].
*   **Hash Collisions:** The uniform distribution optimization is applied to distribute nodes uniformly into buckets [S1, unofficial].
*   **Memoization Invalidation:** When a node's structure is modified, its entry must be removed from the memoization table to prevent stale hash returns [S1, unofficial].

## Subtopics

### Octree Serialization for GPU
A method to convert the DAOG into a contiguous memory buffer for GPU transmission [S1, unofficial]. It eliminates gaps by aggregating nodes into a vector, replacing pointers with indices, and serializing via Depth-First traversal [S1, unofficial]. The first entry is always the root [S1, unofficial].
**Layout:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct Node {
    int32_t children[8]; // Indices into the vector
    int64_t leafs;       // Packed leaf data
};
```
**Parameters:** `children` is an array of 8 `int32_t` indices; `leafs` is a 64-bit integer [S1, unofficial].

### Structure-Dependent Hash Function
A specific hash implementation that computes a value based on the recursive structure of a node's children to identify isomorphism [S1, unofficial]. It XORs the hashes of all children for internal nodes and returns leaf info for voxels [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the hash computation and table lookup [S1, unofficial].
*   **Memory Complexity:** Reduces memory usage by sharing identical subtrees [S1, unofficial].
*   **Limitations:** The use of the hash table reduces the algorithm's efficiency, which is why optimizations were applied [S1, unofficial].
*   **When to Use:** When the voxel data contains significant structural repetition and memory bandwidth is a constraint [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
The method originates from the thesis "Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global" [S1, unofficial]. The algorithms and figures within the work are marked as the author's own elaboration [S1, unofficial]. It was developed to improve compression efficiency for global illumination calculations by leveraging structural similarities in sparse voxel octrees [S1, unofficial].

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
