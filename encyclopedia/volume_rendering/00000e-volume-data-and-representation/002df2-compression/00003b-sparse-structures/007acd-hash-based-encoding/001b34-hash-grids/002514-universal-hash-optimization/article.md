# Universal Hash Optimization

Also called: Universal Hash Function for Hash Grids

## Overview
Universal Hash Optimization reduces hash collisions in sparse voxel octrees by distributing nodes uniformly across hash table buckets, which decreases the number of equality checks required during searches [S1, unofficial]. It replaces the parent method's standard multiplicative hash with a universal hash function that maps node data to bucket indices [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A node $n$ in the sparse voxel octree [S1, unofficial].
- Output: A hash value $h$ representing the bucket index [S1, unofficial].

**Data Structures:**
- The hash table has $m$ buckets [S1, unofficial].
- Parameters $a, b$ are integers in $\{0, \dots, p-1\}$ [S1, unofficial].
- $p$ is a prime number [S1, unofficial].
- $info(n)$ returns the voxel information if $n$ is a leaf [S1, unofficial].

**Parameters:**
- $p$: A prime number [S1, unofficial].
- $m$: The number of buckets in the hash table [S1, unofficial].
- $a, b$: Integers such that $a, b \in \{0, \dots, p-1\}$ [S1, unofficial].

**Steps:**
1. Initialize accumulator $k \leftarrow 0$ [S1, unofficial].
2. If $n$ is not a voxel (internal node):
   a. For each child $c$ of $n$:
      i. Compute the recursive hash of $c$.
      ii. Update $k \leftarrow k \oplus \text{recursive hash of } c$.
      iii. Apply universal hash transformation: $k \leftarrow (a \cdot k + b) \pmod p$.
   b. After processing all children, apply the final transformation: $k \leftarrow (a \cdot k + b) \pmod p$ [S1, unofficial].
3. If $n$ is a voxel (leaf node):
   a. Set $k \leftarrow info(n)$ [S1, unofficial].
   b. Apply the final transformation: $k \leftarrow (a \cdot k + b) \pmod p$ [S1, unofficial].
4. Return the final hash: $h = ((a \cdot k + b) \pmod p) \pmod m$ [S1, unofficial].

**Formula:**
The universal hash function is defined as:
$$ H_{ab}(k) = ((a \cdot k + b) \pmod p) \pmod m $$
where $p$ is a prime, $m$ is the number of buckets, and $a, b$ are integers in $\{0, \dots, p-1\}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def universal_hash_optimization(n, a, b, p, m):
    k = 0
    if not n.is_leaf:
        for c in n.children:
            child_hash = universal_hash_optimization(c, a, b, p, m)
            k = k ^ child_hash
            k = (a * k + b) % p
        k = (a * k + b) % p
    else:
        k = n.data
        k = (a * k + b) % p
    return ((a * k + b) % p) % m
```

**Edge Cases and Pitfalls:**
Precision and boundary conditions for parameter selection are not given in the sources [S1, unofficial].

## Subtopics

### [Memoization for Hash Lookup](5295-memoization-for-hash-lookup.md)
Memoization for Hash Lookup caches computed node hashes in an external hash table keyed by memory address to avoid redundant recursive computation during searches. It complements Universal Hash Optimization by reducing traversal overhead while maintaining uniform node distribution across buckets.

## Operating characteristics
- Time complexity: Not given in the sources [S1, unofficial].
- Memory complexity: Not given in the sources [S1, unofficial].
- Measured performance: Not given in the sources [S1, unofficial].
- Strengths: Reduces hash collisions and speeds up searches by decreasing equality checks [S1, unofficial].
- Limitations: Recursive computation without memoization can be costly [S1, unofficial].
- When to use: Not given in the sources [S1, unofficial].
- When not to use: Not given in the sources [S1, unofficial].

## Background
Universal Hash Optimization was introduced to address hash collisions in sparse voxel octrees during serialization for GPU data transfer [S1, unofficial]. It is based on the concept of universal hash functions, where the probability of collision between two distinct non-isomorphic nodes is kept below the table size [S1, unofficial]. The implementation uses an affine transformation adapted to the octree structure [S1, unofficial].

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
