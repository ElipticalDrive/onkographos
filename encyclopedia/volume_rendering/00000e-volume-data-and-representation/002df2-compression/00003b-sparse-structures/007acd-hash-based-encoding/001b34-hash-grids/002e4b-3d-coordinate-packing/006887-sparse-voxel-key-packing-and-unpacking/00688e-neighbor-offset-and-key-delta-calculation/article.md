# Neighbor Offset and Key Delta Calculation

## Overview
This method generates constant additive deltas that allow finding the packed keys of neighboring voxels by simple integer addition to a current voxel's packed key [S1, unofficial]. It enables efficient neighborhood queries on sparse voxel clouds by avoiding expensive tree traversals or dense grid lookups [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Connectivity type (integer: 6, 18, or 26) [S1, unofficial].
*   **Output:** A list of integer key deltas corresponding to valid neighbor offsets [S1, unofficial].

**Data Structures:**
*   The packed key is a 64-bit integer [S1, unofficial].
*   Coordinates are packed into 21-bit fields per axis, leaving 1 bit unused [S1, parent, unofficial].
*   Let `_X_SHIFT`, `_Y_SHIFT`, and `_Z_SHIFT` be the bit shifts for the X, Y, and Z axes respectively [G].
*   Typically, if Z is the least significant, `_Z_SHIFT = 0`, `_Y_SHIFT = 21`, and `_X_SHIFT = 42` [G].

**Steps:**
1.  Generate all 27 combinations of $dx, dy, dz \in \{-1, 0, 1\}$ [S1, unofficial].
2.  Exclude $(0, 0, 0)$ [S1, unofficial].
3.  Calculate the L1 norm for each offset: $L1 = |dx| + |dy| + |dz|$ [S1, unofficial].
4.  For connectivity 6, keep offsets where $L1 == 1$ [S1, unofficial].
5.  For connectivity 18, keep offsets where $L1 \le 2$ [S1, unofficial].
6.  For connectivity 26, keep all offsets [S1, unofficial].
7.  Convert offsets to key deltas [S1, unofficial].

**Formula:**
The key delta $\Delta$ for an offset $(dx, dy, dz)$ is calculated as:
$$ \Delta = (dx \ll \_X\_SHIFT) + (dy \ll \_Y\_SHIFT) + dz $$
Addition is used instead of bitwise OR because offsets are signed and the packing guarantees no carry between fields [S1, unofficial].

**Parameters:**
*   **connectivity:** Integer, 6, 18, or 26 [S1, unofficial]. Defines the neighborhood structure [S1, unofficial]. 6 is face-connected, 18 adds edge-connected, 26 adds corner-connected [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_neighbor_deltas(connectivity: int):
    """
    Calculate key deltas for neighbor lookup.
    
    Args:
        connectivity: 6, 18, or 26.
        
    Returns:
        List of integer deltas.
    """
    _Z_SHIFT = 0
    _Y_SHIFT = 21
    _X_SHIFT = 42
    
    deltas = []
    
    # Step 1 & 2: Generate all non-zero offsets in {-1, 0, 1}^3
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                
                # Step 3: Calculate L1 norm
                l1 = abs(dx) + abs(dy) + abs(dz)
                
                # Step 4-6: Filter by connectivity
                if connectivity == 6 and l1 != 1:
                    continue
                if connectivity == 18 and l1 > 2:
                    continue
                # connectivity == 26 keeps all non-zero offsets
                
                # Step 7: Convert to key delta
                delta = (dx << _X_SHIFT) + (dy << _Y_SHIFT) + dz
                deltas.append(delta)
    
    return deltas
```

**Edge Cases and Pitfalls:**
*   **Precision:** The method relies on the fact that adding the delta to the packed key does not cause unintended carries between the 21-bit fields [G]. Since offsets are only -1, 0, or 1, and the fields are separated by 21 bits, this holds true for standard 64-bit integers [G].
*   **Boundaries:** This method calculates relative deltas and does not handle boundary checks [G]. Boundary checks must be performed after unpacking the neighbor key or by validating the resulting key against the valid range [G].
*   **Signedness:** Ensure the language/runtime handles bitwise shifts on negative integers correctly [G]. In Python, shifts on negative integers behave as expected for two's complement logic in this context because the result is added to the key [G].

## Subtopics

### [Sparse Voxel Adjacency via Packed Keys](23017-sparse-voxel-adjacency-via-packed-keys.md)
Constructs the undirected adjacency graph of a sparse voxel cloud by leveraging packed integer keys and constant additive deltas, thereby avoiding the overhead of KD-trees or dense neighbor block lookups.

## Operating characteristics
*   **Time Complexity:** $O(1)$ to generate the deltas due to the constant number of offsets [G]. Neighbor lookup scales with the number of voxels $N$ using a hash set or sorted array [G].
*   **Memory Complexity:** $O(1)$ for storing the delta table, which holds at most 26 integers [G].
*   **Strengths:** Extremely fast neighbor lookup with no tree traversal overhead and simple implementation [G].
*   **Limitations:** Requires voxel keys to be sorted or stored in a hash set for efficient lookup, and does not inherently handle boundary conditions [G].
*   **When to use:** When constructing adjacency graphs or performing neighborhood operations on sparse voxel data where the voxel cloud is not dense [G].
*   **When not to use:** For dense grids where direct array indexing is faster, or when boundary handling requires explicit geometric checks [G].

## Background
This method is part of the `sparsecubes` library ecosystem, specifically within the `sparsecubes._keys` module, which provides shared packed-key machinery for sparse set-algebra and measurement primitives [S1, unofficial]. It enables efficient neighbor lookups by leveraging the linearized nature of packed voxel keys [G].

## Sources
[S1] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
