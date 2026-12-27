# Edge Bisection Refinement Indexing

Also called: Indexing for edge bisection hierarchy

## Overview
Edge Bisection Refinement Indexing is a method to index grids used for edge bisection refinement, which have size $(2^{n_1} + 1) \times \dots \times (2^{n_d} + 1)$, by handling rectangular shapes, non-power-of-two resolutions, and specific refinement orders [S1, unofficial]. It solves the problem of efficiently traversing hierarchical out-of-core data structures where the grid resolution is non-power-of-two and the refinement order differs from standard binary tree subdivision [S1, unofficial]. It sets itself apart from standard Z-order indexing by incorporating specific bit remapping tables and handling lower-dimensional boundary grids to align the linear index with the vertex insertion order of edge bisection [S1, unofficial].

## How it works
**Inputs:** Grid dimension $d$, refinement levels $n_1, \dots, n_d$ for each axis, and coordinate indices $(i_1, \dots, i_d)$ of the vertex to be indexed [S1, unofficial].
**Outputs:** A single integer representing the global index in the linearized storage layout [S1, unofficial].
**Data Structures:** Precomputed bit remapping tables that map input bit tuples to output bit tuples for 2D and 3D cases [S1, unofficial]. An offset table of size $\sum_{i=0}^d \binom{d}{i}$ elements storing cumulative offsets for lower-dimensional sub-grids [S1, unofficial].

**Algorithm Steps:**
1. Determine the minimum refinement level $n = \min(n_1, \dots, n_d)$ [S1, unofficial].
2. For each coordinate index $i_j$, compute the number of leading bits $m_j = n - n_j$ [S1, unofficial].
3. Extract the leading bits (bits at positions $n_j$ and above) and the fine bits (bits $0$ to $n_j-1$) from each coordinate index [S1, unofficial].
4. If all coordinate indices have a leading bit of $0$, compute the index in the usual way from the $d$ indices $(i_1, \dots, i_d)$ after applying the edge bisection bit remapping [S1, unofficial].
5. If one or more indices have a leading bit of $1$, compute a lower-dimensional grid index using only the indices with leading bit $0$ [S1, unofficial].
6. Retrieve the precomputed offset for the corresponding lower-dimensional sub-grid from the Offset Table and add it to the local index [S1, unofficial].
7. Store the data layout by placing the main grid of size $(2^{n_1}) \times \dots \times (2^{n_d})$ first, followed by $d$ grids of dimension $d-1$, $\binom{d}{2}$ grids of dimension $d-2$, and so on [S1, unofficial].

**Bit Remapping Tables:**
*2D Edge Bisection Remapping:*
| Input Bits | Output Bits |
| :---: | :---: |
| 0 0 | 0 0 |
| 1 1 | 1 0 |
| 0 1 | 0 1 |
| 1 0 | 1 1 |

*3D Edge Bisection Remapping:*
| Input Bits | Output Bits |
| :---: | :---: |
| 0 0 0 | 0 0 0 |
| 1 1 1 | 1 0 0 |
| 0 1 1 | 0 1 0 |
| 1 0 1 | 1 1 0 |
| 1 1 0 | 0 0 1 |
| 1 0 0 | 1 0 1 |
| 0 1 0 | 0 1 1 |
| 0 0 1 | 1 1 1 |

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def edge_bisection_index(coords, n_levels):
    d = len(n_levels)
    n_min = min(n_levels)
    
    # Split each coordinate into leading bits (above n_j) and fine bits (below n_j)
    leading_bits = []
    fine_bits = []
    for c, n_j in zip(coords, n_levels):
        fine_bits.append(c & ((1 << n_j) - 1))
        leading_bits.append(c >> n_j)
        
    if all(b == 0 for b in leading_bits):
        # Case A: All inside main grid
        return _interleave_with_remapping(fine_bits, n_min, d)
    else:
        # Case B: Boundary grid
        active_dims = [j for j in range(d) if leading_bits[j] == 0]
        active_fine_bits = [fine_bits[j] for j in active_dims]
        local_idx = _interleave_with_remapping(active_fine_bits, n_min, len(active_dims))
        # [G] The exact offset calculation is not provided in the sources; 
        # it is precomputed and stored in a table of size sum(binom(d, i) for i in range(d+1)).
        offset = 0 
        return local_idx + offset

def _interleave_with_remapping(bits_list, max_level, d):
    result = 0
    # Interleave from most significant bit down to 0 to place leading bits first
    for k in range(max_level - 1, -1, -1):
        input_bits = [(b >> k) & 1 for b in bits_list]
        output_bits = remap_bits(input_bits, d)
        for j in range(d):
            result |= (output_bits[j] << (k * d + j))
    return result

def remap_bits(bits, d):
    if d == 2:
        table = {(0,0):(0,0), (1,1):(1,0), (0,1):(0,1), (1,0):(1,1)}
    elif d == 3:
        table = {(0,0,0):(0,0,0), (1,1,1):(1,0,0), (0,1,1):(0,1,0), (1,0,1):(1,1,0), 
                 (1,1,0):(0,0,1), (1,0,0):(1,0,1), (0,1,0):(0,1,1), (0,0,1):(1,1,1)}
    else:
        return bits
    return table[tuple(bits)]
```

**Edge Cases and Pitfalls:**
*   **3D Alignment Limitation:** In 3D, this simple index remapping only partially aligns the hierarchy because edge bisection does not exactly double the number of vertices at each step (sequence: 1->2->5->8) compared to a binary tree (1->2->4->8) [S1, unofficial]. Consequently, a fully aligned binary hierarchy is impossible with this simple approach [S1, unofficial].
*   **Rectangular Grids:** The method handles rectangular grids by using the minimum refinement level $n$ to determine leading bits, ensuring coarse levels are shared across dimensions [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Index computation requires $O(d \cdot n)$ bit operations, where $n$ is the maximum refinement level [G].
*   **Memory Complexity:** Requires storage for the Offset Table of size $\sum_{i=0}^d \binom{d}{i}$ and constant-size Bit Remapping Tables [S1, unofficial].
*   **Strengths:** Efficiently handles non-power-of-two resolutions and rectangular grids inherent to edge bisection while aligning the linear index closely with the vertex insertion order of the refinement process [S1, unofficial].
*   **Limitations:** In 3D, the hierarchy alignment is not perfect due to the non-doubling vertex count in edge bisection, and boundary handling requires precomputed offset tables [S1, unofficial].

## Background
This method is described in the context of multi-resolution indexing for hierarchical out-of-core traversal of rectilinear grids [S1, unofficial]. It addresses the specific requirements of edge bisection refinement, a technique used in finite element methods and adaptive mesh refinement [S1, unofficial]. The approach generalizes the Z-order curve to accommodate the geometric and topological properties of edge-bisected meshes [S1, unofficial].

## Sources
[S1] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://www.semanticscholar.org/paper/2a1faf7a6c05fc6a1059bfba086691226eae7757, fetched 2026-10-26 (unofficial)
