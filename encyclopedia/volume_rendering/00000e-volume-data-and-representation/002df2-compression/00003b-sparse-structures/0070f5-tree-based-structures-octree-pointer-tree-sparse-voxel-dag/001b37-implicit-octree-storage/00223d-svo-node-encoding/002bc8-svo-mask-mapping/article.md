# SVO Mask Mapping

## Overview
SVO Mask Mapping is a bit-mapping scheme for encoding the existence of 8 child voxels within a Sparse Voxel Octree (SVO) node, stored in a single `uint32_t` mask field [S1, unofficial]. It solves the problem of efficiently tracking which octants are occupied without storing explicit pointers for empty children, enabling compact tree traversal [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A `uint32_t` mask field from an SVO node [S1, unofficial].
- Output: Bitwise flags indicating child existence and leaf status for each of the 8 octants [S1, unofficial].

**Data Structures:**
The mask field packs metadata into a 32-bit integer [S1, unofficial]:
- Bits 24–31 (most significant): Valid mask (child existence) [S1, unofficial].
- Bits 16–23: Leaf mask (indicates if children are leaf nodes) [S1, unofficial].
- Bits 0–15: Unused / zero-padded [S1, unofficial].

**Layout:**
Within the 8-bit valid mask, the first 4 bits encode negative Y children, and the next 4 bits encode positive Y children [S1, unofficial]. For positive Y voxels viewed from the top down, the bit mapping is: (+X, +Z) maps to bit 0, (-X, +Z) maps to bit 1, (-X, -Z) maps to bit 2, and (+X, -Z) maps to bit 3 [S1, unofficial]. Negative Y voxels follow the identical pattern in bits 4–7 of the valid mask [S1, unofficial].

**Numbered Steps:**
1. Identify the target child voxel index $i$ ($i \in [0, 7]$), where $0 \le i \le 3$ are negative Y children and $4 \le i \le 7$ are positive Y children [G].
2. Determine the bit position for the valid mask: $b_{\text{valid}} = 24 + i$ [G].
3. Determine the bit position for the leaf mask: $b_{\text{leaf}} = 16 + i$ [G].
4. Extract the valid bit: `exists = (mask >> b_valid) & 1` [G].
5. Extract the leaf bit: `is_leaf = (mask >> b_leaf) & 1` [G].

**Formulas:**
- Child existence: $\text{exists} = \left\lfloor \frac{\text{mask}}{2^{24 + i}} \right\rfloor \bmod 2$ [G].
- Leaf status: $\text{is\_leaf} = \left\lfloor \frac{\text{mask}}{2^{16 + i}} \right\rfloor \bmod 2$ [G].
Where $\text{mask}$ is the 32-bit integer, $i$ is the child index ($0 \le i \le 7$), and $\lfloor \cdot \rfloor$ denotes integer division [G].

**Parameters:**
- Mask type: `uint32_t` [S1, unofficial].
- Bit positions: Fixed at $24 + i$ for the valid mask and $16 + i$ for the leaf mask [S1, unofficial].

**Edge Cases and Pitfalls:**
- If the valid mask is 0, no children exist [G].
- Bitwise operations are exact; no floating-point precision issues occur [G].
- The source code queries the mask during ray tracing traversal using helper functions [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_valid_mask(mask: int, child_index: int) -> int:
    """Check if a child voxel exists in the SVO node."""
    return (mask >> (24 + child_index)) & 1

def get_leaf_mask(mask: int, child_index: int) -> int:
    """Check if a child voxel is a leaf node."""
    return (mask >> (16 + child_index)) & 1

def is_child_present(mask: int, child_index: int) -> bool:
    return get_valid_mask(mask, child_index) == 1

def is_child_leaf(mask: int, child_index: int) -> bool:
    return get_leaf_mask(mask, child_index) == 1
```

## Subtopics

### 1-byte Child Existence Encoding
A technique to efficiently store point-cloud data using sparse voxel octrees, where a single byte encodes the existence of child nodes at the bottommost level [S2]. It optimizes storage by encoding recursively occupied nodes of the octree specially and exploits the non-uniform distribution of child nodes using an arithmetic coder [S2]. Introduced by Schnabel et al. in 2006 [S2]. The approach was also presented by Laine et al. for representing geometry and shading attributes [S2].

## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: 32 bits per node for the mask field [S1, unofficial].
- Strengths: Not given in the sources.
- Limitations: Not given in the sources.
- When to use: Not given in the sources.

## Background
The bit-mapping scheme is implemented in the SVO repository [S1, unofficial]. It is based on the implicit octree storage model where node metadata is packed into integers [G]. The concept of using a single byte for child existence was introduced by Schnabel et al. in 2006 for point-cloud storage [S2].

## Sources
[S1] Onlinerocker/SVO, https://github.com/Onlinerocker/SVO, fetched 2026-10-24 (unofficial)
[S2] Voxel Compression - GitHub Pages, https://eisenwave.github.io/voxel-compression-docs/introduction.html, fetched 2026-10-27
