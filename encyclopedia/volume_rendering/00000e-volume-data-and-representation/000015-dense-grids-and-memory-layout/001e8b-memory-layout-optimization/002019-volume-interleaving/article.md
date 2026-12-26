# Volume Interleaving

Also called: Bit Interleaving, Coordinate Bit Interleaving

## Overview
Volume Interleaving is a memory layout optimization technique that reduces cache misses in volume rendering by decomposing the volume into small blocks and interleaving the bits of the spatial coordinates [S1]. It differs from sibling methods like [Voxel Buffer Memory Layout and Loop Optimization](1598-voxel-buffer-memory-layout-and-loop-optimization.md) by focusing on bit-level permutation of addresses rather than loop restructuring, and from [Swizzling](21480-swizzling.md) by applying this permutation specifically to 3D voxel indices within fixed-size blocks rather than general 2D texture swizzling [G].

## How it works
**Inputs:** 3D voxel coordinates $(X, Y, Z)$ within a block; block size parameter $B=32$ [S1].
**Outputs:** A linear memory address $A$ corresponding to the interleaved layout [S1].
**Data Structures:**
- A 32-entry lookup table $T$ for interleaving the lower 5 bits [S1].
- Integer variables for $X, Y, Z$ and the resulting address $A$ [G].

**Steps:**
1. **Block Decomposition:** The volume is divided into cubic blocks of size $32 \times 32 \times 32$ samples [S1].
2. **Coordinate Extraction:** For a given voxel, extract its 3D coordinates $(X, Y, Z)$ [G].
3. **Bit Decomposition:** Split the coordinates into high bits and low bits [G]. The high bits are $X_{n \dots 5}, Y_{n \dots 5}, Z_{n \dots 5}$ and the low bits are $X_{4 \dots 0}, Y_{4 \dots 0}, Z_{4 \dots 0}$ [S1]. Let $n$ be the total number of bits required to address the coordinate dimension ($n \ge 5$ for a 32-wide block) [G].
4. **Low-Bit Interleaving:** Use the 32-entry lookup table $T$ and binary operators to interleave the five lower bits of $X, Y, Z$ [S1]. The table maps the 5-bit index formed by the low bits to the interleaved 5-bit sequence [G]. Specifically, the mapping transforms the triplet of 5-bit values into a single 15-bit interleaved sequence $Z_4 Y_4 X_4 \dots Z_0 Y_0 X_0$ [S1].
5. **Address Construction:** Construct the final linear address $A$ by concatenating the high bits and the interleaved low bits [G]. The formula is:
   $$ A = (Z_{n \dots 5} \ll 15) \mid (Y_{n \dots 5} \ll 15) \mid (X_{n \dots 5} \ll 15) \mid T[(X_{4 \dots 0}, Y_{4 \dots 0}, Z_{4 \dots 0})] $$
   where $\mid$ denotes bitwise OR and $\ll$ denotes bitwise left shift [G]. The high bits are grouped by dimension ($Z$, then $Y$, then $X$) and shifted to occupy the upper bits of the address, while the interleaved low bits occupy the lower 15 bits [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interleave_5bits(x5, y5, z5):
    """Interleaves the 5 lower bits of x, y, z into Z4Y4X4...Z0Y0X0 [G]."""
    x = x5 & 0x1F
    y = y5 & 0x1F
    z = z5 & 0x1F
    # Standard bit-interleaving for 5 bits using shifts and masks [G]
    x = (x | (x << 16)) & 0x000F000F
    x = (x | (x << 8))  & 0x0000FF00
    x = (x | (x << 4))  & 0x00000F0F
    x = (x | (x << 2))  & 0x00000033
    x = (x | (x << 1))  & 0x00000015
    y = (y | (y << 16)) & 0x000F000F
    y = (y | (y << 8))  & 0x0000FF00
    y = (y | (y << 4))  & 0x00000F0F
    y = (y | (y << 2))  & 0x00000033
    y = (y | (y << 1))  & 0x00000015
    z = (z | (z << 16)) & 0x000F000F
    z = (z | (z << 8))  & 0x0000FF00
    z = (z | (z << 4))  & 0x00000F0F
    z = (z | (z << 2))  & 0x00000033
    z = (z | (z << 1))  & 0x00000015
    return (z << 10) | (y << 5) | x

def volume_interleave_address(x, y, z):
    """Computes the linear memory address for voxel (x, y, z) in an interleaved layout [G]."""
    # Extract low 5 bits
    x_low = x & 0x1F
    y_low = y & 0x1F
    z_low = z & 0x1F
    
    # Extract high bits (bits 5 and above)
    x_high = x >> 5
    y_high = y >> 5
    z_high = z >> 5
    
    # Interleave low bits using the 32-entry table logic [S1]
    low_bits_interleaved = interleave_5bits(x_low, y_low, z_low)
    
    # Construct address: High bits grouped by dimension, then interleaved low bits
    address = (z_high << 15) | (y_high << 15) | (x_high << 15) | low_bits_interleaved
    
    return address
```

**Edge Cases:**
- **Precision:** The method relies on integer arithmetic. Ensure coordinates are within the block bounds [G].
- **Boundaries:** The method is defined per block. Coordinates outside the block must be mapped to the appropriate block first [G].
- **Degenerate Input:** If the block size is not a power of 2, the bit decomposition may not align with the table size [G].

## Subtopics

### [Parallel Reordering of Interleaved Voxel Bits](3361-parallel-reordering-of-interleaved-voxel-bits.md)
Reorders interleaved 4-bit groups to separate even and odd voxels.

### [Swizzling](21480-swizzling.md)
Rearranges linear memory address bits for cache performance.

## Operating characteristics
- **Time Complexity:** $O(1)$ per voxel address calculation, assuming constant-time table lookup and bitwise operations [G].
- **Memory Complexity:** $O(1)$ auxiliary memory for the 32-entry lookup table [S1].
- **Performance:** Reduces cache misses by improving spatial locality of voxel accesses [S1].
- **Strengths:** Effective for regular volume data with small block sizes [G].
- **Limitations:** Requires precomputed lookup tables and bitwise operations, which may be less portable or harder to optimize on some architectures compared to simple linear indexing [G].

## Background
The method was proposed to address cache misses in volume rendering by decomposing the volume into small blocks and interleaving coordinate bits [S1].

## Sources
[S1] A new object-order ray-casting algorithm, https://doi.org/10.5555/602099.602130, fetched 2026-10-26
