# Cubic Addressing Scheme

Also called: Sub-cube addressing

## Overview
The Cubic Addressing Scheme is a memory layout optimization for dense volume grids that groups voxels into $s^3$ sub-cubes to align with SDRAM row access patterns [S1]. It solves the problem of cache thrashing during ray casting by ensuring that the eight voxels required for a single trilinear interpolation are often stored contiguously or in the same cache line, reducing memory latency [S1]. Unlike traditional linear addressing where every eighth voxel along an axis may trigger a cache miss, cubic addressing achieves an 87.5% cache hit ratio for rays aligned with the principal axes by refreshing the cache only once per sub-cube traversal [S1].

## How it works
**Inputs:**
- Voxel coordinates $(V_x, V_y, V_z)$ within a volume dataset [S1].
- Sub-cube size $s$ (typically 8) [S1].
- Dataset dimensions $(D_x, D_y, D_z)$ [S1].

**Outputs:**
- A memory address $A$ pointing to the location of the voxel in the physical memory bank [S1].

**Data Structures:**
The memory is organized into parallel modules (e.g., 8 modules) [S1]. The address $A$ is composed of two parts:
- **Sub-cube Address ($A_C$):** Identifies the $s^3$ block containing the voxel [S1].
- **Voxel Address ($A_V$):** Identifies the specific voxel within that sub-cube [S1].

**Steps:**
1. **Calculate Sub-cube Index:** Divide the voxel coordinates by the sub-cube size $s$ using integer division to determine the coordinates of the sub-cube [S1].
   $$ C_x = \lfloor V_x / s \rfloor, \quad C_y = \lfloor V_y / s \rfloor, \quad C_z = \lfloor V_z / s \rfloor $$
2. **Calculate Intra-sub-cube Offset:** Compute the modulus of the voxel coordinates by $s$ to find the position within the sub-cube [S1].
   $$ O_x = V_x \pmod s, \quad O_y = V_y \pmod s, \quad O_z = V_z \pmod s $$
3. **Compute Final Address:** Combine the sub-cube address and the voxel offset to form the cubic address $A$ [S1].

**Parameters:**
- $s$: The side length of the sub-cube. Typical value: 8 [S1].
- Cache Size: Often sized to hold exactly one sub-cube (e.g., $8^3 = 512$ voxels) to maximize hit rates for axis-aligned rays [S1].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** When a ray crosses from one sub-cube to the next, the cache must be refreshed [S1].
- **Precision:** Integer division and modulus operations must be performed correctly to avoid misalignment between the logical grid and physical memory banks [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cubic_address(Vx, Vy, Vz, s):
    """
    Calculate the memory address components for a voxel using cubic addressing.
    
    Args:
        Vx, Vy, Vz (int): Voxel coordinates.
        s (int): Sub-cube size (e.g., 8).
        
    Returns:
        tuple: (Ac, Av) where Ac is the sub-cube address tuple and Av is the voxel offset tuple.
    """
    # Step 1: Calculate sub-cube index
    Cx = Vx // s
    Cy = Vy // s
    Cz = Vz // s
    
    # Step 2: Calculate intra-sub-cube offset
    Ox = Vx % s
    Oy = Vy % s
    Oz = Vz % s
    
    # Step 3: Combine into final address components
    # The exact bit-interleaving or packing logic for Ac and Av 
    # depends on the specific hardware implementation (e.g., 8 parallel memories).
    return (Cx, Cy, Cz), (Ox, Oy, Oz)
```

## Subtopics

### [Parallel Memory Access with Cubic Addressing](7777-parallel-memory-access-with-cubic-addressing.md)
Parallel Memory Access with Cubic Addressing is a hardware memory layout and access strategy that accelerates trilinear interpolation in volume rendering by retrieving the eight required sample voxels in a single memory cycle. It differs from standard interleaved memory layouts by grouping voxels into contiguous $s^3$ sub-cubes distributed across eight parallel memory modules, which increases memory usage by approximately eightfold but enables single-cycle retrieval of interpolation neighborhoods.

## Operating characteristics
- **Cache Performance:** For rays aligned with the x, y, or z axes, the cache hit-to-miss ratio is 87.5% compared to traditional memory addressing, because every eighth voxel requires a cache refresh [S1].
- **Limitations:** Rays parallel to the z-axis may experience a 100% miss rate if the cache is refreshed for every trilinear neighborhood read, as the required voxels span multiple sub-cubes [S1].
- **Hardware Dependency:** Performance depends on the ability to group voxels into rows that fit the SDRAM row buffer [S1].
- **Memory Usage:** Not given in the sources.

## Background
The Cubic Addressing Scheme was introduced in the context of interactive ray casting architectures [S1]. It builds upon earlier work in parallel volume rendering where sub-cube addressing was used to improve memory access patterns [S1]. The scheme is designed to exploit the row-buffer locality of SDRAM, where activating a row allows sequential access to multiple words with minimal latency [S1].

## Sources
[S1] A low-cost memory architecture for PCI-based interactive ray casting, https://doi.org/10.1145/311534.311566, fetched 2026-10-27
[S2] Voxel rendering improvements, https://github.com/Doodle-Studios/limonite-client/issues/1, fetched 2026-10-26 (unofficial)
