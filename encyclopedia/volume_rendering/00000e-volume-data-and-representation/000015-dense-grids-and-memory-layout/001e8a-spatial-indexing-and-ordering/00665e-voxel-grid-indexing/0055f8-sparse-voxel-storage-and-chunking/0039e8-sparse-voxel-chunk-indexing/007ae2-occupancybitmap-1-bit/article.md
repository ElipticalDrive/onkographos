# OccupancyBitmap (1-bit)

Also called: 1-bit occupancy mask, Early-skip optimisation, Per-voxel occupancy bit mask, Sparse3DCache mask, UVW atlas occupancy

## Overview
The 1-bit OccupancyBitmap is a compact spatial indexing structure used in sparse voxel rendering to determine if a specific voxel coordinate contains data [S1, unofficial]. It solves the problem of efficiently skipping empty space during raymarching by providing an $O(1)$ check that avoids fetching the heavier, multi-byte main-atlas texture for empty voxels [S1, unofficial]. It provides direct coordinate addressing with memory costs near sparse hash tables, avoiding hierarchical traversal or indirection [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D texture representing the occupancy status of a 3D voxel grid [S1, unofficial].
*   **Output:** A boolean indicating whether the voxel at a given 2D atlas coordinate is populated [S1, unofficial].

**Data Structures:**
The structure is a 2D texture with the following properties [S1, unofficial]:
*   **Format:** `R8UI` (8-bit unsigned integer, red channel only) [S1, unofficial].
*   **Dimensions:** If the voxel atlas has width `atlasW` and height `atlasH`, the occupancy bitmap dimensions are `atlasW/8` by `atlasH` [S1, unofficial].
*   **Layout:** 8 voxels are packed into a single byte along the X-axis to improve cache locality [S1, unofficial].
    *   A texel at `(tx, ty)` in the bitmap corresponds to voxel X-coordinates `[8*tx, 8*tx + 7]` at atlas Y-coordinate `ty` [S1, unofficial].
    *   Bit `n` (where $n \in [0, 7]$) of the texel at `(tx, ty)` corresponds to the voxel at atlas coordinate `(8*tx + n, ty)` [S1, unofficial].

**Algorithm:**
To check if a voxel at atlas coordinate `atlas_xy` (a 2D integer vector) is occupied:

1.  Calculate the texel coordinate in the occupancy bitmap:
    $$ tx = atlas\_xy.x \gg 3 $$
    $$ ty = atlas\_xy.y $$
2.  Fetch the texel value `byte_v` from the `R8UI` occupancy texture at `(tx, ty)` [S1, unofficial].
3.  Extract the specific bit corresponding to the voxel's X-position within the byte:
    $$ bit\_index = atlas\_xy.x \ \& \ 7 $$
    $$ occupied = (byte\_v \gg bit\_index) \ \& \ 1 $$
4.  Return `true` if `occupied` is non-zero; otherwise `false` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_occupied(atlas_xy: tuple[int, int], occupancy_texture: list[list[int]]) -> bool:
    """Check if a voxel at atlas_xy is populated using the 1-bit occupancy bitmap.
    occupancy_texture is a 2D list of uint8 values (R8UI format)."""
    # 1. Calculate texel coordinate
    tx = atlas_xy[0] >> 3
    ty = atlas_xy[1]
    
    # 2. Fetch the byte from the texture
    byte_v = occupancy_texture[ty][tx]
    
    # 3. Extract the specific bit
    bit_index = atlas_xy[0] & 7
    occupied = (byte_v >> bit_index) & 1
    
    # 4. Return result
    return occupied != 0
```

**Parameters and Typical Values:**
*   **Storage Efficiency:** The 1-bit mask uses 24× less memory than a 3-byte-per-voxel representation and 32× less than an RGBA8 representation [S1, unofficial].
*   **Example:** For a $4096^2$ atlas representing $256^3$ voxels, the memory usage is 2 MB, which is 32× smaller than an RGBA8 summary atlas [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The atlas width `atlasW` must be divisible by 8 for the simple shift-based indexing to work without padding logic [G].
*   **Precision:** The method relies on integer arithmetic. Floating-point coordinate conversions must be handled carefully before indexing to avoid off-by-one errors due to rounding [G].

## Subtopics

### [OccupancyBitmap (2-bit)](24558-occupancybitmap-2-bit.md)
An extension that uses 2 bits per voxel to store both occupancy status and a per-frame 'ray-touched' bit, enabling demand-driven sparse voxel streaming. Unlike frustum culling, it is omnidirectional and VR-correct because it relies on actual ray intersection data rather than geometric assumptions.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** $O(1)$ for both construction and query. The query involves a single texture fetch, a bitwise shift, and a bitwise AND [S1, unofficial].
*   **Memory:** Proportional to the 2D atlas dimensions: $\frac{atlasW}{8} \times atlasH$ bytes [S1, unofficial].

**Measured Performance:**
*   **Bandwidth:** Reduces data fetched per voxel during occupancy checks by 24× compared to fetching the main atlas [S1, unofficial].
*   **Speed:** On bandwidth-bound shaders (typical for raymarching), this results in a 10–20× speedup for scans through empty space [S1, unofficial].
*   **Cache Locality:** 24× more voxels fit in L1/L2 GPU cache compared to 3-byte-per-voxel storage, significantly improving hit rates for sequential scans [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Provides $O(1)$ addressing for any coordinate while maintaining memory costs near sparse hash tables (e.g., 4.6 MB for a dense 1-bit mask + sparse RGB at 5% population vs 4.0 MB for an all-sparse hash table) [S1, unofficial].
*   **Limitations:** It is a dense bitmap over the bounding box. It does not store *which* data is present, only *that* something is present [S1, unofficial].

**When to Use:**
*   Use when raymarching through sparse volumes where most rays traverse empty space, particularly at ~5% surface occupancy [S1, unofficial].
*   Use when $O(1)$ coordinate lookup is required without the overhead of hash table collisions or tree traversal [G].
*   Do not use if the volume is dense, as the overhead of the bitmap is unnecessary, or if the bounding box is too large relative to the data density, making the bitmap itself a memory bottleneck [G].

## Background
The 1-bit OccupancyBitmap is part of the UVW atlas encoding scheme described in the Lyra project documentation [S1, unofficial]. It was introduced as a companion texture to sparse voxel storage to optimize raymarching performance by allowing shaders to skip multi-byte main-atlas reads for empty voxels [S1, unofficial]. The implementation is shipped as the `OccupancyBitmap` class in the `pipeline/uvw_atlas.py` module, doctested and verified in the project's self-test suite [S1, unofficial].

## Sources
[S1] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)
