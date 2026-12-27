# Direction-dependent Morton Order Sorting

Also called: Direction-Dependent Morton Sorting, MortonSorter, Ray sign bit sorting, Sparse Voxel Rasterization Sorting

## Overview
This method sorts sparse voxels into a near-to-far order per image tile to ensure correct alpha blending during rasterization [S1]. It replaces the primitive z-depth used in Gaussian Splatting with a direction-dependent Morton order, ensuring rendering order correctness for all ray directions by duplicating voxels for each ray sign bit pattern they cover [S1]. Unlike 3DGS, which relies on z-depth, this approach uses precomputed Morton codes remapped by ray direction signs to guarantee topological correctness across the viewing sphere [S1].

## How it works
**Inputs:**
- `positions`: Array of voxel coordinates (Float32, interleaved x,y,z).
- `cameraPosition`: Camera origin $[x, y, z]$.
- `cameraTarget`: Camera look-at point $[x, y, z]$.
- `octlevels`: Optional array of Octree levels per voxel (Uint8).
- `octpaths`: Optional array of Octree paths per voxel (Uint32). If absent, bounding box normalization is used [S2, unofficial].
- `tileSize`: Width/height of image tiles in pixels (e.g., 16) [S1].

**Outputs:**
- `sortedKeys`: Array of 64-bit integers representing the sort key.
- `sortedValues`: Array of 32-bit integers representing voxel IDs and ray sign bits.

**Data Structures:**
The sort key is packed into 64 bits:
- Bits 0–15: Tile ID (16 bits).
- Bits 16–63: Direction-dependent Morton Order (48 bits, derived from $L=16$ Octree levels) [S1].

The sort value is packed into 32 bits:
- Bits 0–2: Ray Sign Bits (3 bits).
- Bits 3–31: Voxel ID (29 bits) [S1].

**Parameters:**
- $L=16$: Maximum Octree levels, determining the Morton code width ($3L = 48$ bits) [S1].
- Max Tiles: $2^{16} = 65,536$ (supports $4096 \times 4096$ resolution with $16 \times 16$ tiles) [S1].
- Max Voxels: $2^{29} \approx 500$ million [S1].

**Algorithm Steps:**

1. **Compute Ray Direction and Sign Bits:** Calculate the normalized ray direction vector $\vec{d}$ from `cameraPosition` to `cameraTarget` [S2, unofficial]. Determine the 3-bit `raySignBits` integer:
   $$ \text{raySignBits} = 4 \cdot (\vec{d}_x < 0) + 2 \cdot (\vec{d}_y < 0) + 1 \cdot (\vec{d}_z < 0) $$
   This yields an integer from 0 to 7 [S1][S2, unofficial].

2. **Compute Base Morton Code:** For each voxel, compute its base Morton code ($M$) based on its spatial position [S2, unofficial]. If `octpaths` and `octlevels` are provided, convert the octpath to a Morton code by iterating level $l$ from 0 to `octlevel`-1, extracting 3 bits from `octpath` at position $3 \cdot (\text{octlevel} - 1 - l)$, and accumulating: $M = M \mid (\text{levelBits} \ll (3 \cdot l))$ [S2, unofficial]. If `octpaths` are not provided, compute the bounding box of all voxels ($min_x, max_x, \dots$) [S2, unofficial]. Normalize voxel coordinates to $[0, 1]$ using ranges $rangeX = \max(1, max_x - min_x)$, etc. [S2, unofficial]. Scale to $[0, 2^B-1]$, spread bits, and interleave: $M = (x' \ll 2) \mid (y' \ll 1) \mid z'$ [S2, unofficial].

3. **Apply Direction-Dependent Permutation:** Remap the base Morton code $M$ into a direction-dependent order $M'$ using the `raySignBits` [S2, unofficial]. The Morton code consists of 3-bit chunks corresponding to Octree levels [S1]. For each 3-bit chunk $c_i$ in $M$, apply a permutation table lookup:
   $$ M' = \sum_{i=0}^{L-1} \text{Table}[\text{raySignBits}][c_i] \ll (3 \cdot i) $$
   The permutation tables are hard-coded 8x8 arrays that reorder the 3-bit indices (0-7) to ensure near-to-far order for the specific ray direction quadrant [S1].

4. **Duplicate Voxels:** Each voxel is duplicated for every distinct `raySignBits` pattern (0-7) that its spatial extent covers [S1]. Each copy attaches the specific `raySignBits` to the value field [S1].

5. **Assign Tile IDs:** For each duplicated voxel instance, determine which image tiles it overlaps and assign the Tile ID to the key's most significant bits [S1]. The exact voxel-to-tile overlap projection logic is not detailed in the sources [S1].

6. **Sort:** Perform a GPU Radix Sort (or similar stable sort) on the list of key-value pairs [S1]. The primary sort key is the Tile ID (MSB), followed by the Direction-dependent Morton Order (LSB) [S1]. This groups voxels by tile and orders them near-to-far within each tile [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Hard-coded permutation tables for 8 ray sign bits
# Each row corresponds to a raySignBits value (0-7)
# Each column corresponds to the original 3-bit Morton chunk (0-7)
ORDER_TABLES = [
    [0, 1, 2, 3, 4, 5, 6, 7],
    [1, 0, 3, 2, 5, 4, 7, 6],
    [2, 3, 0, 1, 6, 7, 4, 5],
    [3, 2, 1, 0, 7, 6, 5, 4],
    [4, 5, 6, 7, 0, 1, 2, 3],
    [5, 4, 7, 6, 1, 0, 3, 2],
    [6, 7, 4, 5, 2, 3, 0, 1],
    [7, 6, 5, 4, 3, 2, 1, 0]
]
MAX_NUM_LEVELS = 16

def compute_ray_sign_bits(ray_direction):
    """Compute 3-bit sign mask from normalized ray direction.
    Bit 2: x < 0, Bit 1: y < 0, Bit 0: z < 0"""
    sign_bits = 0
    if ray_direction[0] < 0: sign_bits |= 4
    if ray_direction[1] < 0: sign_bits |= 2
    if ray_direction[2] < 0: sign_bits |= 1
    return sign_bits

def apply_direction_permutation(morton_code, sign_bits):
    """Remap Morton code chunks based on ray direction signs."""
    table = ORDER_TABLES[sign_bits]
    permuted_order = 0
    current_code = morton_code
    for i in range(MAX_NUM_LEVELS):
        chunk = current_code & 0b111
        permuted_order |= table[chunk] << (3 * i)
        current_code >>= 3
    return permuted_order

def compute_morton_from_octpath(octpath, octlevel):
    """Convert octpath to Morton code if precomputed path is available."""
    morton = 0
    for level in range(octlevel):
        shift = 3 * (octlevel - 1 - level)
        chunk = (octpath >> shift) & 0b111
        morton |= chunk << (3 * level)
    return morton

def spread_bits(n):
    """Spread bits of n into every other bit position [G]."""
    n = (n ^ (n << 16)) & 0x0000FFFF0000FFFF
    n = (n ^ (n << 8)) & 0x00FF00FF00FF00FF
    n = (n ^ (n << 4)) & 0x0F0F0F0F0F0F0F0F
    n = (n ^ (n << 2)) & 0x3333333333333333
    n = (n ^ (n << 1)) & 0x5555555555555555
    return n

def normalize_vector(v):
    """Normalize a 3D vector to unit length [G]."""
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if length == 0: return [0, 0, 0]
    return [v[0]/length, v[1]/length, v[2]/length]

def compute_morton_from_coords(x, y, z, min_x, max_x, min_y, max_y, min_z, max_z):
    """Compute Morton code from normalized coordinates."""
    range_x = max(1, max_x - min_x)
    range_y = max(1, max_y - min_y)
    range_z = max(1, max_z - min_z)
    x_norm = (x - min_x) / range_x
    y_norm = (y - min_y) / range_y
    z_norm = (z - min_z) / range_z
    bits = 16
    scale = (1 << bits) - 1
    ix = int(x_norm * scale)
    iy = int(y_norm * scale)
    iz = int(z_norm * scale)
    mx = spread_bits(ix)
    my = spread_bits(iy)
    mz = spread_bits(iz)
    return (mx << 2) | (my << 1) | mz

def sort_voxels(voxels, camera_pos, camera_target, tile_size, octpaths, octlevels):
    """Main sorting routine."""
    ray_dir = normalize_vector([camera_target[i] - camera_pos[i] for i in range(3)])
    ray_sign_bits = compute_ray_sign_bits(ray_dir)
    sorted_items = []
    use_octpath = octpaths is not None and octlevels is not None
    if not use_octpath:
        min_x = min(v.x for v in voxels)
        max_x = max(v.x for v in voxels)
        min_y = min(v.y for v in voxels)
        max_y = max(v.y for v in voxels)
        min_z = min(v.z for v in voxels)
        max_z = max(v.z for v in voxels)
    for voxel in voxels:
        if use_octpath:
            base_morton = compute_morton_from_octpath(voxel.octpath, voxel.octlevel)
        else:
            base_morton = compute_morton_from_coords(voxel.x, voxel.y, voxel.z, min_x, max_x, min_y, max_y, min_z, max_z)
        for s in range(8):
            permuted_morton = apply_direction_permutation(base_morton, s)
            # Tile ID assignment depends on camera projection and voxel overlap; not detailed in sources.
            tile_id = 0
            key = (tile_id << 48) | permuted_morton
            value = (s << 29) | voxel.id
            sorted_items.append((key, value))
    sorted_items.sort(key=lambda x: x[0])
    return sorted_items
```

**Edge Cases and Pitfalls:**
- **Voxel ID Indexing:** The voxel ID in the value field refers to the 1D array index where the voxel is stored, not the grid $(i, j, k)$ index [S1].
- **Bit Packing:** The bit field arrangement is designed to squeeze the 16-bit tile ID, 48-bit Morton order, 3-bit ray sign bits, and 29-bit voxel ID into 64-bit and 32-bit unsigned integers for implementation convenience [S1].
- **Degenerate Input:** If `max - min` is zero, the normalization range defaults to 1 using `rangeX = max(1, maxX - minX)` to avoid division by zero [S2, unofficial].
- **Non-Functional Code Warning:** Some online implementations (e.g., WebGL ports) are noted as non-functional or AI-generated approximations and do not strictly follow the paper's logic [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Sorting complexity depends on the number of duplicated voxels [S1].
- **Memory Complexity:** Requires storing the sorted key-value pairs, with each entry using 64 bits for the key and 32 bits for the value [S1].
- **Strengths:** Guarantees correct alpha blending for all viewing directions and avoids popping artifacts associated with z-depth sorting in complex geometries [S1].
- **Limitations:** Increases memory and compute overhead due to voxel duplication (up to 8x) [S1].

## Background
This method was introduced in the context of Sparse Voxel Rasterization (SVRaster) as an alternative to 3D Gaussian Splatting [S1]. It addresses the limitation of z-depth sorting, which can fail to maintain correct occlusion order for non-convex or complex voxel structures depending on the view direction [S1]. By using direction-dependent Morton orders, it ensures topological correctness for alpha blending in real-time rendering [S1].

## Sources
[S1] Sparse Voxels Rasterization: Real-time High-fidelity Radiance Field Rendering, https://doi.org/10.1109/cvpr52734.2025.01509, fetched 2026-10-26
[S2] Gaussian Splatting Alternative: WebGL Implementation of Nvidia's SVRaster, https://github.com/samuelm2/svraster-webgl, fetched 2026-10-26 (unofficial)
