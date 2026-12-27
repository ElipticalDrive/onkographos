# Sliced Volume Coordinate Mapping

Also called: 2D Texture Volume Representation, 3D to 2D Tiled Texture Coordinate Conversion, Flattened 3D Volume to 2D Texture Mapping, Slice Stacking Texture Layout, XYZ to XY Tile Mapping

## Overview
Sliced Volume Coordinate Mapping converts 3D voxel coordinates into 2D texture coordinates for volumetric data stored as a tiled grid of 2D slices within a single 2D image [S2, unofficial]. This technique enables GPU texture sampling of 3D data using standard 2D texture units [S1, unofficial]. It differs from standard 3D texture sampling by flattening the volume into a 2D grid of slices, which requires specific coordinate mapping logic to resolve 3D coordinates to 2D image pixels [S2, unofficial].

## How it works
**Inputs:**
- 3D voxel coordinates $(x, y, z)$, typically normalized to $[0, 1]$ for continuous sampling [S2, unofficial].
- Volume depth $D$ (ZSlices) and tiling grid dimensions TileColumns and NumRows [S2, unofficial].
- For fixed implementations, slice dimensions (e.g., 256×256) and slice count (e.g., 10) [S1, unofficial].

**Outputs:**
- 2D texture coordinates $(u_1, v_1)$ for the primary slice [S2, unofficial].
- 2D texture coordinates $(u_2, v_2)$ for the adjacent slice (for interpolation) [S2, unofficial].
- Interpolation weight $w$ between the two slices [S2, unofficial].

**Data Structures:**
The volume is stored in a row-major 2D image [S1, unofficial]. Each slice occupies a fixed block (e.g., 256×256) [S1, unofficial]. Slices are arranged sequentially in a grid of TileColumns × NumRows [S2, unofficial].

**Steps:**
1. **Clamp Input Bounds:** Clamp $z$ to $[0, 1]$ and compute the continuous slice index $\sigma = \min(1, \max(z, 0)) \times D$ [S2, unofficial].
2. **Determine Integer Slice Indices:** Identify the two adjacent slices for interpolation: $s_1 = \lfloor \sigma \rfloor$ and $s_2 = s_1 + 1$ [S2, unofficial]. Clamp $s_2$ to $D-1$ if it exceeds the volume depth [G].
3. **Calculate Tile Positions:** For each slice $s_i$ ($i \in \{1, 2\}$), calculate its tile coordinates: horizontal offset $tx_i = s_i \bmod \text{TileColumns}$ and vertical offset $ty_i = \lfloor s_i / \text{TileColumns} + 0.001 \rfloor$ [S2, unofficial].
4. **Map Coordinates:** Clamp $x$ and $y$ to valid pixel ranges $[0, W-1]$ and $[0, H-1]$ using $clip(v) = \max(0, \min(\text{size}-1, v))$ [S2, unofficial].
5. **Compute UV Coordinates:** Calculate normalized UV coordinates for each slice: $u_i = \frac{clip(x) + tx_i}{\text{TileColumns}}$ and $v_i = \frac{clip(y) + ty_i}{\text{NumRows}}$ [S2, unofficial].
6. **Calculate Interpolation Weight:** The weight for linear interpolation between slice $s_1$ and $s_2$ is the fractional part of $\sigma$: $w = \sigma - s_1$ [S2, unofficial].

**Formulas:**
- General tiled mapping (continuous $z$): $u_i = \frac{clip(x) + (s_i \bmod \text{TileColumns})}{\text{TileColumns}}$, $v_i = \frac{clip(y) + \lfloor s_i / \text{TileColumns} + 0.001 \rfloor}{\text{NumRows}}$ [S2, unofficial].
- Integer/pixel-space mapping (fixed tiling): For a volume with exactly 10 slices of 256×256, $j = \lfloor z/10 \rfloor$, $i = z - 10 \cdot j$, $u = x + i \cdot 256$, $v = y + j \cdot 256$ [S1, unofficial].

**Parameters:**
- $ZSlices$ ($D$): Total number of slices in the volume (e.g., 128 or 361) [S2, unofficial].
- $\text{TileColumns}$ and $\text{NumRows}$: Grid dimensions for tiling [S2, unofficial].
- $\epsilon = 0.001$: Rounding guard value added to the vertical tile calculation [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Slice Count Dependency:** The mapping assumes a fixed number of slices $D$ and tiling configuration; changing the slice count without updating the grid dimensions breaks the division logic [S1, unofficial].
- **Filtering Artifacts:** Texture coordinates are integer-based in the original implementation, so bilinear filtering will interpolate across slice boundaries, potentially blending data from adjacent slices [S1, unofficial]. Using nearest-neighbor sampling avoids cross-slice blending but causes visible banding [S2, unofficial]. Linear interpolation between the two calculated slices reduces banding artifacts [S2, unofficial].
- **Rounding Crossover:** At tile boundaries, floating-point precision issues can cause incorrect tile selection; adding $0.001$ to the row calculation prevents this [S2, unofficial].
- **Out-of-Bounds Access:** The $z$ coordinate must be clamped to prevent out-of-bounds access when calculating slice indices [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sliced_volume_coordinate_mapping(x, y, z, W, H, D, TileColumns, NumRows):
    """
    Maps 3D voxel coordinates to 2D texture coordinates for a sliced volume.
    Assumes z is normalized to [0, 1] per source [S2, unofficial].
    """
    # Step 1: Clamp z and compute continuous slice index
    z_clamped = min(1.0, max(0.0, z))
    sigma = z_clamped * D
    
    # Step 2: Determine integer slice indices for interpolation
    s1 = int(sigma)
    s2 = s1 + 1
    if s2 >= D:
        s2 = D - 1
        
    # Step 3: Calculate tile positions with epsilon to avoid rounding crossover
    eps = 0.001
    tx1 = s1 % TileColumns
    ty1 = int(s1 / TileColumns + eps)
    tx2 = s2 % TileColumns
    ty2 = int(s2 / TileColumns + eps)
    
    # Step 4: Clamp x and y to valid pixel range [0, size-1]
    x_cl = max(0.0, min(float(W - 1), x))
    y_cl = max(0.0, min(float(H - 1), y))
    
    # Step 5: Compute 2D texture coordinates for both slices
    u1 = (x_cl + tx1) / TileColumns
    v1 = (y_cl + ty1) / NumRows
    u2 = (x_cl + tx2) / TileColumns
    v2 = (y_cl + ty2) / NumRows
    
    # Step 6: Calculate interpolation weight
    w = sigma - s1
    
    return u1, v1, u2, v2, w
```

## Subtopics

### [Voxel-to-Image Slicing (Tiled EXR)](8289-voxel-to-image-slicing-tiled-exr.md)
A specific implementation for rendering 3D voxel data in raster-based renderers by converting volumetric data into a 2D tiled EXR image. It uses linear interpolation between adjacent slices to reduce banding artifacts, differing from nearest-neighbor sampling.

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, involving a constant number of arithmetic operations (modulo, floor, division, addition) [S2, unofficial].
- **Memory Complexity:** The volume data occupies a 2D texture of size $W_{tex} \times H_{tex}$, where $W_{tex} = \text{TileColumns} \times W$ and $H_{tex} = \text{NumRows} \times H$ [S1, unofficial][S2, unofficial].
- **Strengths:** Compatible with standard 2D texture pipelines and allows linear interpolation between slices to reduce banding [S2, unofficial].
- **Limitations:** Requires fixed tiling configuration matching volume dimensions; bilinear filtering may blend adjacent slices [S1, unofficial].

## Background
The technique is used in computer graphics to render volumetric data on hardware that lacks efficient 3D texture support or when integrating volumetric data into 2D-based rendering pipelines [S1, unofficial]. The specific coordinate conversion script and node group implementation were documented for use with the Node Expressions add-on to handle smoke and voxel data [S2, unofficial].

## Sources
[S1] JINKEJIN/CGprject-VolumeRendering, https://github.com/JINKEJIN/CGprject-VolumeRendering, fetched 2026-10-26 (unofficial)
[S2] Voxel data in Cycles, https://blender.stackexchange.com/questions/14995, fetched 2026-10-30 (unofficial)
