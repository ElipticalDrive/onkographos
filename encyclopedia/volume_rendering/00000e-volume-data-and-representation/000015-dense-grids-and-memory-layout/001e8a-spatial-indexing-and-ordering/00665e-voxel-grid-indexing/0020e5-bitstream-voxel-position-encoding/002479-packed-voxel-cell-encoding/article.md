# Packed Voxel Cell Encoding
## Overview
Packed Voxel Cell Encoding is a bit-packing scheme that encodes a voxel's 3D integer coordinates and the axis along which a ray entered that voxel into a single 32-bit unsigned integer [S1, unofficial]. It solves the problem of efficiently retrieving the spatial position and traversal history of a hit voxel during ray marching, specifically for determining the entry plane and distance to the next voxel boundary [S1, unofficial]. It sets itself apart from general coordinate storage by embedding the traversal axis directly into the data structure, allowing immediate geometric reconstruction without auxiliary lookups [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel coordinate triplet $(x, y, z)$ where each component is a signed 16-bit integer, and a crossing axis identifier $a \in \{0, 1, 2\}$ representing the X, Y, or Z axis respectively [S1, unofficial].
*   **Output:** A single 32-bit unsigned integer (`uint`) [S1, unofficial].

**Data Structure Layout:**
The 32-bit integer is divided into four fields [S1, unofficial]:
*   **Bits 0–9 (10 bits):** Stores the X coordinate [S1, unofficial].
*   **Bits 10–19 (10 bits):** Stores the Y coordinate [S1, unofficial].
*   **Bits 20–29 (10 bits):** Stores the Z coordinate [S1, unofficial].
*   **Bits 30–31 (2 bits):** Stores the crossing axis index ($0, 1,$ or $2$) [S1, unofficial].

**Formulas and Decoding:**
Let $P$ be the packed integer. The components are extracted as follows [S1, unofficial]:
$$ x = P \ \& \ 0x3FF $$
$$ y = (P \gg 10) \ \& \ 0x3FF $$
$$ z = (P \gg 20) \ \& \ 0x3FF $$
$$ a = P \gg 30 $$
The 10-bit fields store signed integers in two's complement form, giving a representable range of $[-512, 511]$ [G].

**Usage in Ray Marching:**
Once decoded, the coordinate $C = (x, y, z)$ and axis $a$ are used to compute the entry plane for the current voxel relative to the ray [S1, unofficial]. Let $R_o$ be the ray origin and $R_d$ be the ray direction [S1, unofficial]. The entry plane normal $N$ is determined by the crossing axis [S1, unofficial]. The entry point $E$ on the voxel boundary is calculated to determine the distance to the next voxel intersection [S1, unofficial]. Specifically, an axis mask selects the crossing axis component, and the entry plane position is offset by $-1$ or $0$ along each axis depending on the sign of the ray direction [S1, unofficial]. The distance is computed as the dot product of the vector from the ray origin to the entry plane and the axis mask, divided by the dot product of the ray direction and the axis mask [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def unpack_voxel_cell(packed_cell):
    axis_index = packed_cell >> 30
    x = packed_cell & 0x3FF
    y = (packed_cell >> 10) & 0x3FF
    z = (packed_cell >> 20) & 0x3FF
    # Convert 10-bit unsigned to signed 16-bit (two's complement)
    if x & 0x200: x -= 0x400
    if y & 0x200: y -= 0x400
    if z & 0x200: z -= 0x400
    return x, y, z, axis_index

def compute_entry_plane(packed_cell, ray_origin, ray_dir):
    x, y, z, axis_index = unpack_voxel_cell(packed_cell)
    cell = (x, y, z)
    # axis_mask: 1.0 for crossing axis, 0.0 otherwise
    axis_mask = (1.0 if axis_index == 0 else 0.0,
                 1.0 if axis_index == 1 else 0.0,
                 1.0 if axis_index == 2 else 0.0)
    # entry_plane: cell coordinates + 1.0 if ray_dir component is negative, else 0.0
    entry_plane = (cell[0] + (1.0 if ray_dir[0] < 0.0 else 0.0),
                   cell[1] + (1.0 if ray_dir[1] < 0.0 else 0.0),
                   cell[2] + (1.0 if ray_dir[2] < 0.0 else 0.0))
    # distance to entry plane along ray
    numerator = dot((entry_plane[0]-ray_origin[0], entry_plane[1]-ray_origin[1], entry_plane[2]-ray_origin[2]), axis_mask)
    denominator = dot(ray_dir, axis_mask)
    if denominator == 0.0:
        return None # Ray parallel to entry plane
    distance = numerator / denominator
    position = (ray_origin[0] + distance*ray_dir[0],
                ray_origin[1] + distance*ray_dir[1],
                ray_origin[2] + distance*ray_dir[2])
    return position
```

**Parameters and Edge Cases:**
*   **Coordinate Range:** The 10-bit signed storage limits voxel coordinates to $[-512, 511]$ [G]. Voxel grids larger than $1024^3$ cannot be addressed directly without coordinate transformation or multi-level indexing [G].
*   **Axis Encoding:** The axis index is limited to 2 bits, supporting only 3 axes [S1, unofficial]. This is sufficient for 3D grid traversal but does not support higher dimensions [G].
*   **Precision:** Integer coordinates are exact [G]. Floating-point calculations for distance and position depend on the precision of standard 32-bit floating-point operations [G].

## Subtopics

### [Voxel Face Packing](4166-voxel-face-packing.md)
Extends this encoding by appending face orientation and material type identifiers to the coordinate encoding, allowing for more complex voxel attributes to be stored in a single integer.

## Operating characteristics
*   **Time Complexity:** Encoding and decoding are $O(1)$ bitwise operations [S1, unofficial].
*   **Memory Complexity:** Uses exactly 32 bits per voxel traversal state [S1, unofficial].
*   **Strengths:** Extremely compact; allows storing traversal state alongside other data; enables fast geometric reconstruction of entry points without storing the full ray distance or normal explicitly [G].
*   **Limitations:** Limited coordinate range ($1024^3$); requires the crossing axis to be known at packing time; not suitable for storing arbitrary voxel attributes beyond position and traversal history [G].

## Background
This method is used in the vxray renderer for efficient voxel traversal and hit reporting [S1, unofficial]. It was developed by Nelarius as part of the vxray project, an open-source path tracer [S1, unofficial]. The technique leverages the fact that during axial voxel traversal, the axis of entry is known and can be packed with the coordinate to facilitate quick boundary calculations [S1, unofficial].

## Sources
[S1] Nelarius/vxray, https://github.com/Nelarius/vxray, fetched 2026-10-24 (unofficial)
