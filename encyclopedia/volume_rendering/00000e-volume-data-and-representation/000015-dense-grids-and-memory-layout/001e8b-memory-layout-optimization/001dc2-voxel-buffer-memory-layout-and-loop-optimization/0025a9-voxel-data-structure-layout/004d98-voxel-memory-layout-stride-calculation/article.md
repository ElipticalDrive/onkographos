# Voxel Memory Layout & Stride Calculation

Also called: EX Macro, IJK to Linear Index Mapping, NRRD Volume Data Layout & Indexing, Volume Array Stride Calculation, Voxel Indexing Macro

## Overview
This method defines the mapping between 3D voxel coordinates and their linear offset in a contiguous memory buffer, enabling efficient random access to volume data [S2, unofficial]. It establishes a row-major storage order where the $i$-coordinate varies fastest, followed by $j$, then $k$, which differs from planar de-interleaving that separates channels into distinct arrays [S1, S2, unofficial].

## How it works
**Inputs:**
- `xLength`, `yLength`, `zLength`: Integer dimensions of the volume in the IJK coordinate system. If not provided, they default to 1 [S2, unofficial].
- `buffer`: A 1D TypedArray or contiguous memory block of size `xLength * yLength * zLength` [S2, unofficial].

**Outputs:**
- Linear index $I$ for a given voxel $(i, j, k)$ [S2, unofficial].
- Voxel coordinates $(x, y, z)$ for a given linear index $I$ [S2, unofficial].

**Data Structures:**
The volume data is stored in a single 1D array with a row-major memory order with respect to the IJK coordinate system: the $i$ (x) coordinate varies fastest, followed by $j$ (y), then $k$ (z) [S2, unofficial]. Some implementations use explicit strides for clarity or hardware compatibility, defining `VOXEL_X_STRIDE`, `VOXEL_Y_STRIDE`, and `VOXEL_Z_STRIDE` [S1, unofficial]. The field stride is calculated as `VOXEL_FIELD_STRIDE = PANEL_FIELD_HEIGHT * VOXEL_Z_STRIDE` [S1, unofficial].

**Steps:**
1. Initialize volume dimensions `xLength`, `yLength`, `zLength` to the provided values, defaulting to 1 if omitted [S2, unofficial].
2. Allocate a contiguous 1D buffer of size `xLength * yLength * zLength` [S2, unofficial].
3. Compute the linear index $I$ for voxel $(i, j, k)$ using the row-major formula [S2, unofficial]:
   $$ I = k \cdot x_{\text{Length}} \cdot y_{\text{Length}} + j \cdot x_{\text{Length}} + i $$
4. To retrieve coordinates from a linear index $I$, compute $z = \lfloor I / (y_{\text{Length}} \cdot x_{\text{Length}}) \rfloor$, then $y = \lfloor (I - z \cdot y_{\text{Length}} \cdot x_{\text{Length}}) / x_{\text{Length}} \rfloor$, and finally $x = I - z \cdot y_{\text{Length}} \cdot x_{\text{Length}} - y \cdot x_{\text{Length}}$ [S2, unofficial].

**Parameters:** `xLength`, `yLength`, `zLength` are integer dimensions in the IJK system. Typical values depend on the target resolution; they default to 1 if not provided [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_linear_index(i, j, k, x_length, y_length, z_length):
    """Computes the linear index for a voxel (i, j, k) in a row-major 1D array."""
    return k * x_length * y_length + j * x_length + i

def compute_ijk_from_linear_index(index, x_length, y_length, z_length):
    """Computes the voxel coordinates (x, y, z) from a linear index."""
    z = index // (y_length * x_length)
    remainder_after_z = index - z * y_length * x_length
    y = remainder_after_z // x_length
    x = remainder_after_z - y * x_length
    return x, y, z

def validate_buffer_size(x_length, y_length, z_length, buffer_size):
    """Validates that the buffer size matches the expected volume size."""
    expected_size = x_length * y_length * z_length
    if buffer_size != expected_size:
        raise ValueError(f"Buffer size {buffer_size} does not match expected size {expected_size}")
```

**Edge Cases and Pitfalls:**
- If the provided `arrayBuffer` size does not exactly match `xLength * yLength * zLength`, the constructor throws an error to prevent out-of-bounds memory access [S2, unofficial].
- Dimensions default to 1 if not provided, which may lead to incorrect indexing if the volume is actually empty or has different dimensions [S2, unofficial].

## Operating characteristics
- Time complexity: $O(1)$ for index calculation using basic arithmetic [S2, unofficial].
- Memory complexity: $O(N)$ where $N$ is the total number of voxels, stored in a contiguous 1D array [S2, unofficial].
- Measured performance, scaling, and specific hardware characteristics are not given in the sources [S1, S2, unofficial].

## Background
The method is implemented in open-source volume rendering projects such as Multivox and Vis2_Schott2010 [S1, S2, unofficial]. The specific stride calculations and EX macro patterns are documented in these repositories [S1, S2, unofficial].

## Subtopics

### [Voxel Data Structure](3982-voxel-data-structure.md)
Defines the high-level container for voxel data, including metadata and accessors. Choose when you need a structured object-oriented approach to volume data [G].

### [Voxel Data Layout](4076-voxel-data-layout.md)
Discusses alternative memory layouts such as column-major or interleaved formats. Choose when compatibility with specific APIs or hardware requires non-row-major storage [G].

### [Voxel Data Planar De-interleaving](6794-voxel-data-planar-de-interleaving.md)
Handles the separation of interleaved channel data (e.g., RGBA) into planar arrays. Choose when processing multi-channel volume data for GPU shaders that expect planar formats [G].

### [Paged Block Array](12102-paged-block-array.md)
Implements a sparse, paged memory structure for large volumes. Choose when memory efficiency is critical and the volume is sparse [G].

## Sources
[S1] Multivox: Volumetric Display, https://github.com/AncientJames/multivox, fetched 2026-10-26 (unofficial)
[S2] Pointifix/Vis2_Schott2010, https://github.com/Pointifix/Vis2_Schott2010, fetched 2026-10-26 (unofficial)
