# Memory Layout and Data Mapping

Also called: Voxel Grid Flattening, Linear Index Mapping, Row-Major/Column-Major Volume Storage

## Overview
Memory Layout and Data Mapping defines how a 3D voxel grid is serialized into a contiguous 1D memory buffer and how coordinates are converted between logical 3D indices (IJK) and linear array offsets [G]. It solves the problem of efficient random access and cache-friendly iteration for dense volume data [G]. It distinguishes itself from sibling methods by focusing strictly on the arithmetic of index computation and buffer storage, whereas [Coordinate Space Conversion](1785-coordinate-space-conversion.md) handles physical unit transformations, [Sparse Voxel Storage and Chunking](15595-sparse-voxel-storage-and-chunking.md) handles non-contiguous sparse structures, and [Bitstream Voxel Position Encoding](2371-bitstream-voxel-position-encoding.md) focuses on compressed positional metadata [G].

## Shared principles
All dense voxel grid implementations share a fundamental mapping between 3D coordinates $(i, j, k)$ and a linear index $idx$ [G]. The choice of ordering determines the stride constants [G].

### Row-Major (C-Order)
In row-major ordering, the first dimension (X/I) varies fastest, followed by the second (Y/J), and the third (Z/K) varies slowest [G]. This is the default for C, C++, Python (NumPy), and JavaScript [G].

**Forward Mapping (3D to 1D):**
$$idx = i + N_x \cdot j + (N_x \cdot N_y) \cdot k$$

**Reverse Mapping (1D to 3D):**
Given $idx$, dimensions $N_x, N_y, N_z$:
$$k = \lfloor idx / (N_x \cdot N_y) \rfloor$$
$$remainder = idx \pmod{N_x \cdot N_y}$$
$$j = \lfloor remainder / N_x \rfloor$$
$$i = remainder \pmod{N_x}$$

### Column-Major (Fortran-Order)
In column-major ordering, the first dimension (X/I) varies slowest, and the last dimension (Z/K) varies fastest [G]. This is common in Fortran, MATLAB, and some graphics APIs (e.g., OpenGL matrices, though volume data often follows C-order unless explicitly specified) [G].

**Forward Mapping (3D to 1D):**
$$idx = k + N_z \cdot j + (N_z \cdot N_y) \cdot i$$

**Reverse Mapping (1D to 3D):**
Given $idx$, dimensions $N_x, N_y, N_z$:
$$i = \lfloor idx / (N_z \cdot N_y) \rfloor$$
$$remainder = idx \pmod{N_z \cdot N_y}$$
$$j = \lfloor remainder / N_z \rfloor$$
$$k = remainder \pmod{N_z}$$

### Neighbor Access
Face neighbors are computed by adding or subtracting strides from the current linear index [G]. Boundary checks are required to prevent out-of-bounds access when a neighbor lies outside the grid dimensions [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_linear_index(i, j, k, Nx, Ny):
    """Maps 3D coordinates to 1D linear index using row-major ordering (X fastest)."""
    return i + j * Nx + k * (Nx * Ny)

def compute_coordinates(idx, Nx, Ny):
    """Maps 1D linear index to 3D coordinates."""
    k = idx // (Nx * Ny)
    remainder = idx % (Nx * Ny)
    j = remainder // Nx
    i = remainder % Nx
    return i, j, k

def get_neighbor_index(idx, Nx, Ny, Nz, direction):
    """
    Computes the linear index of a face neighbor with boundary checks.
    direction: 'Left' (-i), 'Right' (+i), 'Back' (-j), 'Front' (+j), 'Bottom' (-k), 'Top' (+k)
    """
    i = idx % Nx
    j = (idx // Nx) % Ny
    k = idx // (Nx * Ny)

    if direction == 'Left' and i > 0:
        return idx - 1
    elif direction == 'Right' and i < Nx - 1:
        return idx + 1
    elif direction == 'Back' and j > 0:
        return idx - Nx
    elif direction == 'Front' and j < Ny - 1:
        return idx + Nx
    elif direction == 'Bottom' and k > 0:
        return idx - (Nx * Ny)
    elif direction == 'Top' and k < Nz - 1:
        return idx + (Nx * Ny)
    else:
        return None
```

## Subtopics

### [Voxel World Map Data Layout](1825-voxel-world-map-data-layout.md)
Represents 3D world geometry as a discrete, dense 3D grid of integers flattened into a 1D array. It solves the problem of efficiently storing and accessing spatial occupancy data where a value of 0 denotes empty space and non-zero values denote solid voxels or texture/material indices. It distinguishes itself from sparse representations by using a fixed-size contiguous memory block, enabling $O(1)$ neighbor access via simple arithmetic strides. It supports optional palette conversion for material indices.

### [Multi-Material Cell Map Indexing & Access](4886-multi-material-cell-map-indexing-access.md)
Provides a dense, contiguous 1D memory layout for 3D voxel grids, enabling efficient neighbor access and vertex position derivation in multi-material volume rendering. It differs from sparse representations by storing every cell in a fixed array, relying on row-major flattening to map 3D coordinates to linear indices, and storing per-cell vertex offsets to reconstruct geometry. It explicitly manages flags, material IDs, and sub-voxel vertex offsets within the cell structure.

### [Volume Data Structure and Indexing](7219-volume-data-structure-and-indexing.md)
Defines the memory layout and coordinate transformation logic for a dense 3D volume object, storing scalar data in a linear `TypedArray` while managing the mapping between voxel indices (IJK) and physical coordinates (RAS). It distinguishes itself from sibling methods by explicitly coupling the raw data buffer with affine transformation matrices and thresholding parameters for slice generation, rather than focusing solely on spatial acceleration structures or multi-material cell logic. It includes built-in handling for spacing, offset, rotation matrices, and NaN-aware statistics.

### Fortran-Order Volume Data Layout
- **step**: Flatten the 3D scalar array using `scalars_a.flatten(order="F")` to match FORTRAN (column-major) memory layout before assignment [S1, unofficial].
- **layout**: Volumetric scalar data is assigned to `grid.point_arrays['scalars']` as a flattened 1D array [S1, unofficial].
- **pitfall**: Using `.ravel()` (C-order/row-major) misaligns voxel indices with grid coordinates, producing incorrect spatial mapping and rendering artifacts [S1, unofficial].

## Background
The concept of mapping multi-dimensional arrays to linear memory is foundational in computer science, originating with the design of early programming languages like Fortran (column-major) and C (row-major) [G]. In volume rendering, this mapping is critical for texture unit access in GPUs and cache coherence in CPU-based ray casting [G].

## Sources
[S1] volume rendering for volumetric data, https://github.com/pyvista/pyvista-support/issues/472, fetched 2026-10-27 (unofficial)
