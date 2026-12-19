# Voxel World Map Data Layout

Also called: 3D Voxel Array, 3D Voxel Grid Flattened to 1D Array, Row-Major Z-Y-X Voxel Layout, Voxel Grid Data Structure & Indexing

## Overview
The Voxel World Map Data Layout represents 3D world geometry as a discrete, dense 3D grid of integers flattened into a 1D array [G]. It solves the problem of efficiently storing and accessing spatial occupancy data where a value of 0 denotes empty space and non-zero values denote solid voxels or texture/material indices [S1, unofficial]. It distinguishes itself from sparse representations by using a fixed-size contiguous memory block, enabling $O(1)$ neighbor access via simple arithmetic strides [G].

## How it works
**Inputs and Outputs:**
- **Input:** Grid dimensions $(N_x, N_y, N_z)$ and a sequence of voxel values (integers or `uint16_t`).
- **Output:** A 1D array of size $N_x \cdot N_y \cdot N_z$ containing the voxel data.

**Data Structures:**
The core data structure is a contiguous 1D array [G].
- **Type:** Integer array or `std::vector<uint16_t>` [G].
- **Size:** $N_x \cdot N_y \cdot N_z$ elements [G].
- **Fields:**
  - `mIndices`: The 1D array storing material/occupancy indices [S1, unofficial].

**Numbered Steps:**
1. **Initialization:** Validate dimensions. If any dimension is $< 1$ or the input data size does not match $N_x \cdot N_y \cdot N_z$, default to a $\{1, 1, 1\}$ grid and log a warning [G].
2. **Forward Mapping (3D to 1D):** Map voxel coordinates $(x, y, z)$ to a linear index using row-major ordering. The X-axis varies fastest, followed by Y, then Z [G].
   $$idx = x + N_x \cdot y + (N_x \cdot N_y) \cdot z$$
3. **Reverse Mapping (1D to 3D):** Recover coordinates from a linear index $idx$:
   $$z = \lfloor idx / (N_x \cdot N_y) \rfloor$$
   $$y = \lfloor (idx \pmod{N_x \cdot N_y}) / N_x \rfloor$$
   $$x = idx \pmod{N_x}$$
4. **Palette Conversion (Optional):** If material indices need remapping, build a mapping from source to destination indices based on similarity thresholds. Validate that all indices in the grid have valid mappings before applying [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_linear_index(x, y, z, Nx, Ny):
    """Maps 3D coordinates to 1D linear index using row-major ordering (X fastest)."""
    return x + y * Nx + z * (Nx * Ny)

def compute_coordinates(idx, Nx, Ny):
    """Maps 1D linear index to 3D coordinates."""
    z = idx // (Nx * Ny)
    remainder = idx % (Nx * Ny)
    y = remainder // Nx
    x = remainder % Nx
    return x, y, z

def get_neighbor_index(idx, Nx, Ny, NxNy, width, height, depth, direction):
    """
    Computes the linear index of a face neighbor with boundary checks.
    direction: 'Left' (-x), 'Right' (+x), 'Back' (-y), 'Front' (+y), 'Bottom' (-z), 'Top' (+z)
    """
    x = idx % Nx
    y = (idx // Nx) % Ny
    z = idx // (Nx * Ny)
    
    if direction == 'Left' and x > 0:
        return idx - 1
    elif direction == 'Right' and x < width - 1:
        return idx + 1
    elif direction == 'Back' and y > 0:
        return idx - Nx
    elif direction == 'Front' and y < height - 1:
        return idx + Nx
    elif direction == 'Bottom' and z > 0:
        return idx - (Nx * Ny)
    elif direction == 'Top' and z < depth - 1:
        return idx + (Nx * Ny)
    else:
        return None
```

**Parameters:**
- `MAP_WIDTH` ($N_z$): Integer constant defining grid dimension along the Z axis [S1, unofficial].
- `MAP_HEIGHT` ($N_y$): Integer constant defining grid dimension along the Y axis [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Dimension Validation:** If dimensions are invalid during construction or `setSize`, the grid defaults to $\{1, 1, 1\}$ [G].
- **Data Size Mismatch:** If the provided indices vector size does not match $N_x \cdot N_y \cdot N_z$, the constructor logs a warning and falls back to a default $\{1, 1, 1\}$ grid [G].
- **Boundary Checks:** Neighbor access functions must check bounds before returning indices to avoid out-of-bounds memory access [G].

## Subtopics

### [Nav2 Voxel Grid](20648-nav2-voxel-grid.md)
An efficient 3D spatial indexing structure for robotics navigation that maps a 3D world onto a 2D array of pointers, managing vertical columns of voxels. It uses bitwise integer operations for performance comparable to 2D structures, making it faster than general 3D grids.

## Operating characteristics
- **Time Complexity:** Access and neighbor lookup are $O(1)$ due to direct arithmetic indexing [G].
- **Memory Complexity:** $O(N_x \cdot N_y \cdot N_z)$, storing one integer per voxel [G].
- **Strengths:** Simple implementation, fast neighbor access, low overhead for dense data [G].
- **Limitations:** High memory usage for large, sparse worlds; not suitable for highly dynamic or sparse environments where sparse structures (e.g., Octrees) are preferred [G].

## Background
The approach relies on row-major flattening of 3D grids, a standard practice in computer graphics for memory efficiency [G]. It is used in robotics navigation and raytracing engines to represent 3D occupancy data [S1, unofficial].

## Sources
[S1] DJayalath/RayTracingEngine, https://github.com/DJayalath/RayTracingEngine, fetched 2026-10-24 (unofficial)
[S2] GameDevTecnico/cubos, https://github.com/GameDevTecnico/cubos, fetched 2026-10-27 (unofficial)
