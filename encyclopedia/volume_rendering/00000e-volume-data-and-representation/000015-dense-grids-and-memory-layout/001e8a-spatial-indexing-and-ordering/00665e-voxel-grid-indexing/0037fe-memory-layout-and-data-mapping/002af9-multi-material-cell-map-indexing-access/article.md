# Multi-Material Cell Map Indexing & Access

Also called: 3D Grid to 1D Array Mapping, MMCellMap

## Overview
Multi-Material Cell Map (MMCellMap) indexing maps 3D voxel grids to a contiguous 1D array for efficient neighbor access and vertex position reconstruction in multi-material volume rendering [S1, unofficial]. It differs from sparse representations by storing every cell in a fixed array with per-cell vertex offsets, relying on row-major flattening to compute linear indices [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** 3D grid dimensions, voxel physical size, and per-cell data (flag, label, vertex offset) [S1, unofficial].
*   **Output:** Linear index for a given $(i, j, k)$; 3D coordinates from a linear index; neighbor indices; physical vertex positions [S1, unofficial].

**Data Structures**
The `MMCellMap` stores cells in a contiguous 1D array `m_cellArray` [S1, unofficial]. Each cell contains a `flag` for edge crossing or vertex type, a `label` for material ID, and a `vertexOffset` as a 3D float vector [S1, unofficial].

**Indexing Formulas**
Let $N_x = \text{m\_arraySize}[0]$ and $N_y = \text{m\_arraySize}[1]$ [S1, unofficial].

1.  **Forward Mapping (3D to 1D):** The linear index $idx$ for cell coordinates $(i, j, k)$ is:
    $$idx = i + N_x \cdot j + (N_x \cdot N_y) \cdot k$$
    [S1, unofficial]

2.  **Reverse Mapping (1D to 3D):** Given $idx$, the coordinates are:
    $$k = \lfloor idx / (N_x \cdot N_y) \rfloor$$
    $$j = \lfloor (idx \pmod{N_x \cdot N_y}) / N_x \rfloor$$
    $$i = idx \pmod{N_x}$$
    [G] (Standard row-major inversion)

3.  **Neighbor Access:** Face neighbors are computed by adding or subtracting strides from the current linear index $idx$ [S1, unofficial]:
    *   **X-axis (Left/Right):** $idx \mp 1$
    *   **Y-axis (Back/Front):** $idx \mp N_x$
    *   **Z-axis (Bottom/Top):** $idx \mp (N_x \cdot N_y)$
    [S1, unofficial]

4.  **Vertex Corner Retrieval:** To compute flags or process geometry, the 8 corner vertices of a cell at linear index $idx$ are accessed in a fixed order [S1, unofficial]. The offsets relative to the current cell's base index are:
    *   `labels[0]`: $idx$
    *   `labels[1]`: $idx + 1$
    *   `labels[2]`: $idx + 1 + N_x$
    *   `labels[3]`: $idx + N_x$
    *   `labels[4]`: $idx + N_x \cdot N_y$
    *   `labels[5]`: $idx + 1 + N_x \cdot N_y$
    *   `labels[6]`: $idx + 1 + N_x + N_x \cdot N_y$
    *   `labels[7]`: $idx + N_x + N_x \cdot N_y$
    [S1, unofficial]

5.  **Physical Position Calculation:** The 3D world position $P$ of a vertex is derived from the cell's integer coordinates and its stored vertex offset [S1, unofficial]:
    $$P[x] = v_x \cdot (cellIndex[x] + o_x)$$
    $$P[y] = v_y \cdot (cellIndex[y] + o_y)$$
    $$P[z] = v_z \cdot (cellIndex[z] + o_z)$$
    where $cellIndex[x]$ is the integer coordinate along axis $x$, and $o_x$ is the corresponding component of `vertexOffset` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_linear_index(i, j, k, Nx, Ny):
    """Maps 3D coordinates to 1D linear index using row-major ordering."""
    return i + Nx * j + (Nx * Ny) * k

def compute_coordinates(idx, Nx, Ny):
    """Maps 1D linear index to 3D coordinates."""
    k = idx // (Nx * Ny)
    remainder = idx % (Nx * Ny)
    j = remainder // Nx
    i = remainder % Nx
    return i, j, k

def get_neighbor_index(idx, Nx, Ny, direction):
    """
    Computes the linear index of a face neighbor.
    direction: 'Left', 'Right', 'Back', 'Front', 'Bottom', 'Top'
    Note: Caller must perform bounds checking; no internal clamping is implemented.
    """
    if direction == 'Left':
        return idx - 1
    elif direction == 'Right':
        return idx + 1
    elif direction == 'Back':
        return idx - Nx
    elif direction == 'Front':
        return idx + Nx
    elif direction == 'Bottom':
        return idx - (Nx * Ny)
    elif direction == 'Top':
        return idx + (Nx * Ny)
    else:
        raise ValueError("Invalid direction")

def get_vertex_corner_indices(base_idx, Nx, Ny):
    """
    Returns the linear indices of the 8 corners of the cell at base_idx.
    Order matches the fixed retrieval sequence for flag computation.
    """
    Sx = Nx
    Sxy = Nx * Ny
    return [
        base_idx,
        base_idx + 1,
        base_idx + 1 + Sx,
        base_idx + Sx,
        base_idx + Sxy,
        base_idx + 1 + Sxy,
        base_idx + 1 + Sx + Sxy,
        base_idx + Sx + Sxy
    ]

def compute_vertex_position(cell_idx_3d, vertex_offset, voxel_size):
    """
    Computes the physical 3D position of a vertex.
    cell_idx_3d: tuple (i, j, k)
    vertex_offset: tuple (ox, oy, oz)
    voxel_size: tuple (vx, vy, vz)
    """
    x = voxel_size[0] * (cell_idx_3d[0] + vertex_offset[0])
    y = voxel_size[1] * (cell_idx_3d[1] + vertex_offset[1])
    z = voxel_size[2] * (cell_idx_3d[2] + vertex_offset[2])
    return (x, y, z)
```

**Parameters and Edge Cases**
*   **Bounds Checking:** The accessor methods assume the caller performs bounds checking before accessing cells or vertices. No internal clamping or boundary validation is implemented in `getCell` or neighbor calculations [S1, unofficial].
*   **Precision:** Vertex positions use floating-point arithmetic for offsets. Integer indices must fit within the array size limits. [G] (Standard implementation constraint)
*   **Memory Layout:** The array is contiguous. Strides are constant based on grid dimensions. [S1, unofficial]

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** No internal boundary checks are implemented; the caller must handle bounds validation [S1, unofficial].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The Multi-Material Cell Map indexing scheme is used in the SurfaceNet multi-material implementation by Sarah Frisken [S1, unofficial]. It provides the foundational data structure for storing cell flags, material labels, and vertex offsets in a 3D grid, enabling the generation of multi-material surfaces [S1, unofficial].

## Sources
[S1] sarahfrisken/surfaceNets-multi-material, https://github.com/sarahfrisken/surfaceNets-multi-material, fetched 2026-10-27 (unofficial)
