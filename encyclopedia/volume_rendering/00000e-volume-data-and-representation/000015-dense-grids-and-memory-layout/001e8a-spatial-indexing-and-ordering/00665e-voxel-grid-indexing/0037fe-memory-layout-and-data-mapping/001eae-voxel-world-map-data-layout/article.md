# Voxel World Map Data Layout
Also called: 3D Voxel Array, 3D Voxel Grid Flattened to 1D Array, Row-Major Z-Y-X Voxel Layout, Voxel Grid Data Structure & Indexing

## Overview
This method represents world geometry as a discrete 3D grid of integers, where a value of 0 denotes empty space and non-zero values denote solid voxels or texture indices [S1, unofficial]. It maps 3D voxel coordinates to a contiguous 1D array using a specific row-major flattening order [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   The input consists of grid dimensions `MAP_WIDTH` and `MAP_HEIGHT`, along with a depth dimension `MAP_DEPTH` that is implied by the total array size or defined separately [S1, unofficial].
*   The output is a 1D integer array of size `MAP_WIDTH * MAP_HEIGHT * MAP_DEPTH` [S1, unofficial].

**Data Structures:**
*   The grid is stored as a flat 1D array of integers [S1, unofficial].

**Indexing Formula:**
The linear index $idx$ for a voxel at coordinates $(x, y, z)$ is:
$$idx(x, y, z) = y \cdot (MAP\_WIDTH \cdot MAP\_HEIGHT) + z \cdot MAP\_WIDTH + x$$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_index(x, y, z, map_width, map_height, map_depth):
    return y * (map_width * map_height) + z * map_width + x

def set_voxel(grid, x, y, z, value, map_width, map_height, map_depth):
    if not (0 <= x < map_width and 0 <= y < map_height and 0 <= z < map_depth):
        raise IndexError("Coordinates out of bounds")
    idx = compute_index(x, y, z, map_width, map_height, map_depth)
    grid[idx] = value

def get_voxel(grid, x, y, z, map_width, map_height, map_depth):
    if not (0 <= x < map_width and 0 <= y < map_height and 0 <= z < map_depth):
        raise IndexError("Coordinates out of bounds")
    idx = compute_index(x, y, z, map_width, map_height, map_depth)
    return grid[idx]
```

**Edge Cases and Pitfalls:**
*   Grid dimensions must be at least 1 in each axis, and invalid dimensions default to a 1x1x1 grid while logging a warning [S2, unofficial].
*   The integer size (e.g., 32-bit vs 64-bit) is not specified [Not given in the sources].
*   Boundary checks are required to prevent out-of-bounds memory access [G].

## Subtopics

### [Nav2 Voxel Grid](20648-nav2-voxel-grid.md)
The Nav2 Voxel Grid is an efficient 3D spatial indexing structure designed for robotics navigation, specifically serving as the backend for the Voxel Layer in `nav2_costmap_2d`. It solves the problem of representing 3D occupancy data with minimal memory overhead by mapping a 3D world onto a 2D array of pointers, where each pointer manages a vertical column of voxels. It distinguishes itself from general-purpose 3D grids by relying on bitwise integer operations to achieve raytracing and cell marking performance comparable to standard 2D structures, making it significantly faster than most 3D structures. Choose it when minimal memory overhead and high performance for 3D occupancy data are required in robotics navigation.

## Operating characteristics
The sources do not specify time or memory complexity, measured performance, scaling, strengths, limitations, or usage recommendations [Not given in the sources].

## Background
This layout is used in the DJayalath/RayTracingEngine [S1, unofficial].

## Sources
[S1] DJayalath/RayTracingEngine, https://github.com/DJayalath/RayTracingEngine, fetched 2026-10-24 (unofficial)
[S2] GameDevTecnico/cubos, https://github.com/GameDevTecnico/cubos, fetched 2026-10-27 (unofficial)
