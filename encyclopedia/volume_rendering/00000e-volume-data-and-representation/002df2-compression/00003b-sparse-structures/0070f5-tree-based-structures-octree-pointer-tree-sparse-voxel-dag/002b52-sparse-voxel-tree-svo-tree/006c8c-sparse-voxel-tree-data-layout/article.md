# Sparse Voxel Tree Data Layout

Also called: Tree class, bit-packed voxel grid

## Overview
This method defines the memory layout for the leaf-level occupancy and color data of a Sparse Voxel Octree (SVO) [S1, unofficial]. It packs 8 voxels along the x-axis into a single byte to reduce memory overhead compared to uncompressed grids [S1, unofficial].

## How it works
**Inputs:** Grid dimensions `sx`, `sy`, `sz` and an optional boolean `usecolor` [S1, unofficial].

**Outputs:** Three byte arrays: `voxel` for occupancy, and `voxel_col1` and `voxel_col2` for color channels when `usecolor` is true [S1, unofficial].

**Data Structures:** Each array has size `(sx / 8) * sy * sz` bytes [S1, unofficial]. Each byte stores 8 voxels along the x-axis, with the bit index within the byte corresponding to `i & 7` [S1, unofficial].

**Initialization Steps:**
1. Compute stride `sxy = sx * sy` [S1, unofficial].
2. Compute byte count `N = (sx / 8) * sy * sz` [S1, unofficial].
3. Allocate `voxel` of size `N` and zero it [S1, unofficial].
4. If `usecolor` is true, allocate `voxel_col1` and `voxel_col2` of size `N` and zero them [S1, unofficial].
5. If `usecolor` is false, set `voxel_col1` and `voxel_col2` pointers to null [S1, unofficial].

**Access Formula:** Voxel `(i, j, k)` maps to bit `(i & 7)` in byte `(i + j * sx + k * sxy) >> 3` [S1, unofficial].

**Setting a Voxel:** `voxel[(i + j * sx + k * sxy) >> 3] |= (1 << (i & 7))` [S1, unofficial].

**Edge Cases:** The layout assumes `sx` is a multiple of 8 for the `(sx / 8)` division to yield an integer byte count [G]. Coordinates must satisfy `0 <= i < sx`, `0 <= j < sy`, `0 <= k < sz` [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def init_svo_layout(sx, sy, sz, usecolor):
    sxy = sx * sy
    num_bytes = (sx // 8) * sy * sz
    voxel = [0] * num_bytes
    voxel_col1 = None
    voxel_col2 = None
    if usecolor:
        voxel_col1 = [0] * num_bytes
        voxel_col2 = [0] * num_bytes
    return {
        'voxel': voxel,
        'voxel_col1': voxel_col1,
        'voxel_col2': voxel_col2,
        'sx': sx,
        'sy': sy,
        'sz': sz,
        'sxy': sxy,
        'num_bytes': num_bytes
    }

def set_voxel(layout, i, j, k, occupied=True):
    sxy = layout['sxy']
    idx = (i + j * layout['sx'] + k * sxy) >> 3
    mask = 1 << (i & 7)
    if occupied:
        layout['voxel'][idx] |= mask
    else:
        layout['voxel'][idx] &= ~mask
    # Color setting logic is not specified in sources [S1, unofficial]
```

## Subtopics

### [Voxel Generation: Sphere, Cube, Branch, Tree](21258-voxel-generation-sphere-cube-branch-tree.md)
This method defines a set of procedural voxelization routines used to populate a sparse voxel octree (SVO) data structure with occupancy and color data. It provides specific algorithms for generating spherical, cubical, and hierarchical branching/tree structures directly into a voxel grid. It is distinct from general-purpose marching cubes or ray-marching voxelizers by operating as a direct bit-setting rasterizer on a pre-allocated grid, optimized for the specific memory layout of the SVO tree described in [Sparse Voxel Tree Data Layout](21134-sparse-voxel-tree-data-layout.md).

## Operating characteristics
Memory usage scales linearly with the bounding box volume, requiring `(sx / 8) * sy * sz` bytes for occupancy and up to twice that for color channels [S1, unofficial]. Not given in the sources.

## Background
The layout is described in the unofficial repository [sp4cerat/Sparse-Voxel-Octree-Raycasting](https://github.com/sp4cerat/Sparse-Voxel-Octree-Raycasting) [S1, unofficial]. It represents a common implementation detail in early SVO raycasting engines, optimizing the leaf node storage for efficient bitwise ray traversal.

## Sources
[S1] sp4cerat/Sparse-Voxel-Octree-Raycasting, https://github.com/sp4cerat/Sparse-Voxel-Octree-Raycasting, fetched 2026-10-24 (unofficial)
