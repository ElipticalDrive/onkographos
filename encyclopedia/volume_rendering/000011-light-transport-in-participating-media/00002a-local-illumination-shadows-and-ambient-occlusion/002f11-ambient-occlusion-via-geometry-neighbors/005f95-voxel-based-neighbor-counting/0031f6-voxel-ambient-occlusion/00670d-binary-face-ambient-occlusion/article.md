# Binary Face Ambient Occlusion

Also called: Neighbor Void Check AO, Voxel AO

## Overview
Binary Face Ambient Occlusion calculates the ambient occlusion for a voxel face by checking the void status of its eight neighboring voxels in the plane parallel to the face [S1, unofficial]. It approximates local light blockage in voxel-based scenes using a fixed set of neighbor checks [S1, unofficial].

## How it works
**Inputs:**
- `local_pos`: A tuple `(x, y, z)` representing the integer coordinates of the voxel face center [S1, unofficial].
- `world_pos`: A tuple `(wx, wy, wz)` representing the world-space coordinates passed alongside local coordinates [S1, unofficial].
- `world_voxels`: The voxel grid data structure passed to the lookup function [S1, unofficial].
- `plane`: A string identifier indicating the face orientation: `'X'`, `'Y'`, or `'Z'` [S1, unofficial].

**Outputs:**
- A float value representing the ambient occlusion factor [S1, unofficial]. The source code performs binary void checks but does not explicitly detail the final arithmetic [S1, unofficial]. [G] Standard implementations sum the boolean results and divide by eight to produce a density factor.

**Data Structures:**
- `world_voxels`: The internal layout is not specified in the source [S1, unofficial]. The source assumes a lookup function `is_void` that returns a boolean [S1, unofficial].

**Steps:**
1. Determine the set of eight neighboring voxel centers to check based on the `plane` orientation [S1, unofficial].
2. Calculate the world coordinates for each neighbor by adding the plane-specific offsets to `world_pos` [S1, unofficial].
3. Query the `is_void` function for each neighbor's coordinates [S1, unofficial].
4. Aggregate the boolean results to compute the occlusion factor [S1, unofficial].

**Formulas:**
Let $N$ be the set of eight neighbor offsets relative to the local voxel center [S1, unofficial].
For plane $Y$ (top/bottom):
$$ N_Y = \{ (0,0,-1), (-1,0,-1), (-1,0,0), (-1,0,1), (0,0,1), (1,0,1), (1,0,0), (1,0,-1) \} $$
For plane $X$ (left/right):
$$ N_X = \{ (0,0,-1), (0,-1,-1), (0,-1,0), (0,-1,1), (0,0,1), (0,1,1), (0,1,0), (0,1,-1) \} $$
For plane $Z$ (front/back):
$$ N_Z = \{ (-1,0,0), (-1,-1,0), (0,-1,0), (1,-1,0), (1,0,0), (1,1,0), (0,1,0), (-1,1,0) \} $$
The source code applies these offsets directly to both `local_pos` and `world_pos` during the lookup [S1, unofficial].

**Parameters:**
- Voxel resolution: Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Checks:** The algorithm does not handle out-of-bounds world coordinates [S1, unofficial]. Boundary checks must be implemented inside `is_void` or the caller [S1, unofficial].
- **Void Definition:** The algorithm assumes `is_void` returns a strict boolean [S1, unofficial]. It does not handle partial occupancy or density values directly in the check logic [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_ao(local_pos, world_pos, world_voxels, plane, bounds):
    x, y, z = local_pos
    wx, wy, wz = world_pos
    
    if plane == 'Y':
        offsets = [
            (0, 0, -1), (-1, 0, -1), (-1, 0, 0), (-1, 0, 1),
            (0, 0, 1), (1, 0, 1), (1, 0, 0), (1, 0, -1)
        ]
    elif plane == 'X':
        offsets = [
            (0, 0, -1), (0, -1, -1), (0, -1, 0), (0, -1, 1),
            (0, 0, 1), (0, 1, 1), (0, 1, 0), (0, 1, -1)
        ]
    elif plane == 'Z':
        offsets = [
            (-1, 0, 0), (-1, -1, 0), (0, -1, 0), (1, -1, 0),
            (1, 0, 0), (1, 1, 0), (0, 1, 0), (-1, 1, 0)
        ]
    else:
        raise ValueError("Plane must be 'X', 'Y', or 'Z'")
        
    void_count = 0
    
    for dx, dy, dz in offsets:
        neighbor_local = (x + dx, y + dy, z + dz)
        neighbor_world = (wx + dx, wy + dy, wz + dz)
        
        if is_void(neighbor_local, neighbor_world, world_voxels, bounds):
            void_count += 1
            
    # [G] Standard aggregation: divide void count by 8 to produce a density factor
    return void_count / 8.0

def is_void(local_coords, world_coords, world_voxels, bounds):
    # [G] Boundary check to prevent out-of-bounds access
    if not is_within_bounds(world_coords, bounds):
        return True
    # [G] Lookup occupancy state
    if world_voxels.contains(world_coords):
        return not world_voxels.is_solid(world_coords)
    return True

def is_within_bounds(coords, bounds):
    min_x, max_x, min_y, max_y, min_z, max_z = bounds
    return min_x <= coords[0] <= max_x and min_y <= coords[1] <= max_y and min_z <= coords[2] <= max_z
```

## Subtopics

### Histogram-based Voxel Ambient Occlusion
Details regarding what this sibling is, how it differs from Binary Face Ambient Occlusion, and when to choose it are not given in the sources [S1, unofficial].
[Link](10973-histogram-based-voxel-ambient-occlusion.md)

### Vicinity Occlusion Mapping (VOM)
Details regarding what this sibling is, how it differs from Binary Face Ambient Occlusion, and when to choose it are not given in the sources [S1, unofficial].
[Link](10977-vicinity-occlusion-mapping-vom.md)

### Voxel Culling and Ambient Occlusion
Details regarding what this sibling is, how it differs from Binary Face Ambient Occlusion, and when to choose it are not given in the sources [S1, unofficial].
[Link](17393-voxel-culling-and-ambient-occlusion.md)

## Operating characteristics
- Time complexity: Not given in the sources [S1, unofficial].
- Memory complexity: Not given in the sources [S1, unofficial].
- Performance: Not given in the sources [S1, unofficial].
- Strengths: Not given in the sources [S1, unofficial].
- Limitations: Not given in the sources [S1, unofficial].
- When to use: Not given in the sources [S1, unofficial].
- When not to use: Not given in the sources [S1, unofficial].

## Background
The method originates from the PYVOXEL project, a Python-based procedural world generator [S1, unofficial]. It implements a fixed-neighbor void check for voxel faces [S1, unofficial].

## Sources
[S1] GitHub - Shubhayu15/PYVOXEL-Procedural-World: A Python-based procedural ..., https://github.com/Shubhayu15/PYVOXEL-Procedural-World, fetched 2026-10-29 (unofficial)
