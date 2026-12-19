# Sphere-based Empty Space Leaping
Also called: Sphere at empty voxel, Sphere-based Empty Voxel Navigation
## Overview
A technique that places a sphere at every empty voxel position, where the sphere radius indicates the distance to the closest non-empty voxel, used for navigation inside hollow volumetric objects [S1, unofficial][S2, book]. It reduces a ray's space traversal to just a few hops until a boundary wall is reached [S1, unofficial][S2, book]. Proposed by Wan as a view-sensitive extension of proximity clouds, it specifically targets hollow structures like those encountered in virtual colonoscopy [S1, unofficial][S2, book].
## How it works
**Inputs:**
- Ray origin $O$ and normalized direction $D$ [G].
- Empty Voxel Map: a 3D grid storing the radius $r$ of the largest empty sphere centered at each voxel [S1, unofficial][S2, book].
- Volume bounds and voxel size [G].

**Outputs:**
- The ray position where it intersects a non-empty voxel or exits the volume [G].

**Data Structures:**
- **Empty Voxel Map**: A 3D array where each entry corresponds to a voxel. If the voxel is empty, the value is $r$, the radius to the nearest non-empty voxel [S1, unofficial][S2, book]. If the voxel is non-empty, the value is $0$ or a negative sentinel [G].

**Steps:**
1. **Initialization**: Start the ray at origin $O$. Determine the initial voxel index containing $O$ [G].
2. **Sphere Query**: Retrieve the sphere radius $r$ from the Empty Voxel Map at the current voxel index [S1, unofficial][S2, book].
3. **Step Calculation**: The step size is exactly $r$. This guarantees the ray advances at least to the sphere boundary without intersecting the current empty region [G].
4. **Ray Advance**: Update the ray origin: $O_{new} = O + r \cdot D$ [G].
5. **Boundary Check**: Determine the voxel index of $O_{new}$. If the index is outside volume bounds, terminate. If the radius at the new index is $0$ (non-empty), terminate the leap and switch to standard sampling. Otherwise, repeat from Step 2 [G].

**Parameters:**
- Sphere radius $r$: Precomputed for each empty voxel [S1, unofficial][S2, book].

**Edge Cases:**
- **Non-empty voxels**: The technique only applies to empty voxels. Rays hitting non-empty voxels must switch to standard sampling or other traversal methods [G].
- **Precision**: Floating-point precision errors may cause the ray to slightly overshoot or undershoot the boundary. A small epsilon should be used for boundary checks [G].
- **Degenerate Input**: If the volume has no empty voxels, the technique is not applicable [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sphere_based_empty_space_leaping(ray_origin, ray_direction, empty_voxel_map, voxel_size, volume_min, volume_max):
    current_pos = list(ray_origin)
    dim_x = len(empty_voxel_map)
    dim_y = len(empty_voxel_map[0])
    dim_z = len(empty_voxel_map[0][0])
    
    while True:
        # Convert world position to integer voxel indices using floor
        voxel_coords = [math.floor((current_pos[i] - volume_min[i]) / voxel_size) for i in range(3)]

        # Check bounds
        if not (0 <= voxel_coords[0] < dim_x and
                0 <= voxel_coords[1] < dim_y and
                0 <= voxel_coords[2] < dim_z):
            break  # Exited volume

        # Get sphere radius for current voxel
        r = empty_voxel_map[voxel_coords[0]][voxel_coords[1]][voxel_coords[2]]

        # If non-empty (radius is 0 or negative), stop leaping
        if r <= 0.0:
            break

        # Advance ray by sphere radius
        current_pos[0] += ray_direction[0] * r
        current_pos[1] += ray_direction[1] * r
        current_pos[2] += ray_direction[2] * r

    return current_pos
```
## Operating characteristics
- **Time Complexity**: Proportional to the number of leaping hops, which is significantly lower than single-voxel traversal in large empty regions [G].
- **Memory Complexity**: Requires one floating-point value per empty voxel for the radius map [G].
- **Strengths**: Efficient for hollow objects with large empty interiors. Reduces traversal steps to a few hops [S1, unofficial][S2, book].
- **Limitations**: Only applicable to empty voxels. Requires precomputation. Not effective for dense or complex internal structures [G].
- **When to use**: Virtual colonoscopy, navigation inside hollow volumetric objects [S1, unofficial][S2, book].
- **When not to use**: Dense volumes, volumes with no empty space, or when memory is constrained [G].
## Background
Proposed by Wan as a view-sensitive extension of proximity clouds [S1, unofficial][S2, book]. It addresses the shortcoming of proximity clouds being insensitive to viewing direction, where rays missing the object are still slowed down [S1, unofficial][S2, book]. It is used for navigation inside hollow volumetric objects, such as in virtual colonoscopy [S1, unofficial][S2, book]. Meissner suggested an algorithm to quickly re-compute the proximity cloud when the transfer function changes [S1, unofficial][S2, book].
## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
