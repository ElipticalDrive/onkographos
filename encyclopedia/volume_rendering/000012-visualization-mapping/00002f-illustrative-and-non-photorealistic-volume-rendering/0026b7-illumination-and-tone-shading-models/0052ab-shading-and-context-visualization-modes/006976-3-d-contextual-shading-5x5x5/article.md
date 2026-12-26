# 3-D Contextual Shading (5x5x5)
Also called: 5x5x5 Contextual Shading Method
## Overview
3-D Contextual Shading (5x5x5) computes surface normals from a 5x5x5 voxel neighborhood to generate non-photorealistic shading for volume rendering [S1, unofficial]. It improves upon the 3x3x3 contextual shading method by using a larger context to capture smoother surface inclinations, while systematically eliminating interior and redundant voxel entries to reduce the lookup table size to fewer than 1,000 effective combinations [S1, unofficial].
## How it works
### Inputs and outputs
- **Input**: A binary 3D voxel grid $V$ where each voxel is occupied (surface) or unoccupied (background), and the coordinates $(x_c, y_c, z_c)$ of a central surface voxel [S1, unofficial].
- **Output**: A surface normal vector $\mathbf{n}$ for the central voxel, used for illumination calculations [S1, unofficial].

### Data structures
- **Voxel Grid**: Binary occupancy grid [S1, unofficial].
- **Lookup Table (LUT)**: Maps a reduced set of pattern indices to precomputed normal vectors for each orthogonal plane [S1, unofficial].

### Steps
1. **Define Neighborhood**: Consider the 5x5x5 neighborhood centered at $(x_c, y_c, z_c)$ and divide it into three orthogonal planes (e.g., XY, YZ, XZ) [S1, unofficial].
2. **Identify Open Directions**: Determine the "open direction(s)" of the central voxel by checking if it is a border point in the global grid [S1, unofficial]. A direction (North/South, East/West, Front/Back) is open if the central voxel has an unoccupied neighbor in that direction but not in the opposite direction [S1, unofficial]. If both opposite directions are border points, neither is open [S1, unofficial].
3. **Plane Contribution Check**: For each orthogonal plane, examine the 4 direct neighbors of the center voxel in that plane [S1, unofficial]. If all 4 direct neighbors are occupied, check the 4 indirect neighbors (sharing only a corner with the center) [S1, unofficial]. If all 4 indirect neighbors are also occupied, the plane contributes nothing to the normal and is skipped [S1, unofficial].
4. **Column Traversal**: For each open direction, divide the corresponding 5x5 plane into five 5x1 columns parallel to that direction [S1, unofficial]. Traverse each column starting from the open direction toward the center to find the first surface voxel encountered [S1, unofficial].
5. **Pattern Encoding**: Record the position of the first surface voxel in each of the 5 columns, or a null state if none exists [S1, unofficial]. This yields $6^5 = 7,776$ raw patterns [S1, unofficial].
6. **Pattern Reduction**: Since the center voxel lies on the surface, the first surface voxel in the center column cannot be located beyond the center voxel, halving the possibilities for that column [S1, unofficial]. Additionally, if the second or fourth column contains no surface voxel, the surface is parallel to the column length; any surface voxels in the first or fifth column are neglected [S1, unofficial]. This reduces effective combinations to fewer than 1,000 [S1, unofficial].
7. **Normal Retrieval**: Map the reduced pattern to an entry in the LUT to retrieve a plane-specific normal vector $\mathbf{n}_{plane}$ [S1, unofficial].
8. **Combination**: Sum the normal vectors from the three orthogonal planes and normalize the result: $\mathbf{n} = \frac{\mathbf{n}_{XY} + \mathbf{n}_{YZ} + \mathbf{n}_{XZ}}{\|\mathbf{n}_{XY} + \mathbf{n}_{YZ} + \mathbf{n}_{XZ}\|}$ [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_normal_5x5x5(voxel_grid, center):
    """Computes surface normal using 5x5x5 contextual shading."""
    x, y, z = center
    plane_normals = []

    # Process X, Y, Z axes
    for axis_idx, axis_name in enumerate(['X', 'Y', 'Z']):
        # 1. Identify open direction
        # Check +axis (steps 1, 2)
        pos_unocc = any(not safe_get(voxel_grid, x, y, z, axis_idx, step) for step in (1, 2))
        # Check -axis (steps 1, 2)
        neg_unocc = any(not safe_get(voxel_grid, x, y, z, axis_idx, -step) for step in (1, 2))

        if pos_unocc and not neg_unocc:
            open_dir = 1
        elif neg_unocc and not pos_unocc:
            open_dir = -1
        else:
            continue

        # 2. Plane contribution check
        # Direct neighbors in plane
        direct_ok = False
        for d1 in (-1, 0, 1):
            for d2 in (-1, 0, 1):
                if d1 == 0 and d2 == 0: continue
                if not safe_get(voxel_grid, x, y, z, axis_idx, 0, d1, d2):
                    direct_ok = True
                    break
            if direct_ok: break

        if not direct_ok:
            # Indirect neighbors (diagonals)
            indirect_ok = False
            for d1 in (-1, 1):
                for d2 in (-1, 1):
                    if not safe_get(voxel_grid, x, y, z, axis_idx, 0, d1, d2):
                        indirect_ok = True
                        break
                if indirect_ok: break
            if not indirect_ok:
                continue # Plane contributes nothing

        # 3. Column traversal
        pattern = []
        for col_idx in range(5):
            # Column offset in the first plane dimension
            p1 = col_idx - 2
            p2 = 0
            found_step = 5  # 5 indicates no surface voxel

            # Traverse from open_dir towards center
            for step in range(5):
                if safe_get(voxel_grid, x, y, z, axis_idx, open_dir * (2 - step), p1, p2):
                    found_step = step
                    break

            pattern.append(found_step)

        # Apply reduction rules
        # Center column (col_idx == 2) cannot have surface beyond center
        if pattern[2] > 2:
            pattern[2] = 2
        # Parallel surface elimination
        if pattern[1] == 5:
            pattern[0] = 5
        if pattern[3] == 5:
            pattern[4] = 5

        # 4. Lookup normal from LUT
        # LUT maps reduced pattern tuple to a 3D vector [G]
        n_plane = lookup_normal_from_lut(tuple(pattern))
        plane_normals.append(n_plane)

    if not plane_normals:
        return [0.0, 0.0, 0.0] # Fallback [G]

    # Combine normals
    total = [sum(v) for v in zip(*plane_normals)]
    mag = (total[0]**2 + total[1]**2 + total[2]**2)**0.5
    if mag == 0: return [0.0, 0.0, 0.0]
    return [v / mag for v in total]

def safe_get(grid, x, y, z, axis_idx, offset_axis, offset_1=0, offset_2=0):
    """Returns True if voxel is occupied, False if unoccupied or out of bounds."""
    coords = [x, y, z]
    coords[axis_idx] += offset_axis
    coords[(axis_idx + 1) % 3] += offset_1
    coords[(axis_idx + 2) % 3] += offset_2
    if not (0 <= coords[0] < len(grid) and 0 <= coords[1] < len(grid[0]) and 0 <= coords[2] < len(grid[0][0])):
        return False
    return grid[coords[0]][coords[1]][coords[2]]

def lookup_normal_from_lut(pattern):
    """Returns a 3D vector based on the reduced pattern index. Implementation depends on precomputed LUT [G]."""
    return [0.1, 0.1, 0.1]
```

### Parameters
- **Neighborhood Size**: 5x5x5 [S1, unofficial].
- **Effective LUT Size**: Fewer than 1,000 entries [S1, unofficial].

### Edge cases and pitfalls
- **No Open Directions**: If the central voxel is surrounded by occupied voxels in all 6 cardinal directions, no open direction is found. The method fails to determine a normal from context alone; a fallback strategy is required [G].
- **Boundary Conditions**: Voxels near the edge of the volume grid do not have a full 5x5x5 neighborhood. Boundary handling (e.g., padding, clamping, or treating out-of-bounds as unoccupied) must be defined [G].
- **Precision/Noise**: The method relies on binary occupancy. Noise in the voxelization process can lead to incorrect border detection. The source notes that fuzzy objects were generated by applying 3x3x3 and 5x5x5 Gaussian filtering to the original binary object [S1, unofficial].
- **Degenerate Input**: If the surface is extremely thin or has complex topology, the "first surface voxel" logic must be applied consistently to avoid discontinuities [G].
## Operating characteristics
- **Time Complexity**: O(1) per voxel after LUT construction, with a higher constant factor than the 3x3x3 method due to the 125-voxel neighborhood and column traversal [G].
- **Memory Complexity**: The LUT requires fewer than 1,000 entries [S1, unofficial].
- **Measured Performance**: Compared to a polygon model, the method yields a mean error of 0.0376 and a standard deviation of 0.0573 [S1, unofficial].
- **Strengths**: Captures smoother surface inclinations than the 3x3x3 method due to its larger context; lookup table size remains manageable via systematic pattern reduction [S1, unofficial].
- **Limitations**: Higher computational cost than 3x3x3; sensitive to voxelization quality; requires explicit handling of degenerate cases [G].
- **When to use**: When smoother non-photorealistic shading is desired and the voxel grid is clean or pre-filtered [S1, unofficial].
- **When not to use**: When computational resources are severely limited (use 3x3x3 or gradient methods) or when the voxel grid is highly noisy without pre-filtering [G].
## Background
The 3-D Contextual Shading (5x5x5) method was developed as an improvement over the 3x3x3 contextual shading method [S1, unofficial]. It was presented in a final report on visualization techniques dated July 1, 1995–September 30, 1997 [S1, unofficial]. The method was compared against polygon models and grayscale gradient shading methods applied with Gaussian filters [S1, unofficial].
## Sources
[S1] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
