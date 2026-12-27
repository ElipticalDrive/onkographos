# GridParams Computation from Atoms

Also called: Grid Parameter Calculation, GridParams Computation

## Overview
Computes grid parameters (bounds, dimensions, spacing) from a set of atoms, applying padding and alignment rules [S1, unofficial].

## How it works
**Inputs:**
- `atoms`: List of atom objects with `position` (x, y, z) and `radius` [S1, unofficial].
- `probe`: Probe radius (float) [S1, unofficial].
- `grid`: Grid spacing (float) [S1, unofficial].

**Outputs:**
- `GridParams` struct containing `min_bound` (Vec3), `max_bound` (Vec3), `dimensions` (Vec3), `spacing` (float) [S1, unofficial].
- Returns `None` if validation fails [S1, unofficial].

**Constants:**
- `MAX_VDW = 2.0` [S1, unofficial].
- `MAX_GRID_VOXELS = 2^31 - 1` (i32::MAX) [S1, unofficial].

**Data Structures:**
- `Vec3`: 3D vector with `x`, `y`, `z` fields [G].
- `GridParams`: Struct with `min_bound`, `max_bound`, `dimensions`, `spacing` [G].

**Steps:**
1. **Validate Inputs:** Return `None` if `probe` is not finite or negative, or `grid` is not finite or non-positive [S1, unofficial].
2. **Iterate Atoms:** Skip atoms with non-finite coordinates, `radius <= 0`, or `radius >= 100.0`. Track `min_x`, `max_x`, `min_y`, `max_y`, `min_z`, `max_z` [S1, unofficial].
3. **Count Atoms:** Return `None` if fewer than 3 atoms are counted [S1, unofficial].
4. **Initial Padding:** Calculate `padding_factor = MAX_VDW + probe + 2 * grid`. Align `min_bound` down and `max_bound` up to `4*grid` boundaries [S1, unofficial].
5. **Safety Cells:** Calculate `safety_cells = ceil(probe / grid) + 2`. If `safety_cells > 0`, add `safety_cells * grid` to all bounds [S1, unofficial].
6. **Dimensions:** Calculate dimensions using `calculate_dimension` for each axis [S1, unofficial].
7. **Overflow Check:** Return `None` if `total_voxels == 0` or `total_voxels > MAX_GRID_VOXELS` [S1, unofficial].

**Formulas:**
- **Alignment Down:** `aligned = floor((value / (4*grid)) - 1) * 4*grid`. The implementation uses truncation towards zero for negative factors, which acts as floor for positive values, but subtracts 1 before casting [S1, unofficial].
- **Alignment Up:** `aligned = floor((value / (4*grid)) + 1) * 4*grid`. The implementation casts `(factor + 1.0)` to an integer, which truncates and effectively computes `floor(factor + 1)` [S1, unofficial].
- **Dimension Calculation:** `len = ceil((span / 4.0) + 1.0) * 4`. The implementation computes `(((span / 4.0) + 1.0).ceil()) * 4` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_grid_params(atoms, probe, grid):
    if not math.isfinite(probe) or probe < 0 or not math.isfinite(grid) or grid <= 0:
        return None

    min_x, max_x = math.inf, -math.inf
    min_y, max_y = math.inf, -math.inf
    min_z, max_z = math.inf, -math.inf
    count = 0

    for atom in atoms:
        pos = atom.position
        radius = atom.radius
        if not (math.isfinite(pos.x) and math.isfinite(pos.y) and math.isfinite(pos.z)):
            continue
        if radius <= 0 or radius >= 100.0:
            continue

        min_x = min(min_x, pos.x)
        max_x = max(max_x, pos.x)
        min_y = min(min_y, pos.y)
        max_y = max(max_y, pos.y)
        min_z = min(min_z, pos.z)
        max_z = max(max_z, pos.z)
        count += 1

    if count < 3:
        return None

    max_vdw = 2.0
    padding_factor = max_vdw + probe + 2 * grid

    aligned_min_x = math.floor((min_x / (4 * grid)) - 1) * 4 * grid
    aligned_min_y = math.floor((min_y / (4 * grid)) - 1) * 4 * grid
    aligned_min_z = math.floor((min_z / (4 * grid)) - 1) * 4 * grid

    aligned_max_x = math.floor((max_x / (4 * grid)) + 1) * 4 * grid
    aligned_max_y = math.floor((max_y / (4 * grid)) + 1) * 4 * grid
    aligned_max_z = math.floor((max_z / (4 * grid)) + 1) * 4 * grid

    safety_cells = math.ceil(probe / grid) + 2
    if safety_cells > 0:
        safety_padding = safety_cells * grid
        aligned_min_x -= safety_padding
        aligned_max_x += safety_padding
        aligned_min_y -= safety_padding
        aligned_max_y += safety_padding
        aligned_min_z -= safety_padding
        aligned_max_z += safety_padding

    def calculate_dimension(span):
        return math.ceil((span / 4.0) + 1.0) * 4

    dim_x = calculate_dimension(aligned_max_x - aligned_min_x)
    dim_y = calculate_dimension(aligned_max_y - aligned_min_y)
    dim_z = calculate_dimension(aligned_max_z - aligned_min_z)

    total_voxels = dim_x * dim_y * dim_z
    max_grid_voxels = 2**31 - 1

    if total_voxels == 0 or total_voxels > max_grid_voxels:
        return None

    return {
        "min_bound": (aligned_min_x, aligned_min_y, aligned_min_z),
        "max_bound": (aligned_max_x, aligned_max_y, aligned_max_z),
        "dimensions": (dim_x, dim_y, dim_z),
        "spacing": grid
    }
```

## Operating characteristics
- **Time Complexity:** O(N) where N is the number of atoms [G].
- **Memory Complexity:** O(1) auxiliary space [G].

## Background
Originated in the vosslab/vossvolvox-rust project [S1, unofficial].

## Sources
[S1] vosslab/vossvolvox-rust, https://github.com/vosslab/vossvolvox-rust, fetched 2026-11-06 (unofficial)
