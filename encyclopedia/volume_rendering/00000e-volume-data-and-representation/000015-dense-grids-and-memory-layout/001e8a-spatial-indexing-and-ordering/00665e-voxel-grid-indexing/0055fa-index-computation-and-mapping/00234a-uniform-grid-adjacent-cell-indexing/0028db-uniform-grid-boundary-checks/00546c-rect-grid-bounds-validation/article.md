# Rect-Grid Bounds Validation

Also called: Monotonic bounds

## Overview
Rect-grid bounds validation ensures that the spatial extent of a voxel grid is well-defined and suitable for subsequent indexing or cropping operations [S1, unofficial]. It solves the problem of invalid grid definitions where bounds are non-monotonic, incorrectly sized, or touch the absolute grid boundary in a way that prevents padding [S1, unofficial][S2, unofficial]. It is distinguished from general [Boundary Handling](23159-boundary-handling.md) by its focus on the structural integrity of the bounds array itself rather than the interpolation or sampling behavior at the edges [G].

## How it works
**Inputs and Outputs:**
- Input: A rect-grid bounds array `B` of size `dims + 1` (where `dims` is the dimensionality, typically 3), representing the spatial extent [S1, unofficial].
- Output: A boolean status indicating validity, or an error if validation fails [S1, unofficial].

**Data Structures:**
- `B`: A flat array of floating-point numbers of length `dims + 1` [S1, unofficial].
- `occupied_bounds`: A structure containing `min` and `max` coordinate tuples, `grid_size`, `shifts`, and a sparse data container `data` with an `iter_ones()` method [S2, unofficial].

**Numbered Steps:**
1. **Size Check**: Verify that the length of `B` is exactly `dims + 1`. If not, return an error [S1, unofficial].
2. **Monotonicity Check**: Verify that $B[i] < B[i+1]$ for all $i \in [0, \text{dims}-1]$. If any $B[i] \ge B[i+1]$, return an error [S1, unofficial].
3. **Occupied Bounds Validation**: If cropping is requested, retrieve occupied bounds. If empty, return an error [S2, unofficial]. Check if any minimum coordinate is exactly 0. If so, return an error stating "occupied volume touches the grid boundary and cannot be padded" [S2, unofficial].
4. **Crop Parameter Calculation**: Calculate $\text{crop\_min}_k = \text{minimum}_k - 1$ and $\text{crop\_max}_k = \text{maximum}_k + 1$ for each axis $k$ [S2, unofficial].
5. **Grid Construction**: Calculate new dimensions using `aligned_crop_dimension` for each axis [S2, unofficial]. Create a new grid with these dimensions and the original `grid_size` [S2, unofficial].
6. **Shift Calculation**: Set cropped shifts using `mul_add` logic: $\text{shift}_k = \text{crop\_min}_k \times \text{grid\_size}_k + \text{grid\_shift}_k$ [S2, unofficial].
7. **Voxel Mapping**: Iterate over `grid.data.iter_ones()`. Convert each linear index to $(i, j, k)$. Set the voxel in the new grid at $(i - \text{crop\_min}_0, j - \text{crop\_min}_1, k - \text{crop\_min}_2)$ to true [S2, unofficial].

**Formulas:**
- Monotonicity: $B[i] < B[i+1] \quad \forall i \in [0, \text{dims}-1]$
- Crop Bounds: $\text{crop\_min}_k = \text{minimum}_k - 1, \quad \text{crop\_max}_k = \text{maximum}_k + 1$
- Shift: $\text{shift}_k = \text{crop\_min}_k \times \text{grid\_size}_k + \text{grid\_shift}_k$

**Parameters:**
- `dims`: Dimensionality of the grid (e.g., 3) [S1, unofficial].
- `grid_size`: Physical size of a single voxel along each axis [S2, unofficial].
- `grid_shift`: Base offset for each axis, used in the `mul_add` shift calculation [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Precision**: Floating-point comparisons for monotonicity must use strict inequality. Equal bounds imply zero volume in that dimension, which is invalid [S1, unofficial].
- **Boundary Touch**: A minimum coordinate of exactly 0 prevents padding because it would require negative indices or conflict with the defined grid boundary [S2, unofficial].
- **Empty Grid**: An empty occupied bounds set must be caught immediately to prevent undefined behavior during cropping [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def validate_rect_grid_bounds(bounds, dims, occupied_bounds=None):
    # Step 1: Size Check
    if len(bounds) != dims + 1:
        raise ValueError("Bounds size must be dims + 1")
    # Step 2: Monotonicity Check
    for i in range(dims):
        if bounds[i] >= bounds[i+1]:
            raise ValueError("Bounds must be monotonically increasing")
    # Steps 3-7: Occupied Bounds Validation and Cropping
    if occupied_bounds is not None:
        min_coords = occupied_bounds.min
        max_coords = occupied_bounds.max
        # Step 3: Empty check
        if min_coords is None or max_coords is None:
            raise ValueError("Occupied bounds are empty")
        # Step 3: Boundary touch check
        for coord in min_coords:
            if coord == 0:
                raise ValueError("Occupied volume touches the grid boundary and cannot be padded")
        # Step 4: Crop parameters
        crop_min = [min_coords[k] - 1 for k in range(dims)]
        crop_max = [max_coords[k] + 1 for k in range(dims)]
        # Step 5: Grid construction
        new_dims = [aligned_crop_dimension(crop_min[k], crop_max[k]) for k in range(dims)]
        new_grid = {"dimensions": new_dims, "grid_size": occupied_bounds.grid_size, "shifts": [0.0]*dims, "voxels": {}}
        # Step 6: Shift calculation
        for k in range(dims):
            new_grid["shifts"][k] = crop_min[k] * new_grid["grid_size"][k] + occupied_bounds.shifts[k]
        # Step 7: Voxel mapping
        for index in occupied_bounds.data.iter_ones():
            ijk = index_to_ijk(index, new_dims)
            new_i = ijk[0] - crop_min[0]
            new_j = ijk[1] - crop_min[1]
            new_k = ijk[2] - crop_min[2]
            new_grid["voxels"][(new_i, new_j, new_k)] = True
    return True

def aligned_crop_dimension(crop_min, crop_max, alignment=8):
    # Standard block alignment for hardware-friendly memory layouts [G]
    return ((crop_max - crop_min + alignment - 1) // alignment) * alignment

def index_to_ijk(index, dims):
    # Convert linear index to multi-dimensional coordinates (row-major) [G]
    ijk = [0] * dims
    for d in range(dims - 1, -1, -1):
        stride = 1
        for j in range(d + 1, dims):
            stride *= 8
        ijk[d] = index // stride
        index %= stride
    return ijk
```

## Subtopics

### Crop Occupied Grid
A variant that uses the validated bounds to create a smaller, tightly packed grid around the occupied data. It calculates `crop_min` and `crop_max` by expanding the occupied bounds by 1 unit, ensures no minimum coordinate is 0 (to allow padding), and constructs a new grid with aligned dimensions. It iterates over the original occupied data and maps indices to the new grid [S2, unofficial].

## Operating characteristics
- **Time Complexity**: $O(D)$ for bounds validation, where $D$ is the dimensionality. $O(N)$ for cropping, where $N$ is the number of occupied voxels [S2, unofficial].
- **Memory Complexity**: $O(1)$ for validation. $O(N')$ for cropping, where $N'$ is the number of voxels in the new cropped grid [S2, unofficial].
- **Strengths**: Prevents invalid grid states that would cause crashes or incorrect sampling later [G].
- **Limitations**: Requires pre-computation of occupied bounds for the cropping variant [S2, unofficial].

## Background
This method is part of the voxel grid indexing and boundary checking infrastructure in modern volume rendering pipelines. The "monotonic bounds" constraint is a specific requirement found in implementations like `simplnx` [S1, unofficial]. The cropping variant is implemented in the `vosslab/vossvolvox-rust` library [S2, unofficial]. Origin and historical development are not given in the sources.

## Sources
[S1] FILT: Voxelize Point Cloud, https://github.com/BlueQuartzSoftware/simplnx/pull/1724, fetched 2026-10-27 (unofficial)
[S2] vosslab/vossvolvox-rust, https://github.com/vosslab/vossvolvox-rust, fetched 2026-11-06 (unofficial)
