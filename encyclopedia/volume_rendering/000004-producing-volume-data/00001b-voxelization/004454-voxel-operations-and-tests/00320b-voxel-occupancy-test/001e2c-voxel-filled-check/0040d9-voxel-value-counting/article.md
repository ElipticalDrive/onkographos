# Voxel Value Counting
Also called: RegularGrid::countValues
## Overview
Voxel Value Counting iterates over a voxel grid to tally the occurrences of each unique voxel value (fragment ID), explicitly ignoring empty and free voxels [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A voxel grid where each cell stores a value (fragment ID). Values are typically masked integers [S1, unofficial].
- Output: A map or histogram data structure mapping unique unmasked fragment IDs to their integer counts [S1, unofficial].

**Data Structures:**
- Voxel Grid: A 3D array or flattened vector of integers representing the spatial data [G].
- Count Map: A hash map or dense array where keys are fragment IDs and values are counts [G].

**Steps:**
1. Initialize an empty count map.
2. Iterate over all voxels in the grid.
3. If the voxel value is greater than `VOXEL_FREE`, unmask the value and update the count in the map [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def count_voxel_values(grid, VOXEL_FREE):
    counts = {}
    for voxel in grid:
        if voxel > VOXEL_FREE:
            fragment_id = unmask(voxel)
            counts[fragment_id] = counts.get(fragment_id, 0) + 1
    return counts

def unmask(v):
    return v & 0xFFFFFF  # Standard bitwise extraction of ID bits [G]
```

**Parameters:**
- `VOXEL_FREE`: A threshold constant representing the value for empty/free space [S1, unofficial].
- `unmask()`: A function that extracts the actual fragment ID from masked voxel values [S1, unofficial].

**Edge Cases and Pitfalls:**
- Masked Values: Voxel values may be masked [S1, unofficial]. Failing to call `unmask()` before counting will result in incorrect fragment IDs and skewed counts [S1, unofficial].
- Empty Voxels: Voxels with values $\le$ `VOXEL_FREE` must be excluded to avoid counting background noise [S1, unofficial].
## Subtopics

### Volume Calculation via Histogramming
Calculates total occupied volume as the number of unique voxels times a cell's volume [S2, unofficial]. It validates the input voxel array, counts the number of unique voxel rows (if empty, $n=0$; otherwise, uses `unique_rows` with `sort=False` and takes the length), and converts the spacing parameter to a 3-element array $s$ using `as_spacing` [S2, unofficial]. The volume is computed as $V = n \times \prod(s)$, where $n$ is the count of unique voxels and $\prod(s)$ is the product of the spacing components; if spacing is `None`, $\prod(s)$ is $1.0$ [S2, unofficial]. The `spacing` parameter specifies the physical size of a voxel and can be a scalar or length-3 array; without it, the result is a plain voxel count [S2, unofficial].

## Operating characteristics
Time and memory complexity: Not given in the sources [S1, unofficial].
Performance characteristics, strengths, limitations, and usage guidelines: Not given in the sources [S1, unofficial].
## Background
This method is documented in the VoxelFragmentML repository as a voxel processing step for extracting statistical features from 3D shapes [S1, unofficial].
## Sources
[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S2] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
