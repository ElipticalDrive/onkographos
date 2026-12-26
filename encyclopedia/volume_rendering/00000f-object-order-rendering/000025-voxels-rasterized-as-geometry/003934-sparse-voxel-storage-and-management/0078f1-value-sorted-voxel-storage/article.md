# Value-sorted Voxel Storage

Also called: RenderList Voxel Storage, RenderListEntrys

## Overview
Value-sorted Voxel Storage is a sparse voxel management technique that pre-sorts voxel primitives by their scalar data value to optimize rasterization-based volume rendering [S1, unofficial]. It differs from [Intensity-based Sparse Voxel Storage](1775-intensity-based-sparse-voxel-storage.md) by explicitly grouping voxels into `RenderListEntrys` to eliminate per-pixel comparison checks during projection, leveraging the monotonic property of sorted data for cache coherency [S1, unofficial]. It serves as a foundational storage structure for [Value-Sorted MIP with Voxel List](24136-value-sorted-mip-with-voxel-list.md) [S1, unofficial].

## How it works
**Inputs:** A 3D scalar volume dataset; a set of viewing directions (view-sets) [S1, unofficial].
**Outputs:** A sorted array of `RenderListEntry` structures ready for rasterization [S1, unofficial].

**Data Structures:**
1.  **RenderListEntry:** A structure containing:
    *   `value`: The scalar data value (stored once per group) [S1, unofficial].
    *   `positions`: An array of packed voxel coordinates [S1, unofficial].
2.  **Packed Coordinate:** A 32-bit integer storing voxel $(x, y, z)$ coordinates [S1, unofficial]. The encoding supports volumes up to $2048 \times 2048 \times 1024$ voxels by allocating 11 bits for $x$, 11 bits for $y$, and 10 bits for $z$ [S1, unofficial].

**Steps:**
1.  **Preprocessing (Shadowing Sweep):** Perform a leading voxel sweep to remove voxels occluded by local maxima [S1, unofficial]. For direction-dependent data, execute a second pass opposite to the viewing rays to remove voxels that would be shadowed during rendering [S1, unofficial]. This direction-dependent preprocessing removes approximately three-quarters of all voxels per view-set [S1, unofficial].
2.  **Extraction:** Extract the positions of all remaining relevant voxels from the volume into a temporary array [S1, unofficial].
3.  **Sorting:** Sort the extracted voxels by their data value in linear time [S1, unofficial]. This is achieved using histogram-based sorting, which is efficient due to the limited range of possible data values [S1, unofficial].
4.  **Grouping:** Iterate through the sorted array and group consecutive voxels with identical data values into a single `RenderListEntry` [S1, unofficial]. Store the common data value once in the entry and append the packed coordinates of the grouped voxels to its position list [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class RenderListEntry:
    def __init__(self, value, positions):
        self.value = value
        self.positions = positions

def pack_coord(x, y, z):
    # 2048x2048x1024 requires 11+11+10 bits
    return (x << 21) | (y << 11) | z

def build_value_sorted_storage(volume, view_directions):
    # Step 1: Preprocessing (Shadowing Sweep)
    # The source describes a leading voxel sweep and a second pass opposite to viewing rays.
    # Exact sweep logic is not detailed in the sources.
    valid_voxels = perform_shadowing_sweep(volume, view_directions) # [Comment: Implementation not provided in sources]

    # Step 2: Extraction
    voxel_list = []
    for x, y, z in valid_voxels:
        val = volume[x, y, z]
        packed_coord = pack_coord(x, y, z)
        voxel_list.append((val, packed_coord))

    # Step 3: Sorting (Histogram-based)
    if not voxel_list:
        return []
    min_val = min(v[0] for v in voxel_list)
    max_val = max(v[0] for v in voxel_list)
    buckets = [[] for _ in range(max_val - min_val + 1)]
    for val, pos in voxel_list:
        buckets[val - min_val].append((val, pos))
    sorted_voxels = []
    for bucket in buckets:
        sorted_voxels.extend(bucket)

    # Step 4: Grouping into RenderListEntrys
    render_list = []
    if not sorted_voxels:
        return render_list

    current_val = sorted_voxels[0][0]
    current_positions = [sorted_voxels[0][1]]

    for val, pos in sorted_voxels[1:]:
        if val == current_val:
            current_positions.append(pos)
        else:
            render_list.append(RenderListEntry(value=current_val, positions=current_positions))
            current_val = val
            current_positions = [pos]

    render_list.append(RenderListEntry(value=current_val, positions=current_positions))
    return render_list
```

**Parameters:**
*   **Coordinate Bit Packing:** 32 bits. Supports max dimensions $2048 \times 2048 \times 1024$ [S1, unofficial].
*   **Sorting Algorithm:** Histogram sort. Requires limited data value range [S1, unofficial].

**Edge Cases:**
*   **Empty Volumes:** The algorithm must handle cases where no voxels are valid after preprocessing [G].
*   **Data Value Range:** Histogram sorting efficiency depends on the range of scalar values [S1, unofficial]. Histogram sorting requires a limited range of possible data values to maintain linear time complexity [S1, unofficial].

## Subtopics

### [Value-Sorted MIP with Voxel List](24136-value-sorted-mip-with-voxel-list.md)
Extends this storage method to Max Intensity Projection (MIP) by leveraging the sorted order to eliminate per-pixel comparisons during rasterization. Choose this when rendering MIPs with high performance requirements on low-end hardware.

## Operating characteristics
*   **Time Complexity:** Sorting is linear $O(N)$ with respect to the number of voxels, assuming a bounded data value range for histogram sorting [S1, unofficial].
*   **Memory Complexity:**
    *   For direction-independent data, storage size is 0.8 to 1.5 times the original data volume [S1, unofficial].
    *   For direction-dependent data, total storage is 12 times the original volume cost [S1, unofficial].
*   **Performance:** Performance gains are achieved through histogram-based sorting, coordinate packing, and direction-dependent preprocessing which removes approximately three-quarters of voxels per view-set [S1, unofficial].
*   **Limitations:** Storage overhead can be high for direction-dependent data (12x) [S1, unofficial]. The method assumes a limited range of data values for efficient sorting [S1, unofficial].

## Background
Originated in research on real-time volume visualization on low-end hardware [S1, unofficial]. The method utilizes histogram-based sorting and specific preprocessing sweeps to optimize voxel rasterization [S1, unofficial].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
