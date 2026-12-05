# Value-Sorted MIP with Voxel List

Also called: MIP of value-sorted voxels, Sorted Voxel MIP

## Overview
Value-Sorted MIP is a rasterization-based volume rendering technique that pre-sorts voxels by intensity to eliminate per-pixel comparison checks during projection [S1, unofficial]. Unlike brute-force ray casting or standard object-order splatting, it leverages the monotonic property of sorted data to write directly to the screen buffer, achieving significant performance gains through cache coherency and windowing optimizations [S1, unofficial].

## How it works
**Inputs:**
- A 3D volume dataset [S1, unofficial].
- A viewing direction defining the base plane, typically the $xy$-plane with $z$ as the viewing axis [S1, unofficial].
- Window parameters: center $c$ and width $w$ [S1, unofficial].

**Outputs:**
- A 2D base plane image buffer containing the MIP result [S1, unofficial].

**Data Structures:**
1. **RenderListEntry**: Represents a voxel [S1, unofficial].
   - **Coordinate Packing**: Voxel coordinates $(x, y, z)$ are packed into a 32-bit integer, supporting volumes up to $2048 \times 2048 \times 1024$ voxels [S1, unofficial].
   - **Value**: The scalar data value of the voxel [S1, unofficial].
2. **Sorted Voxel Array**: A linear array of `RenderListEntry` objects sorted by value in ascending order [S1, unofficial].
3. **Base Plane Image Buffer**: A 2D array of pixels indexed by integer coordinates [S1, unofficial].

**Preprocessing:**
1. **Irrelevance Marking**: Voxels marked as irrelevant during preprocessing are omitted to reduce storage size [S1, unofficial].
   - For direction-independent data, storage size is 0.8 to 1.5 times the original data size [S1, unofficial].
   - For direction-dependent data, approximately one quarter of the original data is stored for all 24 view-sets, resulting in a memory cost 12 times higher than the original volume [S1, unofficial].
2. **Sorting**: The remaining voxels are sorted by value in ascending order [S1, unofficial]. This can be performed in linear time using histogram-based sorting due to the limited range of possible data values [S1, unofficial].

**Rendering Steps:**
1. **Window Filtering**: Determine the valid value range $[c - w/2, c + w/2]$ [S1, unofficial]. Voxels with values below $c - w/2$ are skipped during rendering [S1, unofficial].
2. **Traversal**: Iterate through the sorted voxel array [S1, unofficial].
3. **Projection**: For each voxel at $(x, y, z)$, calculate its projected index in the base plane:
   $$\text{index} = \text{offset}[z] + y \times \text{width}_{\text{baseplane}} + x$$
   Where $\text{offset}[z]$ is the offset of the voxel with $x=0, y=0$ within the volume slice at depth $z$, and $\text{width}_{\text{baseplane}}$ is the width of the base plane image in pixels [S1, unofficial].
4. **Write**: Because the array is sorted in ascending order, the current voxel's value is always greater than or equal to the current content of the screen buffer at that index [S1, unofficial]. Therefore, the voxel's projected value is written directly to the pixel at `index` without a comparison check [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_value_sorted_mip(volume, window_center, window_width, base_plane_width, base_plane_height, offsets):
    # Preprocessing: pack coordinates, filter by window, sort ascending
    sorted_voxels = []
    min_val = window_center - window_width / 2
    for z in range(volume.depth):
        for y in range(volume.height):
            for x in range(volume.width):
                val = volume[z][y][x]
                if val >= min_val:
                    # Pack into 32-bit integer: 11 bits for x, 11 bits for y, 10 bits for z
                    packed = (z << 22) | (y << 11) | x
                    sorted_voxels.append((val, packed))
    # Histogram-based sorting for linear time complexity [S1, unofficial]
    sorted_voxels.sort(key=lambda v: v[0])

    # Initialize base plane image buffer
    base_plane = [0] * (base_plane_width * base_plane_height)

    # Rendering loop
    for val, packed in sorted_voxels:
        # Unpack coordinates
        x = packed & 0x7FF
        y = (packed >> 11) & 0x7FF
        z = (packed >> 22) & 0x3FF

        # Calculate projected index in base plane
        index = offsets[z] + y * base_plane_width + x

        # Write directly without comparison due to ascending sort order
        base_plane[index] = val

    return base_plane
```

**Edge Cases and Pitfalls:**
- **Precision**: The method assumes nearest-neighbor interpolation and no scaling during projection, ensuring voxels map to integer coordinates [S1, unofficial].
- **Memory**: Direction-dependent preprocessing significantly increases memory usage to 12 times the original size [S1, unofficial].
- **Interactivity**: To achieve interactive frame rates on low-end hardware, voxels with low data values can be skipped, displaying only a subset of the volume [S1, unofficial].

## Subtopics

### Depth-Shaded MIP
Generates depth-shaded images by modulating voxel intensity based on depth [S1, unofficial]. Chosen when depth cues are needed alongside maximum intensity [S1, unofficial].

### LMIP (Local Maximum Intensity Projection)
Detects local maxima instead of global maxima while preserving the sorted traversal structure [S1, unofficial]. Chosen for features requiring local contrast enhancement [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Sorting is linear time $O(N)$ due to histogram-based sorting [S1, unofficial]. Rendering skips voxels outside the window, yielding up to a 500% speed-up compared to rendering without windowing under real-world conditions [S1, unofficial].
- **Memory Complexity**: Direction-independent storage is 0.8 to 1.5 times the original size [S1, unofficial]. Direction-dependent storage is 12 times the original size [S1, unofficial].
- **Performance**: Linear data access achieves up to 8x faster performance than extremely misaligned access due to cache coherency [S1, unofficial]. Omitting comparison checks yields about 10% better performance [S1, unofficial]. The approach runs two orders of magnitude faster than brute-force ray casting and up to an order of magnitude faster than other optimized MIP algorithms [S1, unofficial].
- **Strengths**: Real-time frame rates on low-end hardware; interactive preview capabilities by skipping low-value voxels; elimination of empty region traversal overhead [S1, unofficial].
- **Limitations**: High memory cost for direction-dependent data; requires preprocessing; assumes nearest-neighbor interpolation [S1, unofficial].

## Background
This method was presented in the context of real-time volume visualization on low-end hardware, specifically addressing the need for interactive MIP rendering [S1, unofficial]. It builds on the concept of sparse voxel storage and value-sorted voxel lists to optimize the rasterization pipeline [S1, unofficial].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
