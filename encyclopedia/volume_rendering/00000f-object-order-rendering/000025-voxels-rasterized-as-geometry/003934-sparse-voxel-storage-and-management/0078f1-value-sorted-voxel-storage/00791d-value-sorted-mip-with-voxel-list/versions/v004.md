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

**Parameters:**
- Window center $c$ and width $w$ define the display range [S1, unofficial]. Typical values are not given in the sources.

**Numbered Steps:**
1. **Preprocessing**: Voxels marked as irrelevant during preprocessing are omitted [S1, unofficial]. The remaining voxels are sorted by value in ascending order [S1, unofficial]. This sorting can be performed in linear time using histogram-based sorting due to the limited range of possible data values [S1, unofficial].
2. **Window Filtering**: Determine the valid value range $[c - w/2, c + w/2]$ [S1, unofficial]. Voxels with values below $c - w/2$ are skipped during rendering [S1, unofficial].
3. **Traversal**: Iterate through the sorted voxel array [S1, unofficial].
4. **Projection**: For each voxel at $(x, y, z)$, calculate its projected index in the base plane [S1, unofficial].
5. **Write**: Because the array is sorted in ascending order, the current voxel's value is always greater than or equal to the current content of the screen buffer at that index [S1, unofficial]. Therefore, the voxel's projected value is written directly to the pixel at the calculated index without a comparison check [S1, unofficial].

**Formulas:**
- Window mapping: Data values below $c - w/2$ map to black, values above $c + w/2$ map to white, and values between map to a gray ramp [S1, unofficial].
- Projection index: 
  $$\text{index} = \text{offset}[z] + y \times \text{width}_{\text{baseplane}} + x$$
  Where $\text{offset}[z]$ is the offset of the voxel with $x=0, y=0$ within the volume slice at depth $z$, and $\text{width}_{\text{baseplane}}$ is the width of the base plane image in pixels [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision**: The method assumes nearest-neighbor interpolation and no scaling during projection, ensuring voxels map to integer coordinates [S1, unofficial].
- **Memory**: Direction-dependent preprocessing significantly increases memory usage to 12 times the original size [S1, unofficial].
- **Interactivity**: To achieve interactive frame rates on low-end hardware, voxels with low data values can be skipped, displaying only a subset of the volume [S1, unofficial].

**Subtopics:**
### Depth-Shaded MIP
An extension that modulates voxel intensity by depth using depth-templates [S1, unofficial]. Details on distinguishing features and selection criteria are not given in the sources.
### LMIP
An extension generating local maximum intensity projections at comparable speed [S1, unofficial]. Details on distinguishing features and selection criteria are not given in the sources.

## Operating characteristics
- **Time Complexity**: Sorting is linear time $O(N)$ due to histogram-based sorting [S1, unofficial]. Rendering skips voxels outside the window, yielding up to a 500% speed-up compared to rendering without windowing under real-world conditions [S1, unofficial].
- **Memory Complexity**: Direction-independent storage is 0.8 to 1.5 times the original size [S1, unofficial]. Direction-dependent storage is 12 times the original size [S1, unofficial].
- **Performance**: Linear data access achieves up to 8x faster performance than extremely misaligned access due to cache coherency [S1, unofficial]. Omitting comparison checks yields about 10% better performance [S1, unofficial]. The approach runs two orders of magnitude faster than brute-force ray casting and up to an order of magnitude faster than other optimized MIP algorithms [S1, unofficial].
- **Strengths**: Real-time frame rates on low-end hardware; interactive preview capabilities by skipping low-value voxels; elimination of empty region traversal overhead [S1, unofficial].
- **Limitations**: High memory cost for direction-dependent data; requires preprocessing; assumes nearest-neighbor interpolation [S1, unofficial].

## Background
The algorithm runs at real-time frame rates and provides a preview mode for interactions on low-end hardware [S1, unofficial]. It builds on the concept of sparse voxel storage and value-sorted voxel lists to optimize the rasterization pipeline [S1, unofficial].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
