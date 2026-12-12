# Bounding Volume Empty-Space Culling
Also called: Bounding volume strategy
## Overview
Bounding Volume Empty-Space Culling restricts volume reconstruction and rendering computation to the "effective" area where voxel values are physically valid, bypassing empty space outside this region [S1, unofficial].
## How it works
**Inputs:** Projection data, viewing direction, and volume grid dimensions [S1, unofficial].
**Outputs:** Rendered image or reconstructed volume slice stack [S1, unofficial].
**Data Structures:**
1.  **Bounding Volume:** A geometric primitive (truncated circle for 2D, truncated cylinder for 3D) defining the effective reconstruction area [S1, unofficial].
2.  **Depth Buffer:** A per-pixel buffer storing the depth extent of the bounding volume slice, used to limit ray traversal [S1, unofficial].

**Steps:**
1.  **Calculate Initial Bounding Volume:** Determine the geometric bounds of the "effective" reconstruction area assuming parallel beam geometry. For a 2D square volume slice, this is a truncated circle; for a 3D cubic volume, it is a truncated cylinder [S1, unofficial].
2.  **Slice Bounding Volume:** Transform the bounding volume according to the current viewing direction to generate a slice-specific cross-section [S1, unofficial].
3.  **Generate Depth Buffer:** Use the slice cross-section to populate a depth buffer. This buffer defines the start and end depths for ray traversal within the effective area [S1, unofficial].
4.  **Restrict Reconstruction:** During the reconstruction pipeline, use the depth buffer to skip computations for voxels or rays falling outside the effective area [S1, unofficial].

**Formulas:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bounding_volume_culling(grid_width, grid_height, grid_depth, is_3d, view_direction):
    # 1. Calculate initial bounding volume assuming parallel beam geometry [S1, unofficial]
    radius = min(grid_width, grid_height) / 2.0
    if is_3d:
        volume = {"type": "cylinder", "radius": radius, "height": grid_depth}
    else:
        volume = {"type": "circle", "radius": radius}
        
    # 2 & 3. Slice bounding volume and generate depth buffer [S1, unofficial]
    # Exact projection math depends on camera parameters [G]
    depth_buffer = {}
    for x in range(grid_width):
        for y in range(grid_height):
            # Project volume bounds to view space to get depth limits [G]
            start = 0.0
            end = grid_depth if is_3d else 1.0
            depth_buffer[(x, y)] = (start, end)
            
    # 4. Restrict reconstruction using depth buffer [S1, unofficial]
    for x in range(grid_width):
        for y in range(grid_height):
            start, end = depth_buffer[(x, y)]
            for z in range(int(start), int(end)):
                # Reconstruct and composite voxel [S1, unofficial]
                pass
```

**Parameters:**
*   **Geometry Assumption:** Parallel beam [S1, unofficial].
*   **Thresholds:** Not specified for the bounding volume itself [S1, unofficial].

**Edge Cases:**
*   **Viewing Direction:** The bounding volume must be re-sliced for each viewing direction [S1, unofficial].

## Subtopics

### Occupancy Mask Culling
A sophisticated preprocessing scheme that reconstructs a volume mask labeling all voxels in the shadow of non-zero projection data [S1, unofficial]. This mask is sliced per frame to drive reconstruction more accurately than a bounding sphere or cylinder [S1, unofficial]. It is equivalent to empty space skipping but provides higher accuracy than the bounding volume approximation, at the cost of higher preprocessing complexity [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Requires storage for the bounding volume and depth buffer [S1, unofficial].
*   **Strengths:** Simple to implement; effective for many cases where the effective area is well-approximated by a truncated circle/cylinder [S1, unofficial].
*   **Limitations:** Less accurate than occupancy masks; assumes parallel beam geometry [S1, unofficial].
*   **When to Use:** When projection geometry is parallel and a good approximation of the effective area is sufficient [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Leverages the theoretical constraint that reconstructed voxel values are only valid within the "effective" reconstruction area defined by the projection geometry [S1, unofficial].

## Sources
[S1] GPU-Accelerated D2VR, https://doi.org/10.2312/vg/vg06/023-030, fetched 2026-10-26 (unofficial)
