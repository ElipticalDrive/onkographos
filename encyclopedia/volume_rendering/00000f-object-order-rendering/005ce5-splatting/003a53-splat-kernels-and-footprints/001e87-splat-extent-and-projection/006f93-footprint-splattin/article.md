# Footprint Splattin

Also called: Footprint splatting

## Overview
Footprint splattin is a volume rendering technique that refines standard splatting by using precomputed footprint tables that adapt to view orientation and projection type [S1, unofficial]. It solves the problem of kernel spread control, allowing precise balancing of hole filling and sharpness without excessive computation [S1, unofficial]. It builds on [Splat Extent and Projection](1792-splat-extent-and-projection.md) [G].

## How it works
**Inputs and Outputs:**
- Input: 3D voxel grid data, camera view matrix, projection matrix, kernel spread parameter [G].
- Output: 2D image with accumulated color and opacity [G].

**Data Structures:**
- **Footprint Table:** A precomputed structure mapping voxel positions and view orientations to 2D footprint polygons or kernel weights [S1, unofficial].
- **Buffer:** A sheet-buffer approach mitigates immediate overlap issues by buffering a plane's contributions before global compositing [S1, unofficial].

**Steps:**
1. **Precomputation:** Generate footprint tables that adapt to the specific view orientation and projection type (orthographic or perspective) [S1, unofficial].
2. **Projection:** Map 3D voxel centers to 2D screen space using the view and projection matrices [G].
3. **Footprint Lookup:** For each voxel, determine its 2D footprint shape and extent using the precomputed tables, adjusting for the kernel spread [S1, unofficial].
4. **Buffering:** Accumulate contributions into a sheet-buffer for the current plane or slice to handle overlaps [S1, unofficial].
5. **Compositing:** Perform global compositing of the buffered contributions to produce the final image [S1, unofficial].

**Parameters:**
- **Kernel Spread:** Typically set to 1.6 times the voxel spacing to balance hole filling and sharpness [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Overlap Issues:** Immediate overlap can cause artifacts; mitigated by the sheet-buffer approach [S1, unofficial].
- **Precision:** Precomputed tables must accurately reflect view orientation changes to avoid misalignment [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def footprint_splatting(voxel_grid, view_matrix, projection_matrix, kernel_spread, voxel_spacing):
    # Precompute footprint tables for view orientations and projection types
    # [Sources do not specify the exact table generation algorithm]
    footprint_tables = {}
    for orientation in view_matrix:
        footprint_tables[orientation] = []

    # Initialize sheet buffer to mitigate immediate overlap issues
    sheet_buffer = []

    for voxel in voxel_grid:
        # Project voxel center to 2D screen space
        screen_pos = apply_matrix(voxel.center, view_matrix)
        screen_pos = apply_matrix(screen_pos, projection_matrix)

        # Determine footprint shape and extent from precomputed tables
        # [Sources do not specify the exact lookup mechanism]
        footprint = []

        # Scale footprint by kernel spread relative to voxel spacing
        scale = kernel_spread / voxel_spacing
        footprint.vertices = [v * scale for v in footprint.vertices]

        # Accumulate contribution into sheet buffer
        sheet_buffer.append((voxel, footprint))

    # Global compositing of buffered contributions
    # [Sources do not specify the exact compositing algorithm]
    image = []
    return image
```

## Subtopics

### [Orthographic Voxel-Driven Splatting](23886-orthographic-voxel-driven-splatting.md)
Uses precomputed footprint polygons under orthographic projection, leveraging linearity for incremental arithmetic. Choose for performance in orthographic scenes.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Reduces computational overhead compared to non-incremental methods by using precomputed tables [S1, unofficial].
- **Strengths:** Precise control over kernel spread, handles view orientation adaptation, reduces aliasing [S1, unofficial].
- **Limitations:** Requires precomputation of footprint tables [S1, unofficial].
- **Use Cases:** High-quality volume rendering where visual clarity is critical, especially with irregular grids [S1, unofficial].

## Background
Originated as a refinement of standard splatting techniques to address quality limitations like blurring and aliasing [S1, unofficial]. It builds on the principles of [Splat Extent and Projection](1792-splat-extent-and-projection.md) by incorporating adaptive footprint tables [S1, unofficial].

## Sources
[S1] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
