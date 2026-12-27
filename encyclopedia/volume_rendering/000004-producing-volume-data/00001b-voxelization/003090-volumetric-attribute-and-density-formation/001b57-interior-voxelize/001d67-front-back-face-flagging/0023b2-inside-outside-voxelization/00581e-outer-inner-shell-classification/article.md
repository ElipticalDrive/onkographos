# Outer/Inner Shell Classification

Also called: Six outerShell coplanaires et un innerShell géométrique, VXL-045 Outer/Inner Shell Classification

## Overview
Outer/Inner Shell Classification is a voxelization preprocessing step that partitions polygonal geometry into boundary-aligned outer shells and internal inner shells to optimize occlusion culling and rendering [S1]. It separates polygons into six groups based on coplanarity with the voxel grid boundaries ($X=0$, $X=1000$, $Y=0$, $Y=1000$, $Z=0$, $Z=1000$) and one group for all other internal geometry [S1]. Unlike methods that project all geometry for boundary occlusion, this method restricts 2D boundary masks to only those polygons coplanar with the boundaries, preventing interior polygons from incorrectly occluding the shell [S1].

## How it works
**Inputs:** A polygonal mesh (Shape) defined in a local coordinate space with boundaries at $X \in [0, 1000]$, $Y \in [0, 1000]$, $Z \in [0, 1000]$ [S1].
**Outputs:** Six outerShell coverage masks (2D bitmasks of size $1000 \times 1000$) and a list of retained innerShell 3D polygons [S1].

**Data Structures:**
*   `outerShell_masks`: Six 2D boolean arrays (or bitmasks), each of size $1000 \times 1000$, one for each boundary plane [S1].
*   `innerShell_polygons`: A list of 3D polygon objects retained from the input [S1].
*   `aabb_unions`: Axis-Aligned Bounding Boxes computed for each outerShell group to optimize mask generation [S1].

**Steps:**
1.  **Classification:** Iterate through every polygon $P$ in the input Shape [S1].
    *   Check if $P$ is coplanar with any of the six boundary planes: $X=0$, $X=1000$, $Y=0$, $Y=1000$, $Z=0$, or $Z=1000$ [S1].
    *   If coplanar, assign $P$ to the corresponding `outerShell` group [S1].
    *   If not coplanar with any boundary plane, assign $P$ to the `innerShell` group [S1].
2.  **OuterShell Mask Generation:**
    *   For each of the six outerShell groups:
        *   Compute the 2D projection of the polygons in that group onto the relevant boundary plane [S1].
        *   Generate a 2D coverage mask of resolution $1000 \times 1000$ [S1].
        *   Compute the Axis-Aligned Bounding Box (AABB) union of the projected polygons to limit the area of mask computation [S1].
        *   *Note:* The exact rules for filling, border handling, slot separation, caching, rectangle decomposition, and mesh generation are not specified in the source [S1].
    *   *Constraint:* Do **not** project innerShell geometry into these masks [S1]. Only coplanar outerShell polygons contribute to boundary occlusion information [S1].
3.  **InnerShell Retention:**
    *   Retain all polygons classified as `innerShell` in the output list [S1].
    *   Do not discard innerShell polygons based on outerShell visibility or presence [S1]. A Shape with only innerShell polygons has six empty outerShell coverages but is not considered an empty Shape [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def classify_and_generate_masks(shape_polygons, grid_size=1000):
    outer_shell_masks = {plane: [] for plane in ['X0', 'X1000', 'Y0', 'Y1000', 'Z0', 'Z1000']}
    inner_shell_polygons = []
    aabb_unions = {plane: None for plane in outer_shell_masks}

    # Step 1: Classification
    for polygon in shape_polygons:
        if is_coplanar_with_boundary(polygon):
            plane = get_boundary_plane(polygon)
            outer_shell_masks[plane].append(polygon)
        else:
            inner_shell_polygons.append(polygon)

    # Step 2: OuterShell Mask Generation
    for plane, polygons in outer_shell_masks.items():
        if not polygons:
            continue
        aabb_unions[plane] = compute_aabb_union(polygons)
        # Generate 2D coverage mask of size grid_size x grid_size
        # Exact rules for filling, border handling, slot separation, caching, rectangle decomposition, and mesh generation are unspecified in sources [S1]
        mask = [[False] * grid_size for _ in range(grid_size)]
        # Standard rasterization of projected polygons into mask would occur here

    # Step 3: InnerShell Retention
    # inner_shell_polygons already populated; no occlusion culling applied here
    return outer_shell_masks, inner_shell_polygons
```

**Parameters:**
*   Grid Resolution: Fixed at $1000 \times 1000$ for the 2D masks [S1].
*   Boundary Coordinates: Fixed at $0$ and $1000$ for X, Y, and Z axes [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The guaranteed precision is that of the grid, not sub-pixel precision [S1].
*   **Occlusion Error:** Do not use projections of interior (innerShell) polygons as boundary occlusion masks [S1]. This prevents incorrect occlusion of the shell by internal geometry [S1].
*   **Empty Shapes:** A Shape composed exclusively of innerShell polygons results in six empty outerShell coverages but must still be processed for its inner geometry [S1].

## Subtopics

### Conditional InnerShell Emission
This variant (VXL-046) defines the visibility rule for innerShell polygons [S1]. It states that innerShell emission does not depend on the presence or visibility of the outerShell in the current cell [S1]. Instead, it depends on the complete opaque closure of the six boundaries by neighboring cells [S1]. An isolated Shape without outerShell retains its innerShell [S1]. However, a Shape enclosed by six neighbors that are fully opaque omits its innerShell during the bake process [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Reduces boundary occlusion noise by ignoring non-coplanar interior geometry [S1]. Optimizes rendering by conditionally emitting innerShell geometry based on neighbor occlusion [S1].
*   **Limitations:** Fixed grid resolution ($1000$) may not suit all scenes [S1]. Unspecified details for mesh generation and caching may require implementation decisions [S1].
*   **When to use:** When accurate boundary occlusion is required without false occlusion from internal geometry, and when neighbor-based culling of internal surfaces is beneficial [S1].

## Background
This method is part of the Voxel Engine design specification (VXL-045 and VXL-046) developed by EreliaStudio for the Sparkle engine [S1].

## Sources
[S1] V0.1.4 — Voxel engine design and implementation specification, https://github.com/EreliaStudio/Sparkle/pull/37, fetched 2026-10-26
