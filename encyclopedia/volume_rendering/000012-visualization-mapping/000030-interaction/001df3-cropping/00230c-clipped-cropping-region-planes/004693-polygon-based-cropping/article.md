# Polygon-based Cropping
Also called: CutLineInside, CutLineOutside, CutingImagedata, Voxel-wise 2D Polygon Clipping

## Overview
Polygon-based cropping restricts volume rendering to a user-defined 2D polygonal region in screen space by zeroing out voxels that fall outside the defined boundary [S1, unofficial]. It solves the problem of visual clutter and computational waste in regions irrelevant to the user's current focus [S1, unofficial]. Unlike parent method [Clipped Cropping Region Planes](2931-clipped-cropping-region-planes.md), which uses axis-aligned planes, this method supports arbitrary convex or non-convex polygonal shapes, allowing for more natural, free-form selection of the Volume of Interest (VOI) [S1, unofficial].

## How it works
The method operates by iterating through the volume data, mapping each voxel to screen space, and testing its containment within the user-drawn polygon [S1, unofficial]. Voxels outside the polygon are masked (set to zero) before rendering [S1, unofficial].

**Inputs and Outputs:**
- **Input:** `vtkImageData` (volume data structure), `QPolygonF` (user-defined polygon in screen coordinates), `vtkRenderer` (coordinate transformation), `int type` (clipping mode: inside or outside) [S1, unofficial].
- **Output:** Modified volume data where voxels outside the polygon are zeroed [S1, unofficial].

**Data Structures:**
- **Volume Data:** Assumed to be `unsigned char` scalar type [S1, unofficial]. Stored in a linear array or 3D grid. Fields: `dims` (width, height, depth), `spacing` (voxel size), `origin` (world position of (0,0,0)) [S1, unofficial].
- **Polygon:** `QPolygonF` containing a sequence of 2D points $(x, y)$ in screen coordinates [S1, unofficial].

**Steps:**
1. **Retrieve Volume Metadata:** Get dimensions, spacing, and origin from the volume data object [S1, unofficial].
   $$ \text{dims} = \text{image\_data}.\text{GetDimensions}() $$
   $$ \text{spacing} = \text{image\_data}.\text{GetSpacing}() $$
   $$ \text{origin} = \text{image\_data}.\text{GetOrigin}() $$
2. **Iterate Voxels:** Loop over all voxel coordinates $(i, j, k)$ where $0 \le i < \text{dims}[0]$, $0 \le j < \text{dims}[1]$, $0 \le k < \text{dims}[2]$ [S1, unofficial].
3. **Compute World Position:** Calculate the world position of the current voxel [S1, unofficial]:
   $$ \mathbf{p}_{world} = [i \cdot \text{spacing}[0] + \text{origin}[0], \quad j \cdot \text{spacing}[1] + \text{origin}[1], \quad k \cdot \text{spacing}[2] + \text{origin}[2]] $$
4. **Map to Screen:** Transform $\mathbf{p}_{world}$ to 2D display coordinates using the renderer's coordinate system [S1, unofficial].
5. **Point-in-Polygon Test:** Check if $\mathbf{p}_{screen}$ lies inside the user-defined polygon using an odd-even fill rule [S1, unofficial].
6. **Apply Masking:** Based on the clipping type, set the voxel value to 0 if the condition is met [S1, unofficial]:
   - If `type == CutLineInside` and `contains` is true: Set voxel value to 0 [S1, unofficial].
   - If `type == CutLineOutside` and `contains` is false: Set voxel value to 0 [S1, unofficial].
7. **Update Rendering:** After modifying the volume data, notify the renderer to update the volume and re-add it to the scene to reflect changes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def point_in_polygon(point, polygon):
    """Ray-casting point-in-polygon test using odd-even fill rule [G]."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside

def polygon_based_cropping(image_data, volume, renderer, polygon, clip_type):
    """
    Clips volume data based on a 2D polygon in screen space.
    
    Args:
        image_data: vtkImageData object containing the volume.
        volume: vtkVolume object to update.
        renderer: vtkRenderer object for coordinate transformation.
        polygon: List of (x, y) tuples defining the clipping region.
        clip_type: int, 0 for CutLineInside, 1 for CutLineOutside.
    """
    # 1. Retrieve metadata
    dims = image_data.GetDimensions()
    spacing = image_data.GetSpacing()
    origin = image_data.GetOrigin()
    
    # Get pointer to scalar data (assumes unsigned char) [S1, unofficial]
    scalar_data = image_data.GetScalarPointer()
    
    # 2. Iterate over all voxels
    for k in range(dims[2]):
        for j in range(dims[1]):
            for i in range(dims[0]):
                # 3. Compute world position
                world_pos = [
                    i * spacing[0] + origin[0],
                    j * spacing[1] + origin[1],
                    k * spacing[2] + origin[2]
                ]
                
                # 4. Map to screen coordinates
                screen_pos = renderer.GetComputedDoubleDisplayValue(world_pos)
                
                # 5. Point-in-polygon test
                contains = point_in_polygon((screen_pos[0], screen_pos[1]), polygon)
                
                # 6. Apply masking
                idx = i + j * dims[0] + k * dims[0] * dims[1]
                
                if clip_type == 0: # CutLineInside
                    if contains:
                        scalar_data[idx] = 0
                elif clip_type == 1: # CutLineOutside
                    if not contains:
                        scalar_data[idx] = 0
                        
    # 7. Update volume
    volume.Update()
    renderer.RemoveVolume(volume)
    renderer.AddVolume(volume)
```

**Parameters:**
- `clip_type`: Enum or integer indicating whether to keep voxels inside (`CutLineInside`) or outside (`CutLineOutside`) the polygon [S1, unofficial].
- `fill_rule`: Polygon filling rule. `Qt::OddEvenFill` is used in the reference implementation [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Voxel Data Type:** The implementation assumes `unsigned char` scalar data. If the volume uses a different type (e.g., `float`, `short`), the pointer cast and assignment must be adjusted [S1, unofficial].
- **Bounding Box Assumption:** The reference implementation assumes the volume's bounding box origin starts at `(0,0,0)` in world coordinates for simplicity [S1, unofficial]. Production code must validate actual bounds and handle arbitrary origins correctly [S1, unofficial].
- **Coordinate Transformation:** The method relies on `GetComputedDoubleDisplayValue` to map world to screen coordinates [S1, unofficial]. This requires the renderer to have a valid camera and projection matrix [S1, unofficial]. If the camera changes, the polygon clipping must be re-evaluated [S1, unofficial].
- **Iterator Limitation:** Do not use `vtkImageIterator` as it cannot retrieve spatial positions directly; direct indexing is required [S1, unofficial].

## Subtopics

### [Convex VOI Clipping via Weighted Sweep Graph](15939-convex-voi-clipping-via-weighted-sweep-graph.md)
This method is a CPU-based clipping algorithm that intersects a sequence of parallel sampling planes against a user-defined convex Volume of Interest (VOI) to reduce the computational load on the GPU. It solves the problem of unnecessary volume rendering computation in empty or irrelevant regions by transmitting only the clipped, valid portions of sampling planes to the GPU. It sets itself apart from general convex clipping algorithms by exploiting the coherence between parallel planes and using a Weighted Sweep Graph (WSG) to efficiently manage topological changes (vertex events) during the sweep, avoiding the recomputation of edge lists from scratch for every plane.

### Camera Cropping
This variant crops the camera's view frustum based on 2D screen coordinates [S2, unofficial]. It calculates crop offsets (`crop_left_top`, `crop_right_bottom`) and updates the camera's `image_size` and `principal_point` to reflect the new viewport [S2, unofficial]. It validates dimensions to ensure they remain positive [S2, unofficial]. This is useful for focusing on a specific region of interest by effectively zooming and panning the camera [S2, unofficial].

### Polygon-based Clipping
This variant clips lens geometry against the view frustum or object bounds to prevent rendering artifacts and optimize performance [S3]. It generates a stencil or polygon representing the lens shape and renders only the clipped region with magnification [S3]. The stencil buffer or polygon mesh contains vertex positions, indices, and stencil values (0 for outside, 1 for inside) [S3].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the total number of voxels in the volume, as every voxel must be visited and transformed [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Does not scale well with volume resolution due to the $O(N)$ CPU iteration [S1, unofficial].
- **Strengths:** Supports arbitrary polygonal shapes, allowing for flexible and intuitive user interaction [S1, unofficial].
- **Limitations:** Computationally expensive for large volumes. Requires CPU-side iteration. Assumes specific data types and coordinate systems [S1, unofficial].
- **When to Use:** Small to medium volumes where interactive, free-form cropping is needed and performance is not critical [S1, unofficial].
- **When Not to Use:** Large-scale volume rendering, real-time applications, or when axis-aligned cropping is sufficient [S1, unofficial].

## Background
The method originates from a VTK-based volume clipping demo, specifically the `CutingImagedata` function, which was part of a larger interactive volume visualization system [S1, unofficial]. It leverages VTK's `vtkImageData` and `vtkRenderer` classes for data handling and coordinate transformation, and Qt's `QPolygonF` for polygon representation [S1, unofficial]. The approach is a direct implementation of voxel-wise 2D polygon clipping, where each voxel is tested against a 2D screen-space polygon [S1, unofficial]. The concept of using polygons for cropping is also seen in lens-based magnification techniques, where geometry is clipped against view frustums [S3].

## Sources
[S1] kpengk/VolumeClipping, https://github.com/kpengk/VolumeClipping, fetched 2026-10-26 (unofficial)
[S2] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S3] A magnification lens for interactive volume visualization, https://doi.org/10.1109/pccga.2001.962877, fetched 2026-10-26
