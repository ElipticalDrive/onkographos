# Orthographic Crosshair Projection

Also called: 3D Crosshair, Crosshair Drawing, Slice Cursor Lines

## Overview
Orthographic Crosshair Projection renders horizontal and vertical lines representing the intersection of the current 2D slice plane with the X, Y, and Z axes in world space, projected to the orthographic view [S1, unofficial]. It overlays geometric indicators on the slice content to provide spatial orientation cues for the user [G].

## How it works
**Inputs:**
- Volume shape: $S = (sh[0], sh[1], sh[2])$ (voxel dimensions in X, Y, Z) [S1, unofficial].
- Voxel spacing: $sp = (sp[0], sp[1], sp[2])$ (world units per voxel) [S1, unofficial].
- Slice orientation: $O \in \{\text{AXIAL}, \text{CORONAL}, \text{SAGITTAL}\}$ [S1, unofficial].
- Current slice index: $idx$ (voxel index along the slicing axis) [S1, unofficial].

**Outputs:**
- A set of line primitives positioned in world coordinates, ready for orthographic projection [S1, unofficial].

**Data Structures:**
- `vtkPoints`: Stores the 3D coordinates of the line endpoints [S1, unofficial].
- `vtkCellArray`: Stores the connectivity (pairs of point indices defining lines) [S1, unofficial].
- `vtkPolyData`: Combines points and cells into a renderable geometry object [S1, unofficial].

**Steps:**
1. **Compute World Extents:** Calculate the total physical dimensions of the volume: $ex = sh[0] \times sp[0]$, $ey = sh[1] \times sp[1]$, $ez = sh[2] \times sp[2]$ [S1, unofficial].
2. **Determine Slice Plane Constant:** Convert the voxel index to a world coordinate along the slicing axis: $px = idx \times sp[0]$, $py = idx \times sp[1]$, or $pz = idx \times sp[2]$ depending on orientation [S1, unofficial].
3. **Set Line Endpoints:** Update endpoints based on the slice orientation [S1, unofficial]:
   - If $O = \text{AXIAL}$ (scroll Z): Set lines at constant $pz$ spanning the X and Y ranges [S1, unofficial].
   - If $O = \text{CORONAL}$ (scroll Y): Set lines at constant $py$ spanning the X and Z ranges [S1, unofficial].
   - If $O = \text{SAGITTAL}$ (scroll X): Set lines at constant $px$ spanning the Y and Z ranges [S1, unofficial].
4. **Construct Geometry:** Create a `vtkPoints` object and insert the calculated endpoints [S1, unofficial]. Create a `vtkCellArray` and insert lines connecting the points [S1, unofficial]. Combine them into a `vtkPolyData` object [S1, unofficial].
5. **Apply Styling:** Set the line width to $1.2$, the stipple pattern to `0xF0F0` for a dashed appearance, and the stipple repeat factor to $1$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_crosshair_lines(shape, spacing, orientation, slice_index):
    """
    shape: tuple (sh_x, sh_y, sh_z)
    spacing: tuple (sp_x, sp_y, sp_z)
    orientation: 'AXIAL', 'CORONAL', or 'SAGITTAL'
    slice_index: int
    Returns: list of 3 points (2 lines sharing a start point) and connectivity indices.
    """
    sh_x, sh_y, sh_z = shape
    sp_x, sp_y, sp_z = spacing
    
    ex = sh_x * sp_x
    ey = sh_y * sp_y
    ez = sh_z * sp_z
    
    points = []
    
    if orientation == 'AXIAL':
        pz = slice_index * sp_z
        points.append((0.0, 0.0, pz))
        points.append((ex, 0.0, pz))
        points.append((0.0, ey, pz))
        
    elif orientation == 'CORONAL':
        py = slice_index * sp_y
        points.append((0.0, py, 0.0))
        points.append((ex, py, 0.0))
        points.append((0.0, py, ez))
        
    elif orientation == 'SAGITTAL':
        px = slice_index * sp_x
        points.append((px, 0.0, 0.0))
        points.append((px, ey, 0.0))
        points.append((px, 0.0, ez))
        
    # Two lines sharing the first point (index 0)
    connectivity = [(0, 1), (0, 2)]
    return points, connectivity
```

**Parameters:**
- Line width: $1.2$ [S1, unofficial].
- Line stipple pattern: `0xF0F0` [S1, unofficial].
- Line stipple repeat factor: $1$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Depth-test occlusion:** On oblique volumes, crosshair arms may leave the slice in depth and be hidden by the depth test; use segment fitting to project endpoints onto the slice plane [S2, unofficial].
- **Zero spacing:** If any spacing component is zero, extents collapse to zero, resulting in no visible lines [G].
- **Axis-aligned tiles:** Untilted planes must be handled explicitly to leave geometry bit-for-bit unchanged, ensuring axis-aligned tiles share a single WebGL upload [S2, unofficial].

## Subtopics

### Crosshair Segment Fitting to Slice Plane
This variant projects in-plane crosshair arm endpoints along the tile's viewing axis onto the displayed slice plane, preventing depth-test occlusion while preserving exact screen coordinates [S2, unofficial]. It retrieves the `slicePlaneEquation` used by the slice shader and picking logic, projects each endpoint along the viewing axis onto that plane, updates the geometry buffers with the fitted endpoints, and passes the tile's slice type to the `update()` function for both renderers [S2, unofficial]. Implementers must explicitly check 2D slice types to leave untilted planes bit-for-bit unchanged, ensuring axis-aligned tiles continue to share a single WebGL upload [S2, unofficial]. It is implemented in NiiVue WebGL2 and WebGPU crosshair renderers (`packages/niivue/src/gl/crosshair.ts`, `packages/niivue/src/wgpu/crosshair.ts`) [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Orthographic crosshair projection is a standard feature in medical imaging software for spatial navigation of 3D volume datasets [G]. The method described in [S1, unofficial] uses VTK for desktop rendering, while [S2, unofficial] describes a modern WebGL2/WebGPU adaptation for web-based viewers (NiiVue) that addresses depth-testing issues specific to GPU rendering pipelines [S2, unofficial].

## Sources
[S1] caitlin-leonard/medviewer, https://github.com/caitlin-leonard/medviewer, fetched 2026-10-27 (unofficial)
[S2] fix(niivue): draw the crosshair arms a 2D slice hides faintly, https://github.com/niivue/mono/pull/344, fetched 2026-10-27 (unofficial)
