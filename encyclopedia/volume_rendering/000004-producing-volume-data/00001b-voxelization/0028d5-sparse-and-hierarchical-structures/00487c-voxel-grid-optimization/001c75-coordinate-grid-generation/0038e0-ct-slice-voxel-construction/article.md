# CT Slice Voxel Construction
Also called: Grid Cell Construction from CT Slices

## Overview
Constructs a 3D grid cell (voxel) from two adjacent 2D CT slices by calculating the 3D coordinates of the 8 vertices and retrieving the scalar values (Hounsfield units) for each vertex from the respective slices [S1, unofficial]. It differs from [3D Coordinate Grid Generation](2333-3d-coordinate-grid-generation.md) by explicitly handling the physical spacing and origin offsets of medical imaging data rather than assuming a normalized unit cube, and from [Point Cloud Reconstruction from 2D Slices](21264-point-cloud-reconstruction-from-2d-slices.md) by producing a dense volumetric cell structure suitable for marching cubes rather than a sparse surface point set [G].

## How it works
**Inputs:**
- `CTSliceFront`: Object containing `UpperLeft_X`, `UpperLeft_Y`, `UpperLeft_Z` (origin coordinates), `PixelSpacing_X`, `PixelSpacing_Y` (physical spacing per pixel), and a method `GetHounsfieldPixelValue(row, col)` to retrieve scalar values [S1, unofficial].
- `CTSliceBack`: Same structure as `CTSliceFront`, representing the slice immediately following `CTSliceFront` in depth [S1, unofficial].
- `theRowIndex`: Integer index of the current row in the 2D slice grid [S1, unofficial].
- `theColumnIndex`: Integer index of the current column in the 2D slice grid [S1, unofficial].

**Outputs:**
- `GridCell`: A structure containing `p[0..7]` (array of 8 `Point3D` objects representing the vertices) and `val[0..7]` (array of 8 integers representing the Hounsfield unit scalar values at each vertex) [S1, unofficial].

**Data Structures:**
- `Point3D`: Contains `x`, `y`, `z` coordinates (double precision) [G].
- `GridCell`: Contains `p` (array of 8 `Point3D`) and `val` (array of 8 `int`) [S1, unofficial].

**Vertex Convention:**
The vertices are mapped according to the Marching Cubes convention (Paul Bourke's index convention), where indices 0-3 correspond to the "Back" slice (bottom-top, left-right) and indices 4-7 correspond to the "Front" slice (bottom-top, left-right) [S1, unofficial]. Specifically:
- `p[0]`: Back-Bottom-Left
- `p[1]`: Back-Bottom-Right
- `p[2]`: Front-Bottom-Right
- `p[3]`: Front-Bottom-Left
- `p[4]`: Back-Top-Left
- `p[5]`: Back-Top-Right
- `p[6]`: Front-Top-Right
- `p[7]`: Front-Top-Left

**Steps:**
1. **Calculate X coordinates for Front Slice:**
   - `X_Left_Front = CTSliceFront.UpperLeft_X + (theColumnIndex * CTSliceFront.PixelSpacing_X)` [S1, unofficial]
   - `X_Right_Front = X_Left_Front + CTSliceFront.PixelSpacing_X` [S1, unofficial]

2. **Calculate X coordinates for Back Slice:**
   - `X_Left_Back = CTSliceBack.UpperLeft_X + (theColumnIndex * CTSliceBack.PixelSpacing_X)` [S1, unofficial]
   - `X_Right_Back = X_Left_Back + CTSliceBack.PixelSpacing_X` [S1, unofficial]

3. **Calculate Y coordinates for Front Slice:**
   - `Y_Top_Front = CTSliceFront.UpperLeft_Y + (theRowIndex * CTSliceFront.PixelSpacing_Y)` [S1, unofficial]
   - `Y_Botton_Front = Y_Top_Front + CTSliceFront.PixelSpacing_Y` [S1, unofficial]

4. **Calculate Y coordinates for Back Slice:**
   - `Y_Top_Back = CTSliceBack.UpperLeft_Y + (theRowIndex * CTSliceBack.PixelSpacing_Y)` [S1, unofficial]
   - `Y_Botton_Back = Y_Top_Back + CTSliceBack.PixelSpacing_Y` [S1, unofficial]

5. **Calculate Z coordinates:**
   - `Z_Front = CTSliceFront.UpperLeft_Z` [S1, unofficial]
   - `Z_Back = CTSliceBack.UpperLeft_Z` [S1, unofficial]

6. **Assign Vertex Positions:**
   - `p[0] = (X_Left_Back, Y_Botton_Back, Z_Back)` [S1, unofficial]
   - `p[1] = (X_Right_Back, Y_Botton_Back, Z_Back)` [S1, unofficial]
   - `p[2] = (X_Right_Front, Y_Botton_Front, Z_Front)` [S1, unofficial]
   - `p[3] = (X_Left_Front, Y_Botton_Front, Z_Front)` [S1, unofficial]
   - `p[4] = (X_Left_Back, Y_Top_Back, Z_Back)` [S1, unofficial]
   - `p[5] = (X_Right_Back, Y_Top_Back, Z_Back)` [S1, unofficial]
   - `p[6] = (X_Right_Front, Y_Top_Front, Z_Front)` [S1, unofficial]
   - `p[7] = (X_Left_Front, Y_Top_Front, Z_Front)` [S1, unofficial]

7. **Retrieve Scalar Values (Hounsfield Units):**
   The source code implies a specific row indexing convention where `theRowIndex` corresponds to the "Top" row and `theRowIndex + 1` corresponds to the "Bottom" row in the pixel array layout [S1, unofficial].
   - `val[0] = CTSliceBack.GetHounsfieldPixelValue(theRowIndex + 1, theColumnIndex)` [S1, unofficial]
   - `val[1] = CTSliceBack.GetHounsfieldPixelValue(theRowIndex + 1, theColumnIndex + 1)` [S1, unofficial]
   - `val[2] = CTSliceFront.GetHounsfieldPixelValue(theRowIndex + 1, theColumnIndex + 1)` [S1, unofficial]
   - `val[3] = CTSliceFront.GetHounsfieldPixelValue(theRowIndex + 1, theColumnIndex)` [S1, unofficial]
   - `val[4] = CTSliceBack.GetHounsfieldPixelValue(theRowIndex, theColumnIndex)` [S1, unofficial]
   - `val[5] = CTSliceBack.GetHounsfieldPixelValue(theRowIndex, theColumnIndex + 1)` [S1, unofficial]
   - `val[6] = CTSliceFront.GetHounsfieldPixelValue(theRowIndex, theColumnIndex + 1)` [S1, unofficial]
   - `val[7] = CTSliceFront.GetHounsfieldPixelValue(theRowIndex, theColumnIndex)` [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Point3D:
    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z

class GridCell:
    def __init__(self, p: list, val: list):
        self.p = p  # list of 8 Point3D
        self.val = val  # list of 8 int

def construct_grid_cell(the_slice_index: int, the_row_index: int, the_column_index: int, 
                        ctslice_front, ctslice_back) -> GridCell:
    """
    Constructs a 3D grid cell from two adjacent CT slices.
    
    Args:
        the_slice_index: Index of the slice pair (unused in calculation but part of context).
        the_row_index: Row index in the 2D slice grid.
        the_column_index: Column index in the 2D slice grid.
        ctslice_front: CTSliceInfo object for the front slice.
        ctslice_back: CTSliceInfo object for the back slice.
        
    Returns:
        GridCell object with vertices p[0..7] and values val[0..7].
    """
    # 1. Calculate X coordinates
    x_left_front = ctslice_front.UpperLeft_X + (the_column_index * ctslice_front.PixelSpacing_X)
    x_right_front = x_left_front + ctslice_front.PixelSpacing_X
    
    x_left_back = ctslice_back.UpperLeft_X + (the_column_index * ctslice_back.PixelSpacing_X)
    x_right_back = x_left_back + ctslice_back.PixelSpacing_X
    
    # 2. Calculate Y coordinates
    y_top_front = ctslice_front.UpperLeft_Y + (the_row_index * ctslice_front.PixelSpacing_Y)
    y_bottom_front = y_top_front + ctslice_front.PixelSpacing_Y
    
    y_top_back = ctslice_back.UpperLeft_Y + (the_row_index * ctslice_back.PixelSpacing_Y)
    y_bottom_back = y_top_back + ctslice_back.PixelSpacing_Y
    
    # 3. Calculate Z coordinates
    z_front = ctslice_front.UpperLeft_Z
    z_back = ctslice_back.UpperLeft_Z
    
    # 4. Assign Vertex Positions (Marching Cubes Convention)
    p = [None] * 8
    p[0] = Point3D(x_left_back, y_bottom_back, z_back)
    p[1] = Point3D(x_right_back, y_bottom_back, z_back)
    p[2] = Point3D(x_right_front, y_bottom_front, z_front)
    p[3] = Point3D(x_left_front, y_bottom_front, z_front)
    p[4] = Point3D(x_left_back, y_top_back, z_back)
    p[5] = Point3D(x_right_back, y_top_back, z_back)
    p[6] = Point3D(x_right_front, y_top_front, z_front)
    p[7] = Point3D(x_left_front, y_top_front, z_front)
    
    # 5. Retrieve Scalar Values
    # Note: The source uses the_row_index for Top and the_row_index + 1 for Bottom.
    val = [None] * 8
    val[0] = ctslice_back.GetHounsfieldPixelValue(the_row_index + 1, the_column_index)
    val[1] = ctslice_back.GetHounsfieldPixelValue(the_row_index + 1, the_column_index + 1)
    val[2] = ctslice_front.GetHounsfieldPixelValue(the_row_index + 1, the_column_index + 1)
    val[3] = ctslice_front.GetHounsfieldPixelValue(the_row_index + 1, the_column_index)
    val[4] = ctslice_back.GetHounsfieldPixelValue(the_row_index, the_column_index)
    val[5] = ctslice_back.GetHounsfieldPixelValue(the_row_index, the_column_index + 1)
    val[6] = ctslice_front.GetHounsfieldPixelValue(the_row_index, the_column_index + 1)
    val[7] = ctslice_front.GetHounsfieldPixelValue(the_row_index, the_column_index)
    
    return GridCell(p, val)
```

**Edge Cases and Pitfalls:**
- **Index Offset:** The code uses `theRowIndex + 1` for the bottom row values and `theRowIndex` for the top row values [S1, unofficial]. This implies a specific coordinate system where row 0 is the top [S1, unofficial]. If the slice data layout uses a different convention (e.g., row 0 is bottom), the vertex mapping will be inverted vertically [S1, unofficial].
- **Boundary Conditions:** The algorithm accesses `theColumnIndex + 1` and `theRowIndex + 1` [S1, unofficial]. It must not be called for the last column or last row of a slice, as this would result in out-of-bounds access [G]. The iteration should cover `0` to `Width-2` and `0` to `Height-2` [G].
- **Slice Adjacency:** The method assumes `CTSliceBack` is the immediate next slice in the Z-direction [S1, unofficial]. If slices are non-contiguous or have varying spacing, `Z_Back` should ideally be derived from the actual Z-position of the back slice, not just assumed to be adjacent [G].

## Subtopics

### [Point Cloud Reconstruction from 2D Slices](21264-point-cloud-reconstruction-from-2d-slices.md)
This method reconstructs a 3D shell/point cloud from a series of 2D image slices by extracting boundary points from binary masks and assigning them depth coordinates. It differs from volumetric voxelization (e.g., [CT Slice Voxel Construction](8351-ct-slice-voxel-construction.md)) by producing a sparse set of surface points rather than a dense grid of voxels [G].

## Operating characteristics
- **Time Complexity:** O(1) per voxel cell, as it involves a fixed number of arithmetic operations and array lookups [G].
- **Memory Complexity:** O(1) per voxel cell, storing 8 points and 8 scalar values [G].
- **Strengths:** Directly maps medical imaging metadata (origin, spacing) to 3D geometry, ensuring physical accuracy for downstream rendering or meshing (e.g., Marching Cubes) [G].
- **Limitations:** Requires paired slices; does not handle non-uniform spacing within a slice or varying slice thickness automatically without modification [G]. Sensitive to row/column indexing conventions [S1, unofficial].
- **When to use:** When generating a voxel grid for surface extraction (like Marching Cubes) from DICOM or raw CT data where physical dimensions matter [G].
- **When not to use:** When a normalized coordinate system is sufficient (use [3D Coordinate Grid Generation](2333-3d-coordinate-grid-generation.md)) or when only surface points are needed (use [Point Cloud Reconstruction from 2D Slices](21264-point-cloud-reconstruction-from-2d-slices.md)) [G].

## Background
This method originates from implementations of the Marching Cubes algorithm applied to CT scan data, specifically as described in community solutions for generating 3D meshes from raw CT slices [S1, unofficial]. It relies on the standard Marching Cubes vertex indexing convention defined by Paul Bourke [S1, unofficial].

## Sources
[S1] How to generate 3D mesh from CT Slices (.raw) using marching cubes algorithm in C#?, https://stackoverflow.com/questions/65498236/how-to-generate-3d-mesh-from-ct-slices-raw-using-marching-cubes-algorithm-in, fetched 2026-10-27 (unofficial)
