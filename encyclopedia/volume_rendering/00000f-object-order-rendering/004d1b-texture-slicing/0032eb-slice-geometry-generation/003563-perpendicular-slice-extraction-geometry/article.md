# Perpendicular Slice Extraction Geometry

Also called: Orthogonal Plane Cutting, Perpendicular Slice Extraction, Slice plane matrix calculation, Volume Slicing via RAS/IJK Transformation, VolumeSlice Geometry Update, extractPerpendicularPlane

## Overview
Perpendicular Slice Extraction Geometry computes the geometric properties and access mapping for a 2D slice perpendicular to one of the principal axes (x, y, or z) at a given RAS coordinate index [S1, S2, unofficial]. It calculates the plane matrix, slice dimensions, spacings, and direction vectors in IJK space, returning a `sliceAccess` function to map 2D slice coordinates to 3D volume data indices [S1, S2, unofficial]. It is distinguished from [Plane Slicing](845-plane-slicing.md) by its explicit handling of RAS-to-IJK transformations and axis-aligned constraints, and from [GPU-based Cut-off Slice Generation](948-gpu-based-cut-off-slice-generation.md) by performing the geometry calculation on the CPU to prepare data structures for rendering [S1, S2, unofficial].

## How it works
**Inputs:**
- `volume`: Object containing `RASDimensions` (array of 3 integers), `spacing` (array of 3 floats), and `inverseMatrix` (4x4 matrix used to transform RAS-space directions to IJK space) [S1, S2, unofficial].
- `axis`: String specifying the cut plane normal ('x', 'y', or 'z') [S1, unofficial].
- `RASIndex`: Number specifying the slice position in the RAS coordinate system along the specified axis [S1, unofficial].

**Outputs:**
- `planeMatrix`: 4x4 transformation matrix defining the slice orientation and position in RAS space [S1, S2, unofficial].
- `firstDirection`, `secondDirection`: 3D vectors defining the slice axes in IJK space [S1, S2, unofficial].
- `firstSpacing`, `secondSpacing`: Scalar spacings along the slice axes, assigned per axis case [S1, S2, unofficial].
- `IJKIndex`: 3D vector representing the slice location in IJK space [S1, S2, unofficial].
- `positionOffset`: Scalar offset calculated as `(RASDimensions[axis] - 1) / 2` [S1, S2, unofficial].
- `iLength`, `jLength`: Integer dimensions of the slice in grid units [S2, unofficial].
- `planeWidth`, `planeHeight`: Physical dimensions of the slice [S2, unofficial].
- `sliceAccess(i, j)`: Function mapping 2D slice coordinates to 3D volume indices [S2, unofficial].

**Data Structures:**
- `planeMatrix`: 4x4 matrix, initialized to identity [S1, S2, unofficial].
- `axisInIJK`, `firstDirection`, `secondDirection`: 3D vectors [S2, unofficial].
- `dimensions`: Array `[xLength, yLength, zLength]` derived from `volume.RASDimensions` [S1, S2, unofficial].

**Steps:**

1.  **Initialize State:**
    Set `planeMatrix` to identity. Initialize `axisInIJK`, `firstDirection`, `secondDirection`, `firstSpacing`, `secondSpacing`, `IJKIndex`, and `positionOffset` [S1, S2, unofficial]. Set `dimensions` to `[xLength, yLength, zLength]` from `volume.RASDimensions` [S1, S2, unofficial].

2.  **Configure Axis-Specific Geometry:**
    Switch on `axis` to set direction vectors, spacings, and initial indices [S1, S2, unofficial]:
    -   **If `axis` is 'x':**
        -   `axisInIJK = (1, 0, 0)`
        -   `firstDirection = (0, 0, -1)`
        -   `secondDirection = (0, -1, 0)`
        -   `firstSpacing = spacing[2]` (z-spacing) [S1, S2, unofficial].
        -   `secondSpacing = spacing[1]` (y-spacing) [S1, S2, unofficial].
        -   `IJKIndex = (RASIndex, 0, 0)`
        -   Apply Y-rotation of $\pi/2$ to `planeMatrix` [S1, S2, unofficial].
        -   `positionOffset = (RASDimensions[0] - 1) / 2` [S1, S2, unofficial].
        -   Set plane position to `(RASIndex - positionOffset, 0, 0)` [S2, unofficial].
    -   **If `axis` is 'y':**
        -   `axisInIJK = (0, 1, 0)`
        -   `firstDirection = (1, 0, 0)`
        -   `secondDirection = (0, 0, 1)`
        -   `firstSpacing = spacing[0]` (x-spacing) [S1, S2, unofficial].
        -   `secondSpacing = spacing[2]` (z-spacing) [S1, S2, unofficial].
        -   `IJKIndex = (0, RASIndex, 0)`
        -   Apply X-rotation of $-\pi/2$ to `planeMatrix` [S1, S2, unofficial].
        -   `positionOffset = (RASDimensions[1] - 1) / 2` [S1, S2, unofficial].
        -   Set plane position to `(0, RASIndex - positionOffset, 0)` [S2, unofficial].
    -   **If `axis` is 'z' (default):**
        -   `axisInIJK = (0, 0, 1)`
        -   `firstDirection = (1, 0, 0)`
        -   `secondDirection = (0, -1, 0)`
        -   `firstSpacing = spacing[0]` (x-spacing) [S1, S2, unofficial].
        -   `secondSpacing = spacing[1]` (y-spacing) [S1, S2, unofficial].
        -   `IJKIndex = (0, 0, RASIndex)`
        -   `positionOffset = (RASDimensions[2] - 1) / 2` [S1, S2, unofficial].
        -   Set plane position to `(0, 0, RASIndex - positionOffset)` [S1, S2, unofficial].

3.  **Transform Directions to IJK Space:**
    If not in segmentation mode, apply `volume.inverseMatrix` to `firstDirection`, `secondDirection`, and `axisInIJK`, then normalize the resulting vectors [S2, unofficial]. This transforms the RAS-space directions into the volume's IJK grid space [S1, unofficial].

4.  **Calculate IJK Index:**
    Calculate the final `IJKIndex` by rounding the component of the transformed `IJKIndex` vector along `axisInIJK` [S2, unofficial].

5.  **Determine Slice Dimensions:**
    Identify `iDirection`, `jDirection`, `kDirection` from `[firstDirection, secondDirection, axisInIJK]` by finding the vector with the highest absolute dot product with base vectors `[1,0,0]`, `[0,1,0]`, `[0,0,1]` respectively (threshold > 0.9) [S2, unofficial].
    Assign `firstDirection.arglet = 'i'` and `secondDirection.arglet = 'j'` [S2, unofficial].
    Calculate `iLength = floor(|firstDirection \cdot dimensions|)` and `jLength = floor(|secondDirection \cdot dimensions|)` [S2, unofficial].
    Calculate `planeWidth = |iLength \times firstSpacing|` and `planeHeight = |jLength \times secondSpacing|` [S2, unofficial].

6.  **Generate Slice Access Function:**
    Define `sliceAccess(i, j)` to map 2D slice coordinates to 3D volume indices [S2, unofficial]:
    -   Determine `si`, `sj`, `sk` based on whether the direction matches `axisInIJK` or uses arglets [S2, unofficial].
    -   Invert indices if the direction dot product with base vectors is negative [S2, unofficial].
    -   Call `volume.access(accessI, accessJ, accessK)` [S2, unofficial].

7.  **Update Geometry and Buffers:**
    -   Set `this.sliceAccess = extracted.sliceAccess`, `this.jLength = extracted.jLength`, `this.iLength = extracted.iLength`, `this.matrix = extracted.matrix` [S1, unofficial].
    -   Resize canvas: `this.canvas.width = extracted.planeWidth`, `this.canvas.height = extracted.planeHeight` [S1, unofficial].
    -   Resize buffer: `this.canvasBuffer.width = this.iLength`, `this.canvasBuffer.height = this.jLength` [S1, unofficial].
    -   Dispose existing geometry if present: `if (this.geometry) this.geometry.dispose()` [S1, unofficial].
    -   Create new `PlaneBufferGeometry(extracted.planeWidth, extracted.planeHeight)` [S1, unofficial].
    -   Set `geometryNeedsUpdate` to false [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def extract_perpendicular_slice_geometry(volume, axis, ras_index):
    # 1. Initialize
    plane_matrix = [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]
    dimensions = volume.RASDimensions
    spacing = volume.spacing
    
    axis_in_ijk = [0.0, 0.0, 0.0]
    first_direction = [0.0, 0.0, 0.0]
    second_direction = [0.0, 0.0, 0.0]
    ijk_index = [0.0, 0.0, 0.0]
    position_offset = 0.0
    
    # 2. Configure based on axis
    if axis == 'x':
        axis_in_ijk = [1.0, 0.0, 0.0]
        first_direction = [0.0, 0.0, -1.0]
        second_direction = [0.0, -1.0, 0.0]
        first_spacing = spacing[2]
        second_spacing = spacing[1]
        ijk_index = [float(ras_index), 0.0, 0.0]
        plane_matrix = rotate_y(plane_matrix, math.pi / 2)
        position_offset = (dimensions[0] - 1) / 2.0
    elif axis == 'y':
        axis_in_ijk = [0.0, 1.0, 0.0]
        first_direction = [1.0, 0.0, 0.0]
        second_direction = [0.0, 0.0, 1.0]
        first_spacing = spacing[0]
        second_spacing = spacing[2]
        ijk_index = [0.0, float(ras_index), 0.0]
        plane_matrix = rotate_x(plane_matrix, -math.pi / 2)
        position_offset = (dimensions[1] - 1) / 2.0
    else: # axis == 'z'
        axis_in_ijk = [0.0, 0.0, 1.0]
        first_direction = [1.0, 0.0, 0.0]
        second_direction = [0.0, -1.0, 0.0]
        first_spacing = spacing[0]
        second_spacing = spacing[1]
        ijk_index = [0.0, 0.0, float(ras_index)]
        position_offset = (dimensions[2] - 1) / 2.0

    # 3. Transform directions to IJK space
    first_direction = normalize(transform_vector_3x3(volume.inverseMatrix, first_direction))
    second_direction = normalize(transform_vector_3x3(volume.inverseMatrix, second_direction))
    axis_in_ijk = normalize(transform_vector_3x3(volume.inverseMatrix, axis_in_ijk))
    
    # 4. Calculate IJK Index
    transformed_ijk_index = transform_vector_3x3(volume.inverseMatrix, ijk_index)
    # Round the component along the axis
    axis_idx = axis_in_ijk.index(1.0)
    ijk_index = [0.0, 0.0, 0.0]
    ijk_index[axis_idx] = round(transformed_ijk_index[axis_idx])
    
    # 5. Determine Dimensions
    i_length = math.floor(abs(dot(first_direction, dimensions)))
    j_length = math.floor(abs(dot(second_direction, dimensions)))
    
    plane_width = abs(i_length * first_spacing)
    plane_height = abs(j_length * second_spacing)
    
    # 6. Define Slice Access
    def slice_access(i, j):
        access_i = ijk_index[0]
        access_j = ijk_index[1]
        access_k = ijk_index[2]
        
        # Apply i offset along first_direction
        if abs(dot(first_direction, [1,0,0])) > 0.9:
            access_i += round(i * first_spacing / spacing[0])
            if dot(first_direction, [1,0,0]) < 0: access_i = -access_i
        elif abs(dot(first_direction, [0,1,0])) > 0.9:
            access_j += round(i * first_spacing / spacing[1])
            if dot(first_direction, [0,1,0]) < 0: access_j = -access_j
        elif abs(dot(first_direction, [0,0,1])) > 0.9:
            access_k += round(i * first_spacing / spacing[2])
            if dot(first_direction, [0,0,1]) < 0: access_k = -access_k
            
        # Apply j offset along second_direction
        if abs(dot(second_direction, [1,0,0])) > 0.9:
            access_i += round(j * second_spacing / spacing[0])
            if dot(second_direction, [1,0,0]) < 0: access_i = -access_i
        elif abs(dot(second_direction, [0,1,0])) > 0.9:
            access_j += round(j * second_spacing / spacing[1])
            if dot(second_direction, [0,1,0]) < 0: access_j = -access_j
        elif abs(dot(second_direction, [0,0,1])) > 0.9:
            access_k += round(j * second_spacing / spacing[2])
            if dot(second_direction, [0,0,1]) < 0: access_k = -access_k
            
        return volume.access(access_i, access_j, access_k)

    return {
        'planeMatrix': plane_matrix,
        'firstDirection': first_direction,
        'secondDirection': second_direction,
        'firstSpacing': first_spacing,
        'secondSpacing': second_spacing,
        'IJKIndex': ijk_index,
        'positionOffset': position_offset,
        'iLength': i_length,
        'jLength': j_length,
        'planeWidth': plane_width,
        'planeHeight': plane_height,
        'sliceAccess': slice_access
    }

def rotate_y(matrix, angle):
    c, s = math.cos(angle), math.sin(angle)
    m = matrix
    m[0][0], m[0][2] = m[0][0]*c + m[0][2]*s, m[0][0]*-s + m[0][2]*c
    m[1][0], m[1][2] = m[1][0]*c + m[1][2]*s, m[1][0]*-s + m[1][2]*c
    m[2][0], m[2][2] = m[2][0]*c + m[2][2]*s, m[2][0]*-s + m[2][2]*c
    return m

def rotate_x(matrix, angle):
    c, s = math.cos(angle), math.sin(angle)
    m = matrix
    m[1][1], m[1][2] = m[1][1]*c + m[1][2]*s, m[1][1]*-s + m[1][2]*c
    m[2][1], m[2][2] = m[2][1]*c + m[2][2]*s, m[2][1]*-s + m[2][2]*c
    return m

def transform_vector_3x3(matrix, vec):
    # Extract top-left 3x3 from a 4x4 matrix
    m3 = [row[:3] for row in matrix]
    res = [0.0, 0.0, 0.0]
    for i in range(3):
        res[i] = sum(m3[i][j] * vec[j] for j in range(3))
    return res

def normalize(vec):
    mag = math.sqrt(sum(v*v for v in vec))
    if mag == 0: return vec
    return [v/mag for v in vec]

def dot(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))
```

## Subtopics

### [AxisCut](18858-axiscut.md)
AxisCut is a filter that cuts a hypertree grid using axis-aligned planes, producing 2D Adaptive Mesh Refinement (AMR) outputs. It is distinguished from its sibling [PlaneCutter](21913-planecutter.md) by its speed and output format: AxisCut produces 2D AMR representations suitable for visualization, whereas PlaneCutter produces conforming polygonal mesh data.

### [2D Slice Coordinate Mapping](21041-2d-slice-coordinate-mapping.md)
This method maps 2D screen coordinates $(u, v)$ to 3D voxel indices $(x, y, z)$ for a specific perpendicular slice extracted from a 3D volume array, handling axis-specific memory layouts and vertical flip conventions. It differs from [AxisCut](18858-axiscut.md) by explicitly defining the coordinate transformation logic for rendering, and from [Patient-Aligned MPR Plane Construction](21407-patient-aligned-mpr-plane-construction.md) by assuming fixed anatomical axes (x, y, z) rather than arbitrary patient-aligned planes [G].

### [Patient-Aligned MPR Plane Construction](21407-patient-aligned-mpr-plane-construction.md)
Patient-Aligned MPR Plane Construction generates a geometric plane aligned with standard patient anatomical axes (LPS coordinate system) for multi-planar reformation. It solves the problem of defining the spatial orientation and origin of axial, coronal, or sagittal slices from a volumetric dataset, enabling visualization of structures in non-acquisition planes. It differs from [Perpendicular Slice Extraction Geometry](7503-perpendicular-slice-extraction-geometry.md) by explicitly enforcing anatomical alignment (LPS axes) rather than arbitrary perpendicularity to a user-defined axis, and from [AxisCut](18858-axiscut.md) by supporting all three standard anatomical planes rather than a single axis-aligned cut.

### [Plane Slab Display](22528-plane-slab-display.md)
Plane Slab Display renders sequential slabs of volumetric data along a specified axis (x, y, or z) by stepping through grid indices. It solves the problem of visualizing a sequence of slices as a continuous animation or progression, allowing the user to traverse the volume depth. It differs from [AxisCut](18858-axiscut.md) by explicitly managing a slab thickness and a stepping increment per frame, rather than just defining a static cut plane.

### Tilted Slab Display
An image display mode showing a slab of data at an arbitrary angle relative to the data axes, defined by a normal vector and offset [S3]. The position along the axis is calculated as $d = (p, \text{axis})$, where $d$ is the position, $p$ is a point on the slab, and $\text{axis}$ is the axis vector [S3]. Parameters include `tiltedSlabAxis` (vector perpendicular to the slab), `tiltedSlabOffset` (position along the axis), `tiltedSlabPlaneCount` (thickness in planes), and `tiltedSlabSpacing` (spacing in Angstroms) [S3]. The initial state is perpendicular to the line of sight, centered at the display region center, with thickness set to 1/5 of the planes in the display region along the least-dimension axis (X, Y, or Z), and spacing equal to the smallest grid spacing among X, Y, or Z [S3].

### Volume Tiling
Creates a single-plane volume by tiling slices of a source volume perpendicular to a specified axis [S3]. Slices are extracted with spacing `pstep` (default 1) and trimmed by `i` grid units (default 0) on all four edges [S3]. Slices are arranged into a grid of `rows` and `columns` (computed for near-square if not supplied) [S3]. The `fillOrder` (default 'ulh') specifies the tiling pattern: first two characters define the starting corner (u/l for upper/lower, l/r for left/right), the third character defines the direction (h for horizontal, v for vertical), and an optional fourth character 'r' reverses the slice order [S3].

### Orthogonal Planes Display
Displays planes perpendicular to the X, Y, and/or Z data axes within the current display region [S3]. It also shows data values on the six box faces of the current display region [S3]. The `orthoplanes` parameter accepts values 'xyz', 'xy', 'yz', 'xz', or 'off' [S3]. The `positionPlanes` parameter specifies plane locations along axes by integer grid indices (default 0,0,0 or the lowest indices in the current display region) [S3]. Orthogonal planes and box-face planes automatically use image display style, opaque color mode, and an outline; turning them off restores auto8 color mode [S3].

## Operating characteristics
Not given in the sources.

## Background
Originating from implementations in medical imaging visualization tools such as Vis2 and ChimeraX, this method addresses the need for efficient extraction of orthogonal slices from volumetric datasets [S1, S2, unofficial][S3]. It is widely used in multi-planar reformation (MPR) and orthogonal plane display modes [S1, unofficial][S3].

## Sources
[S1] Pointifix/Vis2_Schott2010, https://github.com/Pointifix/Vis2_Schott2010, fetched 2026-10-26 (unofficial)
[S2] PeterC-DLS/webgl_volume_demo, https://github.com/PeterC-DLS/webgl_volume_demo, fetched 2026-10-27 (unofficial)
[S3] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
