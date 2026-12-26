# Procedural Point Rendering with Billboard Transformation

Also called: GPU Instancing Setup, Procedural Instancing Configuration

## Overview
A rendering technique using Unity procedural instancing to render surface points as billboards [S1, unofficial]. It transforms a grid-based point cloud into world space, orients each point to face the camera, and scales them based on a step size [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `_SurfacePoints`: A structured buffer of `float4` where `xyz` stores the point position and `w` stores the alpha value [S1, unofficial].
*   **Input:** `_GridToWorld`: A 4×4 matrix used to transform point indices from grid space to world space [S1, unofficial].
*   **Input:** `_ViewDir`: The view direction vector used to orient the billboards towards the camera [S1, unofficial].
*   **Input:** `_Step`: A scalar value used to scale the object's local axes in the transformation matrix [S1, unofficial].
*   **Input:** `_PointSize`: A scalar subtracted from `BASE_POINTSIZE` to determine the scaling factor [S1, unofficial].
*   **Input:** `BASE_POINTSIZE`: A constant value of `4.0` [S1, unofficial].
*   **Input:** `_IsoVals`: An array containing isovalue data indexed by instance ID [S1, unofficial].
*   **Input:** `_PointBrightness`: A scalar brightness parameter [S1, unofficial].
*   **Input:** `BASE_BRIGHTNESS`: A constant brightness scaling factor [G].
*   **Output:** Instance matrices and alpha values configured per `unity_InstanceID` for procedural instancing [S1, unofficial].

**Data Structures:**
*   `_SurfacePoints`: Structured buffer of `float4`.
    *   `xyz`: Point position in grid space.
    *   `w`: Alpha value (opacity) [S1, unofficial].

**Parameters:**
*   `_Step`: Grid spacing/scaling factor [S1, unofficial].
*   `_PointSize`: User-adjustable point size parameter [S1, unofficial].
*   `BASE_POINTSIZE`: Constant value `4.0` [S1, unofficial].
*   `BASE_BRIGHTNESS`: Constant value for brightness scaling [G].

**Steps:**
1.  **Map Instance ID to Grid Coordinate:** Convert the `unity_InstanceID` to a 3D grid coordinate $(x, y, z)$ using `oneDToThreeD` [S1, unofficial].
2.  **Calculate World Position:** Shift the grid coordinate to origin: $p_{\text{grid}} = (x, y, z) - 0.5$ [S1, unofficial]. Scale by step size: $p_{\text{scaled}} = p_{\text{grid}} \times \text{\_Step}$ [S1, unofficial]. Add half-step offset: $p_{\text{offset}} = p_{\text{scaled}} + 0.5 \times \text{\_Step}$ [S1, unofficial]. Transform to world space: $pos = \text{\_GridToWorld} \times p_{\text{offset}}$ [S1, unofficial].
3.  **Set Scale:** Calculate scale factor: $s = \frac{\text{\_Step}}{\text{BASE\_POINTSIZE} - \text{\_PointSize}}$ [S1, unofficial]. Set the diagonal elements of the instance's world matrix ($m_{00}, m_{11}, m_{22}$) to $s$ [S1, unofficial].
4.  **Orient Billboard:** Construct a view-dependent rotation matrix using a `look_at` matrix [S1, unofficial]. Eye position: $pos$. Target position: $pos - \text{\_ViewDir} \times 1000$ [S1, unofficial]. Up vector: $(0, 1, 0)$. Multiply the current world matrix by this rotation matrix to orient the billboard to face the camera [S1, unofficial].
5.  **Set Color:** Retrieve isovalue: $v = \text{\_IsoVals}[\text{unity\_InstanceID}]$ [S1, unofficial]. Calculate color: $c = v \times (\text{BASE\_BRIGHTNESS} - \text{\_PointBrightness})$ [S1, unofficial].
6.  **Alpha Handling:** In `ConfigureProcedural`, retrieve the point position from `_SurfacePoints` using `unity_InstanceID`, transform it to world space using `_GridToWorld`, and extract the alpha value into `_Alpha` [S1, unofficial]. Discard points with alpha $< 1.0$ in the `clip_float` function to hide invalid or empty points [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def configure_procedural_instance(unity_InstanceID, _SurfacePoints, _GridToWorld, _ViewDir, _Step, _PointSize, _IsoVals, _PointBrightness, grid_dims):
    BASE_POINTSIZE = 4.0
    BASE_BRIGHTNESS = 1.0  # Standard brightness constant [G]

    # 1. Map Instance ID to 3D Grid Coordinate
    x, y, z = oneDToThreeD(unity_InstanceID, grid_dims)

    # 2. Calculate World Position
    p_grid = (x - 0.5, y - 0.5, z - 0.5)
    p_scaled = (p_grid[0] * _Step, p_grid[1] * _Step, p_grid[2] * _Step)
    p_offset = (p_scaled[0] + 0.5 * _Step, p_scaled[1] + 0.5 * _Step, p_scaled[2] + 0.5 * _Step)
    pos = transform_point(_GridToWorld, p_offset)

    # 3. Set Scale
    scale_factor = _Step / (BASE_POINTSIZE - _PointSize)

    # 4. Orient Billboard
    target = (pos[0] - _ViewDir[0] * 1000.0, pos[1] - _ViewDir[1] * 1000.0, pos[2] - _ViewDir[2] * 1000.0)
    up = (0.0, 1.0, 0.0)
    rotation_matrix = look_at_matrix(pos, target, up)

    # 5. Set Color
    isovalue = _IsoVals[unity_InstanceID]
    color = isovalue * (BASE_BRIGHTNESS - _PointBrightness)

    # 6. Alpha Handling
    alpha = _SurfacePoints[unity_InstanceID].w
    if alpha < 1.0:
        discard()  # Shader intrinsic to hide invalid points [G]

    return {
        'position': pos,
        'scale': scale_factor,
        'rotation': rotation_matrix,
        'color': color,
        'alpha': alpha
    }

def oneDToThreeD(idx, grid_dims):
    # Unpack 1D instance ID to 3D grid coordinate [G]
    grid_x, grid_y, grid_z = grid_dims
    x = idx % grid_x
    y = (idx // grid_x) % grid_y
    z = idx // (grid_x * grid_y)
    return x, y, z

def transform_point(matrix, point):
    # Applies 4x4 column-major matrix to 3D point using homogeneous coordinates [G]
    w = matrix[3][0]*point[0] + matrix[3][1]*point[1] + matrix[3][2]*point[2] + matrix[3][3]
    x = (matrix[0][0]*point[0] + matrix[0][1]*point[1] + matrix[0][2]*point[2] + matrix[0][3]) / w
    y = (matrix[1][0]*point[0] + matrix[1][1]*point[1] + matrix[1][2]*point[2] + matrix[1][3]) / w
    z = (matrix[2][0]*point[0] + matrix[2][1]*point[1] + matrix[2][2]*point[2] + matrix[2][3]) / w
    return (x, y, z)

def look_at_matrix(eye, target, up):
    # Standard look-at matrix construction [G]
    z_axis = normalize(subtract(eye, target))
    x_axis = normalize(cross(up, z_axis))
    y_axis = cross(z_axis, x_axis)
    return [
        [x_axis[0], y_axis[0], z_axis[0], 0],
        [x_axis[1], y_axis[1], z_axis[1], 0],
        [x_axis[2], y_axis[2], z_axis[2], 0],
        [0, 0, 0, 1]
    ]

def subtract(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/length, v[1]/length, v[2]/length)
```

## Subtopics

### Billboard Rendering with Metaballs
A variant where billboards are placed at the centers of metaballs representing cloud density [S2]. It constructs a continuous density field by taking weighted interpolation with all neighboring cells [S2]. Billboards are sorted based on distance to the sun or viewpoint and projected onto the image plane [S2]. It accounts for single scattering of light, sunlight, transmitted color from the sky, and attenuation from cloud particles to compute illumination [S2].

## Operating characteristics
**Time and Memory Complexity:**
*   Not given in the sources.

**Measured Performance:**
*   Not given in the sources.

**Scaling:**
*   Not given in the sources.

**Strengths and Limitations:**
*   Strengths: Simple to implement using standard instancing APIs; effective for visualizing discrete surface points or particles [S1, unofficial].
*   Limitations: Requires explicit point data; alpha testing discards points, which can lead to transparency artifacts if not handled carefully [S1, unofficial].

**When to Use:**
*   Use when rendering explicit surface points or particles that need to face the camera [S1, unofficial].

## Background
Originated in the context of Unity procedural instancing for rendering isosurfaces or surface points [S1, unofficial]. The technique is part of a broader set of methods for rendering volumetric data as geometry [S1, unofficial].

## Sources
[S1] vinceniko/Isosurface, https://github.com/vinceniko/Isosurface, fetched 2026-10-27 (unofficial)
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
