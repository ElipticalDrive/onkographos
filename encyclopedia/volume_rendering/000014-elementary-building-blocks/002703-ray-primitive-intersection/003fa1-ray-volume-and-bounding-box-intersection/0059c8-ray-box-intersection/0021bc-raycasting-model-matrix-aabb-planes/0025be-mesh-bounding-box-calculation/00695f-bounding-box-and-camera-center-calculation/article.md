# Bounding Box and Camera Center Calculation

Also called: AABB and Camera Setup, CenteredView Calculation, Scene Center and Radius Calculation

## Overview
This method computes the geometric center and bounding radius of a voxel grid to position cameras and set clipping planes [S1, unofficial]. For meshes, it computes the axis-aligned bounding box and calculates an orthographic or perspective camera center position based on the maximum edge length and a 45-degree field of view [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A voxel grid or set of vertices with known minimum and maximum bounds ($bounds\_min$, $bounds\_max$) [S1, S2, unofficial].
- Output: A camera center position ($C$), a bounding radius ($R$), and a transform matrix [S1, S2, unofficial].

**Data Structures:**
- `CenteredView`: A structure containing a transformation matrix (`transform`) and a camera center vector (`cameracenter`) [S2, unofficial].
- `VoxelGrid`: A data structure containing `bounds_min` and `bounds_max` vectors [S1, unofficial].

**Steps:**
1. Retrieve the minimum and maximum bounds of the scene [S1, S2, unofficial]. If starting from vertices, iterate through all vertices to find the minimum and maximum coordinates for each axis ($x, y, z$) [S2, unofficial].
2. Calculate the center coordinates ($C_x, C_y, C_z$) as the average of the minimum and maximum bounds for each axis [S1, S2, unofficial].
3. Calculate the edge lengths ($dx, dy, dz$) as the differences between maximum and minimum bounds [S1, S2, unofficial].
4. Compute the bounding radius ($R$) as half the Euclidean diagonal of the bounding box [S1, unofficial].
5. Determine the camera center position [S2, unofficial]. For a 45-degree field of view, calculate the camera Z position ($Z_{cam}$) relative to the maximum Z bound ($Z_{max}$) and the maximum X or Y edge length ($E_{max}$) [S2, unofficial].

**Formulas:**
- Center:
  $$C_x = \frac{bounds\_min.x + bounds\_max.x}{2.0}$$
  $$C_y = \frac{bounds\_min.y + bounds\_max.y}{2.0}$$
  $$C_z = \frac{bounds\_min.z + bounds\_max.z}{2.0}$$
  [S1, unofficial]

- Radius:
  $$R = \frac{\sqrt{(bounds\_max.x - bounds\_min.x)^2 + (bounds\_max.y - bounds\_min.y)^2 + (bounds\_max.z - bounds\_min.z)^2}}{2.0}$$
  [S1, unofficial]

- Camera Z (FOV-based):
  $$Z_{cam} = Z_{max} + \frac{E_{max}}{\tan(22.5^\circ)}$$
  Where $E_{max} = \max(bounds\_max.x - bounds\_min.x, bounds\_max.y - bounds\_min.y)$ and the field of view is $45^\circ$ [S2, unofficial].

**Parameters:**
- Field of View (FOV): $45^\circ$ for the FOV-based approach [S2, unofficial].
- Grid: The voxel data structure containing bounds [S1, unofficial].

**Edge Cases and Pitfalls:**
- Degenerate bounds (zero volume) cause $E_{max} = 0$, resulting in a camera center at $Z_{max}$ [G].
- Precision: Use floating-point arithmetic for center and radius calculations to avoid integer truncation errors [G].
- Coordinate systems: Ensure consistency between the bounding box coordinate system and the camera coordinate system [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_bounding_box_and_camera_center(vertices_or_bounds):
    """
    Calculate the center, radius, and camera center for a voxel grid or mesh.
    
    Args:
        vertices_or_bounds: Either a list of vertices (x, y, z) or a structure 
                            with bounds_min and bounds_max.
    
    Returns:
        center: (x, y, z) tuple
        radius: float
        camera_center: (x, y, z) tuple
    """
    # Step 1: Retrieve bounds
    if isinstance(vertices_or_bounds, list):
        min_x = min_y = min_z = float('inf')
        max_x = max_y = max_z = float('-inf')
        for v in vertices_or_bounds:
            min_x = min(min_x, v.x)
            max_x = max(max_x, v.x)
            min_y = min(min_y, v.y)
            max_y = max(max_y, v.y)
            min_z = min(min_z, v.z)
            max_z = max(max_z, v.z)
    else:
        min_x, min_y, min_z = vertices_or_bounds.bounds_min
        max_x, max_y, max_z = vertices_or_bounds.bounds_max

    # Step 2: Calculate center
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    center_z = (min_z + max_z) / 2.0
    center = (center_x, center_y, center_z)

    # Step 3: Calculate edge lengths
    dx = max_x - min_x
    dy = max_y - min_y
    dz = max_z - min_z

    # Step 4: Compute radius
    radius = math.sqrt(dx**2 + dy**2 + dz**2) / 2.0

    # Step 5: Determine camera center (FOV-based, 45 degrees)
    e_max = max(dx, dy)
    tan_half_fov = math.tan(math.radians(45.0 / 2.0))
    
    camera_z = max_z + e_max / tan_half_fov
    camera_center = (center_x, center_y, camera_z)

    return center, radius, camera_center
```

## Subtopics

### Bounding Cube Creation
Creates a cube bounding the scene, often used for uniform scaling. Choose when a cubic volume is required for texture mapping or uniform sampling [G]. [Bounding Cube Creation](4007-bounding-cube-creation.md)

### Character Bounding Box Initialization
Specialized for character models, often using hierarchical bounding boxes. Choose for animated characters where global bounds may be insufficient [G]. [Character Bounding Box Initialization](4016-character-bounding-box-initialization.md)

### Volume Bounds Computation
Computes bounds for volume data, often considering density thresholds. Choose when the volume has empty regions that should be excluded from the bounding box [G]. [Volume Bounds Computation](5114-volume-bounds-computation.md)

### Host-side Bounding Box Computation
Computes bounds on the CPU for transfer to GPU. Choose when minimizing GPU compute overhead is critical [G]. [Host-side Bounding Box Computation](13468-host-side-bounding-box-computation.md)

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of vertices or voxels, as it requires a single pass to find min/max bounds [S2, unofficial]. For voxel grids, bounds are typically pre-computed, making this step $O(1)$ [S1, unofficial].
- **Memory Complexity**: $O(1)$ additional memory, storing only min/max values and the center/radius [G].
- **Measured Performance**: Not given in the sources [S1, S2, unofficial].
- **Scaling**: Linear with the number of vertices [S2, unofficial].
- **Strengths**: Simple and fast for static scenes [G].
- **Limitations**: Does not account for object orientation or non-axis-aligned extents [G].
- **When to Use**: Initial camera setup [G].
- **When Not to Use**: Not given in the sources [S1, S2, unofficial].

## Background
Not given in the sources [S1, S2, unofficial].

## Sources
[S1] nath54/NaxelEditor, https://github.com/nath54/NaxelEditor, fetched 2026-10-27 (unofficial)
[S2] Conradyen/Slice-Base-Volume-Rendering, https://github.com/Conradyen/Slice-Base-Volume-Rendering, fetched 2026-10-27 (unofficial)
