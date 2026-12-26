# Dynamic Cropping with vtkImageCroppingWidget

Also called: Volume Cropping with Clipping Planes, vtkImageCroppingWidget Cropping

## Overview
A technique to dynamically clip volume rendering data by converting a widget-defined axis-aligned bounding box in index space into world-space clipping planes for the volume mapper [S2, unofficial]. It differs from [Interactive Box Clipping](17032-interactive-box-clipping.md) by operating on index-space bounds and explicitly transforming them to world space, rather than relying on camera-aligned or arbitrary clipping planes [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Volume image data with an index-to-world transformation matrix, widget state defining an axis-aligned bounding box in index space $(i_{\min}, i_{\max}, j_{\min}, j_{\max}, k_{\min}, k_{\max})$ [S2, unofficial].
- Output: A volume mapper configured with six world-space clipping planes that restrict the ray casting to the defined box [S1, S2, unofficial].

**Data Structures:**
- Widget state: 6-tuple of index coordinates representing the bounding box [S2, unofficial].
- Clipping plane: Defined by a normal vector $\mathbf{n}$ and an origin point $\mathbf{o}$. The plane equation is $\mathbf{n} \cdot (\mathbf{x} - \mathbf{o}) = 0$ [G: standard plane representation].
- Volume mapper: Holds a list of clipping planes and applies them during ray casting [S1, S2, unofficial].

**Steps:**
1. Retrieve the axis-aligned bounding box bounds $(i_{\min}, i_{\max}, j_{\min}, j_{\max}, k_{\min}, k_{\max})$ from the widget state [S2, unofficial].
2. Extract the rotation component from the image data's index-to-world transformation matrix [S1, S2, unofficial].
3. Convert the index-space minimum corner and maximum corner to world space using the full index-to-world transformation [S2, unofficial].
4. Rotate the canonical axis-aligned unit vectors using the extracted rotation component to obtain world-space normals [S2, unofficial].
5. Construct six clipping planes by pairing each rotated normal with the appropriate world-space origin [S2, unofficial].
6. Clear existing clipping planes from the volume mapper and add the newly constructed planes [S1, S2, unofficial].

**Parameters (typical values from [S2, unofficial]):**
- `sampleDistance`: 1.1
- `scalarOpacityUnitDistance`: 3.0
- `gradientOpacityMinimumValue`: 2
- `gradientOpacityMaximumValue`: 20
- `ambient`: 0.2
- `diffuse`: 0.7
- `specular`: 0.3
- `specularPower`: 8.0

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple

class Plane:
    def __init__(self, normal: List[float], origin: List[float]):
        self.normal = normal
        self.origin = origin

def get_cropping_planes(index_to_world: List[List[float]], ijk_bounds: Tuple[float, float, float, float, float, float]) -> List[Plane]:
    """
    Converts index-space bounding box bounds to world-space clipping planes.
    index_to_world: 4x4 transformation matrix (row-major).
    ijk_bounds: (i_min, i_max, j_min, j_max, k_min, k_max).
    """
    i_min, i_max, j_min, j_max, k_min, k_max = ijk_bounds

    # Extract 3x3 rotation matrix from 4x4 index-to-world matrix
    # Standard orthogonal transformation layout places rotation in the upper-left 3x3
    R = [
        [index_to_world[0][0], index_to_world[0][1], index_to_world[0][2]],
        [index_to_world[1][0], index_to_world[1][1], index_to_world[1][2]],
        [index_to_world[2][0], index_to_world[2][1], index_to_world[2][2]]
    ]

    def rotate_vec(vec: List[float]) -> List[float]:
        return [
            R[0][0]*vec[0] + R[0][1]*vec[1] + R[0][2]*vec[2],
            R[1][0]*vec[0] + R[1][1]*vec[1] + R[1][2]*vec[2],
            R[2][0]*vec[0] + R[2][1]*vec[1] + R[2][2]*vec[2]
        ]

    # Convert index-space corners to world space
    origin = [
        index_to_world[0][0]*i_min + index_to_world[0][1]*j_min + index_to_world[0][2]*k_min + index_to_world[0][3],
        index_to_world[1][0]*i_min + index_to_world[1][1]*j_min + index_to_world[1][2]*k_min + index_to_world[1][3],
        index_to_world[2][0]*i_min + index_to_world[2][1]*j_min + index_to_world[2][2]*k_min + index_to_world[2][3]
    ]
    corner = [
        index_to_world[0][0]*i_max + index_to_world[0][1]*j_max + index_to_world[0][2]*k_max + index_to_world[0][3],
        index_to_world[1][0]*i_max + index_to_world[1][1]*j_max + index_to_world[1][2]*k_max + index_to_world[1][3],
        index_to_world[2][0]*i_max + index_to_world[2][1]*j_max + index_to_world[2][2]*k_max + index_to_world[2][3]
    ]

    # Canonical axis normals and corresponding origins
    axes = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    origins = [origin, corner, origin, corner, origin, corner]

    planes = []
    for n, o in zip(axes, origins):
        planes.append(Plane(normal=rotate_vec(n), origin=o))
    return planes

def update_volume_mapper(volume_mapper: object, planes: List[Plane]) -> None:
    """
    Clears existing clipping planes and adds new ones to the mapper.
    volume_mapper: Object with RemoveAllClippingPlanes() and AddClippingPlane(plane) methods.
    """
    volume_mapper.RemoveAllClippingPlanes()
    for plane in planes:
        volume_mapper.AddClippingPlane(plane)
```

**Edge Cases and Pitfalls:**
- Degenerate bounds: If $\min > \max$ for any axis, the resulting planes will be malformed or inverted. Validate bounds before construction [G].
- Transformation precision: The index-to-world matrix must accurately represent rotation and translation; errors propagate directly to plane positions [S1, S2, unofficial].
- Non-uniform spacing: The method assumes the index-to-world matrix handles scaling; if spacing is non-uniform, the rotation extraction must isolate the rotational component correctly [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per update for plane conversion and mapper update, given a fixed 6-plane set [G].
- **Memory Complexity:** $O(1)$ additional memory for plane storage [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Rendering cost scales with the volume of the cropped region; smaller crops reduce ray casting work [G].
- **Strengths:** Direct index-space interaction simplifies widget implementation; explicit world-space conversion ensures correct clipping for rotated volumes [S2, unofficial].
- **Limitations:** Restricted to axis-aligned boxes in index space; requires manual plane management on the mapper [S1, S2, unofficial].
- **When to Use:** Interactive exploration of rotated or spaced volumes where axis-aligned cropping is sufficient [S2, unofficial].
- **When Not to Use:** When camera-aligned or arbitrary polygon clipping is required [G].

## Background
The method originates from VTK's interaction widget system, specifically adapted for JavaScript via `@kitware/vtk.js` [S1, S2, unofficial]. It is widely used in medical visualization and DICOM viewers to allow rapid inspection of volumetric datasets by cropping out irrelevant regions [S1, S2, unofficial]. The approach separates widget state management from rendering logic by explicitly converting index-space bounds to world-space planes [S2, unofficial].

## Sources
[S1] tarksalah1/Medical-Visualization-Using-VTK, https://github.com/tarksalah1/Medical-Visualization-Using-VTK, fetched 2026-10-27 (unofficial)
[S2] abbas695/DICOM-image-viewer, https://github.com/abbas695/DICOM-image-viewer, fetched 2026-10-27 (unofficial)
