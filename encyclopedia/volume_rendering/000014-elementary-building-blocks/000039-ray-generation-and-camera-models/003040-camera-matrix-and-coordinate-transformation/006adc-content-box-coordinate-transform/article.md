# Content Box Coordinate Transform

Also called: applyContentBoxTransform

## Overview
The Content Box Coordinate Transform maps a 3D bounding box defined in a source coordinate system into the canonical Z-up tile coordinate system used by 3D Tiles [S1, unofficial]. It solves the problem of spatial consistency in hierarchical tilesets by ensuring that oriented bounding boxes (OBBs) are correctly aligned with the tile's local frame before serialization [S1, unofficial]. It differs from [NDC Ray Transformation](905-ndc-ray-transformation.md) by operating on static geometric bounds rather than ray parameters, and from [View Matrix Construction](1644-view-matrix-construction.md) by targeting the specific 3D Tiles tile-space convention rather than a general camera view [G].

## How it works
**Inputs and Outputs:**
*   **Input:** `box`, an array of 12 floating-point numbers representing an OBB in the source coordinate system [S1, unofficial].
*   **Input:** `sourceCoordinateSystem`, an object providing the transformation matrix [S1, unofficial].
*   **Output:** The transformed box array in the tile's Z-up coordinate system [S1, unofficial].

**Data Structures:**
The box is stored as a flat array of 12 floats [S1, unofficial].
*   Indices 0, 1, 2: $x, y, z$ of the first basis vector [S1, unofficial].
*   Indices 3, 4, 5: $x, y, z$ of the second basis vector [S1, unofficial].
*   Indices 6, 7, 8: $x, y, z$ of the third basis vector [S1, unofficial].
*   Indices 9, 10, 11: $x, y, z$ of the translation vector [S1, unofficial].

**Steps:**
1.  **Validation:** Verify `box` is an array of length 12. If not, return the input unchanged [S1, unofficial].
2.  **Retrieve Transform:** Obtain the source-to-tile Z-up transformation matrix $M_{s2t}$ via `sourceCoordinateSystemInfo(sourceCoordinateSystem).sourceToTileZUp` [S1, unofficial].
3.  **Transform Basis Vectors:** Extract the 3x3 rotation submatrix from $M_{s2t}$ [G]. Transform the four basis vectors at indices 0, 3, 6, and 9 by multiplying each 3D component with the 3x3 matrix [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_content_box_transform(box, source_coordinate_system):
    # box is a list/array of 12 floats
    if len(box) != 12:
        return box  # Validation [S1, unofficial]

    # Retrieve the 4x4 transformation matrix
    m = source_coordinate_system.source_to_tile_z_up

    # Extract the 3x3 rotation submatrix from the top-left of the 4x4 matrix
    # Assuming row-major layout: [m00..m03, m10..m13, m20..m22, m30..m33]
    r = [
        [m[0], m[1], m[2]],
        [m[4], m[5], m[6]],
        [m[8], m[9], m[10]]
    ]

    # Transform the four basis vectors at indices 0, 3, 6, 9
    # Each vector's 3D components are multiplied by the 3x3 matrix [S1, unofficial]
    for idx in [0, 3, 6, 9]:
        v = [box[idx], box[idx+1], box[idx+2]]
        v_prime = [
            r[0][0]*v[0] + r[0][1]*v[1] + r[0][2]*v[2],
            r[1][0]*v[0] + r[1][1]*v[1] + r[1][2]*v[2],
            r[2][0]*v[0] + r[2][1]*v[1] + r[2][2]*v[2]
        ]
        box[idx] = v_prime[0]
        box[idx+1] = v_prime[1]
        box[idx+2] = v_prime[2]

    return box
```

## Subtopics

### 3D Tiles JSON Serialization
This variant integrates the transform into the recursive serialization of a 3D Tiles node hierarchy [S1, unofficial]. It selects the bounding box using `node.orientedBox || node.bounds.toBoxArray()` and applies `applyContentBoxTransform` to it [S1, unofficial]. If the node has children, the process is mapped recursively to each child [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per box, as it performs a fixed number of matrix-vector multiplications on 12 floats [G].
*   **Memory Complexity:** $O(1)$ auxiliary space [G].
*   **Strengths:** Ensures strict compliance with 3D Tiles spatial indexing requirements [G].
*   **Limitations:** Dependent on the correctness of the `sourceToTileZUp` matrix [S1, unofficial].
*   **When to use:** When converting 3D Gaussian Splatting or other point cloud data into 3D Tiles format where oriented bounding boxes must be aligned to the tile's local frame [S1, unofficial].

## Background
The method is used in 3D Gaussian Splatting to 3D Tiles conversion pipelines to align arbitrary source coordinate systems with the canonical Z-up coordinate system required by the 3D Tiles specification [S1, unofficial].

## Sources
[S1] lzy-0618/3DGS-PLY-3DTiles-Converter, https://github.com/lzy-0618/3DGS-PLY-3DTiles-Converter, fetched 2026-10-27 (unofficial)
