# 1D_26_intersectionTarget

Also called: 1D 26-Connected Intersection Target, Crosshair Intersection Target for 1D Inputs

## Overview
The 1D_26_intersectionTarget method generates a mesh intersection target for voxelizing 1D inputs to ensure 26-connectivity in the resulting voxel set [S1, S2]. It differs from standard axis-aligned bounding box tests by explicitly defining planar faces that capture diagonal adjacency, and it is distinct from sibling methods like [Alternating Diagonal Crosshairs](4789-alternating-diagonal-crosshairs.md) by using a fixed orthogonal crosshair structure rather than alternating orientations [S1, S2].

## How it works
The method constructs a mesh consisting of three orthogonal rectangular faces centered at a specific voxel coordinate [S2]. When a 1D curve, approximated as a polyline, is tested for intersection against this mesh, any hit indicates that the curve passes through the voxel's influence zone in a manner that preserves topological connectivity [S1, S2].

### Inputs and Outputs
*   **Input:**
    *   `voxel_point`: A 3D point $(P_x, P_y, P_z)$ representing the center of the voxel to be voxelized [S1, S2].
    *   `vSize`: A 3D vector $(s_x, s_y, s_z)$ representing the dimensions of the voxel [S1, S2].
*   **Output:**
    *   `IntersectionTarget`: A mesh object containing 12 vertices and 3 faces [S1, S2].

### Data Structures
The output mesh consists of two primary components:
1.  **Vertices Array**: An array of 12 3D points (`Point3d`) [S2]. The indices are grouped by the plane they define:
    *   Indices 0–3: Vertices for the XY plane face [S2].
    *   Indices 4–7: Vertices for the YZ plane face [S2].
    *   Indices 8–11: Vertices for the ZX plane face [S2].
2.  **Faces List**: A list of 3 faces, each defined by 4 vertex indices forming a quadrilateral [S1, S2].

### Parameters
*   $u = s_x / 2$
*   $v = s_y / 2$
*   $w = s_z / 2$
These half-dimensions define the extent of the mesh faces from the center `voxel_point` [S1, S2].

### Algorithm Steps
1.  **Initialize**: Create an empty mesh object `IntersectionTarget` and an array `Vertices` of size 12 [S1, S2]. Calculate half-sizes $u, v, w$ from `vSize` [S1, S2].
2.  **Create Vertices**: Compute the 12 vertex coordinates relative to `voxel_point` $(P_x, P_y, P_z)$:
    *   **XY Plane (Indices 0–3)**:
        *   $V_0 = (P_x + u, P_y + v, P_z)$
        *   $V_1 = (P_x - u, P_y + v, P_z)$
        *   $V_2 = (P_x - u, P_y - v, P_z)$
        *   $V_3 = (P_x + u, P_y - v, P_z)$ [S1, S2].
    *   **YZ Plane (Indices 4–7)**:
        *   $V_4 = (P_x, P_y + v, P_z + w)$
        *   $V_5 = (P_x, P_y - v, P_z + w)$
        *   $V_6 = (P_x, P_y - v, P_z - w)$
        *   $V_7 = (P_x, P_y + v, P_z - w)$ [S1, S2].
    *   **ZX Plane (Indices 8–11)**:
        *   $V_8 = (P_x + u, P_y, P_z + w)$
        *   $V_9 = (P_x - u, P_y, P_z + w)$
        *   $V_{10} = (P_x - u, P_y, P_z - w)$
        *   $V_{11} = (P_x + u, P_y, P_z - w)$ [S1, S2].
3.  **Create Faces**: Define the faces using the vertex indices:
    *   Face 1 (XY): Indices $(0, 1, 2, 3)$
    *   Face 2 (YZ): Indices $(4, 5, 6, 7)$
    *   Face 3 (ZX): Indices $(8, 9, 10, 11)$ [S1, S2].
4.  **Finalize**: Add the vertices and faces to the `IntersectionTarget` mesh and return it [S1, S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def 1D_26_intersectionTarget(voxel_point, vSize):
    """
    Creates a mesh intersection target for 1D inputs ensuring 26 connectivity.
    
    Args:
        voxel_point: Tuple (px, py, pz) representing the voxel center.
        vSize: Tuple (sx, sy, sz) representing voxel dimensions.
        
    Returns:
        A dictionary representing the mesh with 'vertices' (list of 12 tuples) 
        and 'faces' (list of 4-tuples).
    """
    px, py, pz = voxel_point
    sx, sy, sz = vSize
    
    # Calculate half-sizes
    u = sx / 2.0
    v = sy / 2.0
    w = sz / 2.0
    
    # Initialize vertices array
    vertices = [None] * 12
    
    # 2. Create Vertices
    # XY Plane (Indices 0-3)
    vertices[0] = (px + u, py + v, pz)
    vertices[1] = (px - u, py + v, pz)
    vertices[2] = (px - u, py - v, pz)
    vertices[3] = (px + u, py - v, pz)
    
    # YZ Plane (Indices 4-7)
    vertices[4] = (px, py + v, pz + w)
    vertices[5] = (px, py - v, pz + w)
    vertices[6] = (px, py - v, pz - w)
    vertices[7] = (px, py + v, pz - w)
    
    # ZX Plane (Indices 8-11)
    vertices[8] = (px + u, py, pz + w)
    vertices[9] = (px - u, py, pz + w)
    vertices[10] = (px - u, py, pz - w)
    vertices[11] = (px + u, py, pz - w)
    
    # 3. Create Faces
    faces = [
        (0, 1, 2, 3),  # XY plane
        (4, 5, 6, 7),  # YZ plane
        (8, 9, 10, 11) # ZX plane
    ]
    
    # 4. Finalize Mesh
    return {"vertices": vertices, "faces": faces}
```

### Edge Cases and Pitfalls
*   **Curve Approximation**: The method assumes the input 1D curve is approximated as a polyline; complex curves like NURBS or conics must be tessellated beforehand [S1, S2].
*   **Zero Dimensions**: Not given in the sources [S1, S2].
*   **Intersection Precision**: Not given in the sources [S1, S2].

## Operating characteristics
*   **Time Complexity**: The construction of the mesh is $O(1)$ as it involves a fixed number of arithmetic operations and array assignments [S1, S2].
*   **Memory Complexity**: The mesh requires storage for 12 vertices and 3 faces, which is $O(1)$ [S1, S2].
*   **Performance**: The intersection test itself depends on the underlying line-triangle intersection algorithm, such as Dan Sunday's routine [S1]. The mesh is small, making individual intersection tests fast [S1, S2].
*   **Strengths**: Guarantees 26-connectivity for 1D curves, which is critical for topological correctness in voxelized representations of linear features [S1, S2].
*   **Limitations**: Only applicable to 1D inputs [S1, S2].

## Background
The method is described in the context of voxelization algorithms for geospatial applications [S1, S2]. It was introduced to address the need for topological connectivity in voxelized representations of linear features [S1, S2]. The implementation leverages the Curve-Mesh intersection algorithm from Rhinocommon, which can be adapted to standard line-triangle intersection routines [S1, S2].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] Voxelization Algorithms for Geospatial Applications, https://www.researchgate.net/publication/290507635_Voxelization_Algorithms_for_Geospatial_Applications, fetched 2026-11-07
