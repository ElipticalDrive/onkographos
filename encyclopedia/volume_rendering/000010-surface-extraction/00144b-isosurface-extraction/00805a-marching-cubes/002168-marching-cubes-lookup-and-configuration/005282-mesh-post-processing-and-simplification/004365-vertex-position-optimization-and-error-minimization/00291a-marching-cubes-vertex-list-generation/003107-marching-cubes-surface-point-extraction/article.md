# Marching Cubes Surface Point Extraction

Also called: QEF Surface Point, Blocky Surface Point, Centroid Surface Point

## Overview
This method computes the 3D position of points on an isosurface (value 0) within a voxel grid by identifying grid edges that cross the isosurface and calculating their intersection points [S1, unofficial]. It operates as a compute shader kernel that extracts surface points for a voxel grid by determining which edges of a cube are intersected and calculating the intersection point using one of three strategies: Quadratic Error Function (QEF), Centroid, or Blocky (cube center) [S1, unofficial].

## How it works
The method operates as a compute shader kernel (`SurfacePoints`) dispatched with one thread per voxel [S1, unofficial]. It identifies edges of the voxel cube that cross the isosurface (defined by value 0) and computes a surface point based on the selected strategy [S1, unofficial].

### Inputs and Outputs
*   **Input**: `_IsoVals`: A structured buffer containing scalar field values for each voxel, accessed via `threeDToOneD` [S1, unofficial].
*   **Input**: `_Resolution`: The dimension of the voxel grid [S1, unofficial].
*   **Output**: `_SurfacePoints`: A `RWStructuredBuffer<float4>` storing the extracted surface points [S1, unofficial]. The w-component is 1.0 if a valid point is found, 0.0 otherwise [S1, unofficial].
*   **Output**: `_Normals`: A `StructuredBuffer<float4>` storing normals [S1, unofficial].

### Data Structures
*   **Edge**: A struct containing `start` and `end` fields, representing the grid coordinates of the edge endpoints [S1, unofficial].
*   **Cube Edges**: An array `cube_edges[12]` storing the 12 edges of the current voxel [S1, unofficial].

### Coordinate Systems and Helpers
The method uses integer grid coordinates `id` (uint3) and converts them to 1D indices for buffer access [S1, unofficial].
$$ \text{threeDToOneD}(id) = id.x + \text{Resolution} \times (id.y + \text{Resolution} \times id.z) $$
$$ \text{oneDToThreeD}(i) = \text{uint3}(i \% \text{Resolution}, (i / \text{Resolution}) \% \text{Resolution}, i / (\text{Resolution} \times \text{Resolution})) $$
The physical position of a grid point `p` is calculated as:
$$ \text{transformPoint}(p) = (p - 0.5) \times \text{Step} + \text{Step} \times 0.5 $$
*[G] This formula shifts the grid origin to the center of the voxel grid and scales by step size, assuming the grid is centered at the origin in world space.*
Linear interpolation between two points `p1`, `p2` with values `d1`, `d2` to find the zero-crossing:
$$ \text{linInterpolate}(p1, p2, d1, d2) = (1 - \frac{d1}{d1 - d2}) p1 + \frac{d1}{d1 - d2} p2 $$

### Algorithm Steps
1.  **Initialization**: Get thread ID `id` representing the cube position [S1, unofficial]. Initialize `pos = id` and an array `cube_edges[12]` [S1, unofficial]. Define the 12 edges of the unit cube rooted at `pos` [S1, unofficial]. For each axis $i \in \{0,1,2\}$, define 4 edges parallel to that axis [S1, unofficial]. The start of these edges are determined by the cube corner `pos` and the two other axes' strides [S1, unofficial]. The end of each edge is `start + stride_i` [S1, unofficial].
2.  **Edge Intersection Test**: Iterate through all 12 cube edges [S1, unofficial]. For each edge, check if the isovalue at the start vertex and the end vertex have opposite signs (product < 0) [S1, unofficial]. If so, the edge intersects the isosurface and is added to the `edges_on_surface` list [S1, unofficial].
3.  **Surface Point Computation**: If intersections exist, compute the surface point using one of three strategies selected by preprocessor defines: `SURFACE_POINT_QEF`, `SURFACE_POINT_CENTROID`, or `SURFACE_POINT_BLOCKY` [S1, unofficial]. If no edges intersect the isosurface, the voxel is either fully inside or outside [S1, unofficial]. The code sets the surface point buffer to the transformed center of the voxel (`transformToCenter(pos).zyx`) and returns the position [S1, unofficial].
    *   **QEF**: Initialize accumulators: `pointaccum = float4(0,0,0,0)`, `ATA` (3x3 matrix) zeros, `Atb = float4(0,0,0,0)`, `btb = 0` [S1, unofficial]. Loop over `num_edges_intersected` [S1, unofficial]. For each edge, calculate the linear interpolation crossing point: `edge_crossing = linInterpolate(edges_on_surface[i].end, edges_on_surface[i].start, _IsoVals[threeDToOneD(edges_on_surface[i].end)], _IsoVals[threeDToOneD(edges_on_surface[i].start)])` [S1, unofficial]. Estimate the normal at the crossing point: `normal = EstimateNormal(transformPoint(edge_crossing.xyz))` [S1, unofficial]. Add the contribution to the QEF system: `qef_add(float4(normal, 0.0), float4(edge_crossing, 1.0), ATA, Atb, pointaccum, btb)` [S1, unofficial]. Solve the QEF system to get `surface_point_` [S1, unofficial]. Calculate the center of mass `com = float3(pointaccum.x, pointaccum.y, pointaccum.z) / pointaccum.w` [S1, unofficial]. Clamp check: If `surface_point` is outside the cube bounds defined by `Min = pos` and `Max = pos + (strides[0]+strides[1]+strides[2])`, fallback to `com` [S1, unofficial].
    *   **Centroid**: Loop over `num_edges_intersected`, summing `edge_intersections[i]` into `surface_point` and counting `count` [S1, unofficial]. Divide the accumulated `surface_point` by `count` (broadcasted as a float3) to get the average position of all edge midpoints [S1, unofficial].
    *   **Blocky**: Compute the surface point as the voxel root position `pos` plus half the sum of the three unit strides (x, y, z) [S1, unofficial]. This effectively calculates the center of the voxel: `surface_point = pos + (strides[0] + strides[1] + strides[2]) / 2` [S1, unofficial].
4.  **Output**: The resulting `val` (surface point) is stored in `_SurfacePoints` buffer at index `threeDToOneD(id)` as `float4(val, 1.0)` if valid, otherwise `float4(transformToCenter(id), 0.0)` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def SurfacePoints(id, Resolution, Step, IsoVals, strides):
    # Boundary check
    if id[0] >= Resolution or id[1] >= Resolution or id[2] >= Resolution:
        return None

    # Helper: Convert grid pos to 1D index
    def threeDToOneD(p):
        return p[0] + Resolution * (p[1] + Resolution * p[2])

    # Helper: Transform grid coordinate to world space
    def transformPoint(p):
        return ((p[0] - 0.5) * Step + Step * 0.5,
                (p[1] - 0.5) * Step + Step * 0.5,
                (p[2] - 0.5) * Step + Step * 0.5)

    # Helper: Linear interpolation for zero crossing
    def linInterpolate(p1, p2, d1, d2):
        if d1 == d2:
            return p1
        t = d1 / (d1 - d2)
        return ((1 - t) * p1[0] + t * p2[0],
                (1 - t) * p1[1] + t * p2[1],
                (1 - t) * p1[2] + t * p2[2])

    # Helper: Estimate normal via finite differences [G]
    def EstimateNormal(world_pos, grid_pos):
        dx = IsoVals[threeDToOneD((grid_pos[0]+1, grid_pos[1], grid_pos[2]))] - IsoVals[threeDToOneD((grid_pos[0]-1, grid_pos[1], grid_pos[2]))]
        dy = IsoVals[threeDToOneD((grid_pos[0], grid_pos[1]+1, grid_pos[2]))] - IsoVals[threeDToOneD((grid_pos[0], grid_pos[1]-1, grid_pos[2]))]
        dz = IsoVals[threeDToOneD((grid_pos[0], grid_pos[1], grid_pos[2]+1))] - IsoVals[threeDToOneD((grid_pos[0], grid_pos[1], grid_pos[2]-1))]
        mag = (dx*dx + dy*dy + dz*dz)**0.5
        if mag == 0: return (0.0, 0.0, 0.0)
        return (dx/mag, dy/mag, dz/mag)

    # Helper: Solve 3x3 linear system ATA * x = b [G]
    def solve_3x3(A, b):
        a00, a01, a02 = A[0]
        a10, a11, a12 = A[1]
        a20, a21, a22 = A[2]
        det = a00*(a11*a22 - a12*a21) - a01*(a10*a22 - a12*a20) + a02*(a10*a21 - a11*a20)
        if det == 0: return (0.0, 0.0, 0.0)
        inv_det = 1.0 / det
        x = ((b[0]*(a11*a22 - a12*a21) - a01*(b[1]*a22 - b[2]*a12) + a02*(b[1]*a21 - b[2]*a11)) * inv_det)
        y = ((a00*(b[1]*a22 - b[2]*a12) - b[0]*(a10*a22 - a12*a20) + a02*(a10*b[2] - b[1]*a20)) * inv_det)
        z = ((a00*(a11*b[2] - b[1]*a21) - a01*(a10*b[2] - b[1]*a20) + b[0]*(a10*a21 - a11*a20)) * inv_det)
        return (x, y, z)

    # Define 12 edges of the cube at id
    edges = []
    # Axis 0 (x): 4 edges
    for y in (0, 1):
        for z in (0, 1):
            start = (id[0], id[1] + y, id[2] + z)
            end = (start[0] + strides[0], start[1], start[2])
            edges.append((start, end))
    # Axis 1 (y): 4 edges
    for x in (0, 1):
        for z in (0, 1):
            start = (id[0] + x, id[1], id[2] + z)
            end = (start[0], start[1] + strides[1], start[2])
            edges.append((start, end))
    # Axis 2 (z): 4 edges
    for x in (0, 1):
        for y in (0, 1):
            start = (id[0] + x, id[1] + y, id[2])
            end = (start[0], start[1], start[2] + strides[2])
            edges.append((start, end))

    edges_on_surface = []
    for start, end in edges:
        d1 = IsoVals[threeDToOneD(start)]
        d2 = IsoVals[threeDToOneD(end)]
        if d1 * d2 < 0:
            edges_on_surface.append((start, end))

    if len(edges_on_surface) == 0:
        center_grid = (id[0] + 0.5, id[1] + 0.5, id[2] + 0.5)
        surface_point = transformPoint(center_grid)
        return (surface_point, 0.0)

    # Select strategy based on compilation keyword
    strategy = "QEF" # Replaces preprocessor defines
    if strategy == "QEF":
        surface_point = GetSurfacePointQEF(edges_on_surface, id, Step, strides, transformPoint, IsoVals)
    elif strategy == "CENTROID":
        surface_point = GetSurfacePointCentroid(edges_on_surface, Step, transformPoint, IsoVals)
    elif strategy == "BLOCKY":
        surface_point = GetSurfacePointBlocky(id, Step, strides)
    else:
        surface_point = GetSurfacePointCentroid(edges_on_surface, Step, transformPoint, IsoVals)

    return (surface_point, 1.0)

def GetSurfacePointQEF(edges_on_surface, pos, Step, strides, transformPoint, IsoVals):
    ATA = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    Atb = [0.0, 0.0, 0.0, 0.0]
    pointaccum = [0.0, 0.0, 0.0, 0.0]
    btb = 0.0

    for start, end in edges_on_surface:
        d1 = IsoVals[threeDToOneD(start)]
        d2 = IsoVals[threeDToOneD(end)]
        edge_crossing = linInterpolate(end, start, d2, d1)
        P = transformPoint(edge_crossing)
        N = EstimateNormal(P, edge_crossing)

        # qef_add(float4(normal, 0.0), float4(edge_crossing, 1.0), ATA, Atb, pointaccum, btb)
        # Standard QEF accumulation for plane n·x = d
        d = N[0]*P[0] + N[1]*P[1] + N[2]*P[2]
        for i in range(3):
            for j in range(3):
                ATA[i][j] += N[i] * N[j]
            Atb[i] += N[i] * d
            pointaccum[i] += N[i]
        pointaccum[3] += 1.0
        btb += d * d

    # Solve QEF system ATA * x = Atb[0:3]
    surface_point_ = solve_3x3(ATA, Atb[:3])

    com = (pointaccum[0]/pointaccum[3], pointaccum[1]/pointaccum[3], pointaccum[2]/pointaccum[3])

    min_bound = pos
    max_bound = (pos[0] + strides[0], pos[1] + strides[1], pos[2] + strides[2])
    if not (min_bound[0] <= surface_point_[0] <= max_bound[0] and 
            min_bound[1] <= surface_point_[1] <= max_bound[1] and 
            min_bound[2] <= surface_point_[2] <= max_bound[2]):
        return com
    return surface_point_

def GetSurfacePointCentroid(edges_on_surface, Step, transformPoint, IsoVals):
    sum_pos = [0.0, 0.0, 0.0]
    count = 0
    for start, end in edges_on_surface:
        d1 = IsoVals[threeDToOneD(start)]
        d2 = IsoVals[threeDToOneD(end)]
        edge_crossing = linInterpolate(end, start, d2, d1)
        P = transformPoint(edge_crossing)
        sum_pos[0] += P[0]
        sum_pos[1] += P[1]
        sum_pos[2] += P[2]
        count += 1
    if count == 0:
        return (0.0, 0.0, 0.0)
    return (sum_pos[0]/count, sum_pos[1]/count, sum_pos[2]/count)

def GetSurfacePointBlocky(pos, Step, strides):
    center_grid = (pos[0] + 0.5, pos[1] + 0.5, pos[2] + 0.5)
    return transformPoint(center_grid)
```

## Subtopics

### [Point Engine for Scalar Fields](7529-point-engine-for-scalar-fields.md)
A method to estimate foot points on an isosurface of a scalar field using a simplified version of Marching Cubes that finds only vertices without computing triangles, avoiding the expense of iterative refinement. It builds on [Marching Cubes Surface Point Extraction](6417-marching-cubes-surface-point-extraction.md) by extracting initial vertex positions and gradients, which are then stored in a flat list suitable for point-based rendering or further processing like dynamic particle distribution.

## Operating characteristics
*   **Time Complexity**: $O(1)$ per voxel, as it processes a fixed number of edges (12) and performs a constant number of arithmetic operations [S1, unofficial]. The QEF strategy involves solving a $3 \times 3$ linear system, which is also constant time but more expensive than Centroid or Blocky [S1, unofficial].
*   **Memory Complexity**: Stores one `float4` per voxel, requiring $N^3$ entries where $N$ is the resolution [S1, unofficial].
*   **Performance**: The method is highly parallelizable and suitable for GPU compute shaders [S1, unofficial].
*   **Strengths**: Simple to implement, low memory overhead per voxel, no need for complex data structures like linked lists or hash maps for vertex sharing [S1, unofficial].
*   **Limitations**: The extracted points do not form a manifold mesh directly [S1, unofficial]. The QEF strategy may produce points outside the voxel if not clamped [S1, unofficial]. The method does not preserve topology [S1, unofficial].
*   **When to use**: Not given in the sources.
*   **When not to use**: Not given in the sources.

## Background
The method is derived from the Marching Cubes algorithm, which was originally introduced by Lorensen and Cline in 1987 [S1, unofficial]. The specific implementation described here, including the QEF, Centroid, and Blocky strategies, is found in the unofficial repository `vinceniko/Isosurface` [S1, unofficial].

## Sources
[S1] vinceniko/Isosurface, https://github.com/vinceniko/Isosurface, fetched 2026-10-27 (unofficial)
