# Edge Point Caching

Also called: GetEdgePoint, X/Y/ZEdgePoint

## Overview
Edge Point Caching eliminates redundant linear interpolation calculations for isosurface intersection points on cube edges shared between adjacent voxels in the Marching Cubes algorithm [S1, unofficial]. It maintains a lookup structure to ensure each geometric edge is interpolated only once per grid, regardless of how many adjacent cubes share it [S1, unofficial].

## How it works
**Inputs:** A 3D scalar field grid, an isovalue threshold, and a voxel processing loop iterating over $i, j, k$ indices [S1, unofficial].
**Outputs:** A list of global point indices used to construct triangles [G].
**Data Structures:** Three caches (`EdgeCacheX`, `EdgeCacheY`, `EdgeCacheZ`) map grid edge coordinates to integer point indices. Initialized to -1. The exact memory layout (e.g., 3D array, hash map, or flat buffer) is Not given in the sources [G].
**Steps:**
1. Initialize the edge caches with -1 for all entries [S1, unofficial].
2. For each voxel $(i, j, k)$:
   a. Determine the cube case based on scalar values at the 8 corners [G].
   b. For each active edge in the case:
      i. Identify the edge uniquely by its orientation (X, Y, or Z) and corner indices [S1, unofficial].
      ii. Map the edge to a specific cache access function (`GetXEdgePoint`, `GetYEdgePoint`, or `GetZEdgePoint`) based on the corner indices [S1, unofficial].
      iii. Check if the cache contains a valid index (not -1) for this edge [S1, unofficial].
      iv. If valid, retrieve the cached point index [S1, unofficial].
      v. If invalid, compute the intersection point using linear interpolation between the two corner scalar values and the isovalue. Store the new global point index in the cache and return it [S1, unofficial].
   c. Construct triangles using the retrieved edge point indices [G].
**Formulas:** Linear interpolation for an edge between corners $A$ and $B$ with scalar values $S_A$ and $S_B$: $t = \frac{V - S_A}{S_B - S_A}$, where $V$ is the isovalue. The intersection point is $P = A + t(B - A)$ [G].
**Parameters:** `Isovalue`: The threshold scalar value for surface extraction [S1, unofficial]. Cache initialization value: -1 [S1, unofficial].
**Edge Cases:** Boundary edges require cache dimensions or coordinate mapping to account for grid boundaries to avoid out-of-bounds access [G]. Degenerate cases where scalar values equal the isovalue yield the corner point itself [G].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Grid dimensions and data
Nx, Ny, Nz = ... # Not given in sources.
ScalarField = ... # 3D array of shape (Nx+1, Ny+1, Nz+1)
Isovalue = ...

# Caches initialized to -1
EdgeCacheX = [[[-1] * (Nz + 1) for _ in range(Ny + 1)] for _ in range(Nx)]
EdgeCacheY = [[[-1] * (Nz + 1) for _ in range(Ny)] for _ in range(Nx + 1)]
EdgeCacheZ = [[[-1] * (Nz) for _ in range(Ny + 1)] for _ in range(Nx + 1)]
GlobalPoints = []

def GetXEdgePoint(x, y, z):
    if EdgeCacheX[x][y][z] != -1:
        return EdgeCacheX[x][y][z]
    val1 = ScalarField[x][y][z]
    val2 = ScalarField[x + 1][y][z]
    t = (Isovalue - val1) / (val2 - val1) if val2 != val1 else 0.0
    point = (x + t, y, z)
    idx = len(GlobalPoints)
    GlobalPoints.append(point)
    EdgeCacheX[x][y][z] = idx
    return idx

def GetYEdgePoint(x, y, z):
    if EdgeCacheY[x][y][z] != -1:
        return EdgeCacheY[x][y][z]
    val1 = ScalarField[x][y][z]
    val2 = ScalarField[x][y + 1][z]
    t = (Isovalue - val1) / (val2 - val1) if val2 != val1 else 0.0
    point = (x, y + t, z)
    idx = len(GlobalPoints)
    GlobalPoints.append(point)
    EdgeCacheY[x][y][z] = idx
    return idx

def GetZEdgePoint(x, y, z):
    if EdgeCacheZ[x][y][z] != -1:
        return EdgeCacheZ[x][y][z]
    val1 = ScalarField[x][y][z]
    val2 = ScalarField[x][y][z + 1]
    t = (Isovalue - val1) / (val2 - val1) if val2 != val1 else 0.0
    point = (x, y, z + t)
    idx = len(GlobalPoints)
    GlobalPoints.append(point)
    EdgeCacheZ[x][y][z] = idx
    return idx

def GetEdgePoint(x, y, z, edge_type):
    if edge_type == 'X':
        return GetXEdgePoint(x, y, z)
    elif edge_type == 'Y':
        return GetYEdgePoint(x, y, z)
    else:
        return GetZEdgePoint(x, y, z)

# Standard Marching Cubes edge table for cases 1-14 [G]
CASE_EDGES = {
    1: [('X', 0, 0, 0), ('Y', 0, 0, 0), ('Z', 0, 0, 0)],
    2: [('X', 1, 0, 0), ('Y', 1, 0, 0), ('Z', 1, 0, 0)],
    3: [('X', 0, 0, 0), ('Y', 0, 0, 0), ('Z', 1, 0, 0)],
    4: [('X', 1, 0, 0), ('Y', 0, 0, 0), ('Z', 1, 0, 0)],
    5: [('X', 0, 0, 0), ('Y', 1, 0, 0), ('Z', 0, 0, 0)],
    6: [('X', 1, 0, 0), ('Y', 1, 0, 0), ('Z', 0, 0, 0)],
    7: [('X', 0, 0, 0), ('Y', 1, 0, 0), ('Z', 1, 0, 0)],
    8: [('X', 0, 1, 0), ('Y', 0, 1, 0), ('Z', 0, 0, 0)],
    9: [('X', 1, 1, 0), ('Y', 0, 1, 0), ('Z', 0, 0, 0)],
    10: [('X', 0, 1, 0), ('Y', 1, 1, 0), ('Z', 0, 0, 0)],
    11: [('X', 1, 1, 0), ('Y', 1, 1, 0), ('Z', 0, 0, 0)],
    12: [('X', 0, 1, 0), ('Y', 1, 1, 0), ('Z', 1, 0, 0)],
    13: [('X', 1, 1, 0), ('Y', 1, 1, 0), ('Z', 1, 0, 0)],
    14: [('X', 0, 1, 0), ('Y', 0, 1, 0), ('Z', 1, 1, 0)]
}

def ProcessVoxel(i, j, k):
    case = 0
    if ScalarField[i][j][k] >= Isovalue: case |= 1
    if ScalarField[i+1][j][k] >= Isovalue: case |= 2
    if ScalarField[i+1][j+1][k] >= Isovalue: case |= 4
    if ScalarField[i][j+1][k] >= Isovalue: case |= 8
    if ScalarField[i][j][k+1] >= Isovalue: case |= 16
    if ScalarField[i+1][j][k+1] >= Isovalue: case |= 32
    if ScalarField[i+1][j+1][k+1] >= Isovalue: case |= 64
    if ScalarField[i][j+1][k+1] >= Isovalue: case |= 128
    if case == 0 or case == 255: return
    
    for edge_type, dx, dy, dz in CASE_EDGES.get(case, []):
        pt_idx = GetEdgePoint(i + dx, j + dy, k + dz, edge_type)
        # AddPointToTriangle(pt_idx) constructs triangles using the retrieved edge point indices [G]
```

## Subtopics

### [Edge Interpolation with Caching](2431-edge-interpolation-with-caching.md)
Edge Interpolation with Caching optimizes Marching Cubes surface generation by storing the computed intersection point and associated gradient normal for each unique edge shared between adjacent cubes, preventing redundant linear interpolation calculations for triangle corners that share the same edge. It builds on [Edge Point Caching](891-edge-point-caching.md) by extending the cache to include geometric normals derived from the scalar field gradient, ensuring consistent shading across shared edges.

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths:** Not given in the sources [G].
- **Limitations:** Not given in the sources [G].

## Background
Originated in implementations of the Marching Cubes algorithm to optimize performance [S1, unofficial]. The specific implementation details are found in the provided C++ source code [S1, unofficial].

## Sources
[S1] samsfisher/3d-model-xray, https://github.com/samsfisher/3d-model-xray, fetched 2026-10-27 (unofficial)
