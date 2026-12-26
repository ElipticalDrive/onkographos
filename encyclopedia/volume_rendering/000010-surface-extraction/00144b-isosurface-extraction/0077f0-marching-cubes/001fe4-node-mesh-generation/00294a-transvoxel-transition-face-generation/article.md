# Transvoxel Transition Face Generation

Also called: LOD Transition, Transvoxel Transition

## Overview
Transvoxel Transition Face Generation is a method for creating manifold mesh geometry at the boundary between different levels of detail (LOD) in a voxel grid, specifically bridging the gap between a coarse LOD (LOD > 0) and the finest LOD (LOD 0) [S3, unofficial]. It differs from standard Marching Cubes by sampling a larger, non-uniform voxel block (the transition cell) and computing midpoints to ensure connectivity, addressing the holes that typically arise when merging meshes of varying resolution [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D voxel grid (`float[,,] voxels`), the current Level of Detail (`int LOD`), the voxel scale (`float voxelScale`), and mesh data containers (`Mesh.MeshData`) [S3, unofficial].
*   **Outputs:** A list of vertices and indices forming the transition face, stored in the provided mesh data structure [S3, unofficial].

**Data Structures:**
*   `vertexSharingIndexes`: A 3D integer array `int[firstSize + 1, secondSize + 1, 7]` used to track vertex reuse at the transition boundary [S3, unofficial].
*   `sample_positions`: A `vec4[13]` array storing corner, edge midpoint, and center positions for the transition block [S2, unofficial].
*   `MarchingCubesTables`: Contains lookup tables for transition cell classes and vertex data [S3, unofficial]. The bit mapping is non-standard compared to classic Marching Cubes (e.g., corner 3 maps to `0x80`, corner 4 to `0x100`) [S3, unofficial].

**Parameters:**
*   `LOD`: The level of detail for the current mesh being generated [S3, unofficial].
*   `step`: Calculated as `1 << LOD` [S3, unofficial].
*   `transitionCellSize`: A float parameter controlling the size of the transition cell relative to the step [S3, unofficial]. Values below 1 are recommended, with 0.5 being optimal [S3, unofficial].
*   `transvoxel_cell_multiplier`: An integer multiplier used to compute `transvoxel_size = 0.1f * transvoxel_cell_multiplier` [S2, unofficial].
*   `isoLevel`: The isovalue for surface extraction, typically `0.0f` in the reference implementation [S3, unofficial].

**Steps:**
1.  **Initialization:** Calculate `step = 1 << LOD` [S3, unofficial]. If `LOD == 0`, return immediately as no transition face is needed for the finest level [S3, unofficial].
2.  **Face Iteration:** Iterate over the six faces of the voxel volume (Positive/Negative X, Y, Z) [S3, unofficial]. For each face, call `CreateTransitionFace` with the appropriate `startPosition`, `axisTriplet`, `faceDirection`, and target `meshData` array index [S3, unofficial].
3.  **Vertex Tracking:** Initialize `vertexSharingIndexes` with `-1` for all elements [S3, unofficial].
4.  **Grid Loop:** Loop through the 2D grid of the transition face [S3, unofficial]. Start at `startPosition` [S3, unofficial]. Increment the first axis by `step` [S3, unofficial]. If the first axis exceeds `maxBounds`, reset it to `startPosition` and increment the second axis by `step` [S3, unofficial]. Break if the second axis exceeds `maxBounds` [S3, unofficial].
5.  **Corner Sampling:** For each cube position, retrieve the 13 corner values using `SetTransitionCubeCornersValues` [S3, unofficial]. This function samples the voxel grid at specific offsets (`0`, `halfStep`, `step`) along the two active axes, keeping the fixed axis constant [S3, unofficial]. Corners 9-12 are reused from corners 0, 2, 6, and 8 respectively [S3, unofficial].
6.  **Cube Index Calculation:** Calculate the transition cube index using `CalculateTransitionCubeIndex` [S3, unofficial]. This function compares corner values against `isoLevel` and sets bits in the index according to the non-standard mapping [S3, unofficial].
7.  **Lookup:** Look up the transition cell class and data from `MarchingCubesTables` [S3, unofficial]. The class code determines winding direction (bit `0x80`) and the specific vertex configuration (masked with `0x7F`) [S3, unofficial].
8.  **Vertex Generation/Reuse:** For each vertex in the cell configuration:
    *   Extract `vertexCode` from `MarchingCubesTables.TransitionVertexData` [S3, unofficial].
    *   Calculate `vFirst` and `vSecond` indices based on the owner cube position and `step` [S3, unofficial].
    *   Check `vertexSharingIndexes[vFirst, vSecond, vertexIndexToReuse]` [S3, unofficial].
    *   If the sharing index is `-1` or the direction nibble is `4` (create but not own), create a new vertex by interpolating the edge using `InterpolateTransitionEdge` [S3, unofficial]. Store the new vertex index in `vertexSharingIndexes` if the direction nibble is `8` (create and own) [S3, unofficial].
    *   If the sharing index is not `-1` and direction nibble is not `4`, reuse the existing vertex index from `vertexSharingIndexes` [S3, unofficial].
9.  **Triangle Generation:** Generate triangles from the cell data [S3, unofficial]. If `reverseWinding` XOR `faceReverseWinding` is true, add vertices in order `(i, i+1, i+2)` [S3, unofficial]. Otherwise, add them in swapped order `(i, i+2, i+1)` to correct winding [S3, unofficial].

**Vertex Interpolation Formula:**
The position of a vertex on an edge is calculated as:
$$ P = P_{base} + Lerp(P_a, P_b, t) $$
Where:
*   $P_{base}$ is the cube position scaled by `voxelScale` [S3, unofficial].
*   $P_a$ and $P_b$ are the scaled corner offsets for vertices $a$ and $b$ [S3, unofficial].
*   $t = \frac{0 - corners[a]}{corners[b] - corners[a]}$ [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Winding Order Inconsistencies:** Automatic winding calculation via `reverseWinding` is insufficient for some faces, requiring a manual `faceReverseWinding` boolean flag to correct orientation [S3, unofficial].
*   **Index Buffer Overflow:** The implementation uses `UInt16` for indices, requiring that the total number of vertices does not exceed 65,535. If it does, `UInt32` and `uint` must be used [S3, unofficial].
*   **Smooth Terrain Requirement:** The algorithm is suited only to smooth terrain, as it relies on linear interpolation across transition cells [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def CreateTransitionFace(voxels, voxelScale, step, startPosition, axisTriplet, faceDirection, meshData, transitionCellSize, faceReverseWinding):
    vertices = []
    triangles = []
    xSize, ySize, zSize = voxels.shape
    firstSize = xSize if axisTriplet.First == 0 else (ySize if axisTriplet.First == 1 else zSize)
    secondSize = xSize if axisTriplet.Second == 0 else (ySize if axisTriplet.Second == 1 else zSize)
    
    vertexSharingIndexes = [[[-1] * 7 for _ in range(secondSize + 1)] for _ in range(firstSize + 1)]
    maxBounds = [xSize - 1, ySize - 1, zSize - 1]
    current = [startPosition[0], startPosition[1], startPosition[2]]
    
    while True:
        cubePosition = [current[0], current[1], current[2]]
        cubeCorners = [0.0] * 13
        transitionCornerOffset = [Vector3() for _ in range(13)]
        
        SetTransitionCubeCornersValues(cubeCorners, voxels, cubePosition, step, axisTriplet)
        SetTransitionCornerOffset(transitionCornerOffset, transitionCellSize, axisTriplet, faceDirection)
        ProcessTransitionCube(cubePosition, cubeCorners, 0.0, voxelScale, step, 
                              vertices, triangles, vertexSharingIndexes, 
                              transitionCornerOffset, axisTriplet, faceReverseWinding)
        
        current[axisTriplet.First] += step
        if current[axisTriplet.First] >= maxBounds[axisTriplet.First]:
            current[axisTriplet.First] = startPosition[axisTriplet.First]
            current[axisTriplet.Second] += step
            if current[axisTriplet.Second] >= maxBounds[axisTriplet.Second]:
                break
                
    meshData.vertices = vertices
    meshData.triangles = triangles

def SetTransitionCubeCornersValues(cubeCorners, voxels, cubePosition, step, axisTriplet):
    halfStep = step // 2
    offsets2D = [
        (0, 0), (halfStep, 0), (step, 0),
        (0, halfStep), (halfStep, halfStep), (step, halfStep),
        (0, step), (halfStep, step), (step, step)
    ]
    for i in range(9):
        dx, dy = offsets2D[i]
        pos = [0.0, 0.0, 0.0]
        pos[axisTriplet.First] = cubePosition[axisTriplet.First] + dx
        pos[axisTriplet.Second] = cubePosition[axisTriplet.Second] + dy
        pos[axisTriplet.Fixed] = cubePosition[axisTriplet.Fixed]
        cubeCorners[i] = voxels[pos[0], pos[1], pos[2]]
    cubeCorners[9] = cubeCorners[0]
    cubeCorners[10] = cubeCorners[2]
    cubeCorners[11] = cubeCorners[6]
    cubeCorners[12] = cubeCorners[8]

def SetTransitionCornerOffset(transitionCornerOffset, transitionCellSize, axisTriplet, faceDirection):
    sign = -1.0 if faceDirection == 1 else 1.0
    offsets2D = [
        (0, 0), (1, 0), (2, 0),
        (0, 1), (1, 1), (2, 1),
        (0, 2), (1, 2), (2, 2)
    ]
    for i in range(9):
        dx, dy = offsets2D[i]
        v = Vector3()
        v[axisTriplet.First] = dx
        v[axisTriplet.Second] = dy
        v[axisTriplet.Fixed] = 0.0
        transitionCornerOffset[i] = v
    outer2D = [(0, 0), (2, 0), (0, 2), (2, 2)]
    for i in range(4):
        dx, dy = outer2D[i]
        v = Vector3()
        v[axisTriplet.First] = dx
        v[axisTriplet.Second] = dy
        v[axisTriplet.Fixed] = sign * transitionCellSize
        transitionCornerOffset[i + 9] = v

def GetOwnerTransitionCubePosition(cubePosition, vertexCode, step, axisTriplet):
    return [
        cubePosition[0] - (cubePosition[0] % step),
        cubePosition[1] - (cubePosition[1] % step),
        cubePosition[2] - (cubePosition[2] % step)
    ]

def InterpolateTransitionEdge(cubePosition, scale, step, firstVertex, secondVertex, corners, transitionCornerOffset):
    val_a = corners[firstVertex]
    val_b = corners[secondVertex]
    if abs(val_b - val_a) < 1e-6:
        return Vector3()
    t = (0.0 - val_a) / (val_b - val_a)
    base_pos = Vector3(cubePosition[0] * scale, cubePosition[1] * scale, cubePosition[2] * scale)
    offset_a = transitionCornerOffset[firstVertex]
    offset_b = transitionCornerOffset[secondVertex]
    lerp_offset = Vector3(
        offset_a.x + t * (offset_b.x - offset_a.x),
        offset_a.y + t * (offset_b.y - offset_a.y),
        offset_a.z + t * (offset_b.z - offset_a.z)
    )
    return base_pos + lerp_offset

def ProcessTransitionCube(cubePosition, corners, isoLevel, scale, step, 
                          vertices, triangles, vertexSharingIndexes, 
                          transitionCornerOffset, axisTriplet, faceReverseWinding):
    cubeIndex = CalculateTransitionCubeIndex(corners, isoLevel)
    transitionCellClassCode = MarchingCubesTables["transitionCellClass"][cubeIndex]
    reverseWinding = (transitionCellClassCode & 0x80) != 0
    cellData = MarchingCubesTables["transitionCellData"][transitionCellClassCode & 0x7F]
    
    vertexIndexes = []
    for i in range(cellData["vertex_count"]):
        vertexCode = MarchingCubesTables["TransitionVertexData"][cubeIndex][i]
        ownerCubePosition = GetOwnerTransitionCubePosition(cubePosition, vertexCode, step, axisTriplet)
        vertexIndexToReuse = (vertexCode & 0x0F00) >> 8
        vFirst = ownerCubePosition[axisTriplet.First] // step + 1
        vSecond = ownerCubePosition[axisTriplet.Second] // step + 1
        directionNibble = (vertexCode >> 12) & 0xF
        
        if vertexSharingIndexes[vFirst][vSecond][vertexIndexToReuse] == -1 or directionNibble == 4:
            firstVertex = vertexCode & 0x000F
            secondVertex = (vertexCode & 0x00F0) >> 4
            newVertex = InterpolateTransitionEdge(cubePosition, scale, step, firstVertex, secondVertex, corners, transitionCornerOffset)
            vertices.append(newVertex)
            newVertexIndex = len(vertices) - 1
            if directionNibble == 8:
                vertexSharingIndexes[vFirst][vSecond][vertexIndexToReuse] = newVertexIndex
            vertexIndexes.append(newVertexIndex)
        else:
            vertexIndexes.append(vertexSharingIndexes[vFirst][vSecond][vertexIndexToReuse])
            
    for i in range(0, len(vertexIndexes), 3):
        if (reverseWinding ^ faceReverseWinding):
            triangles.extend([vertexIndexes[i], vertexIndexes[i+1], vertexIndexes[i+2]])
        else:
            triangles.extend([vertexIndexes[i], vertexIndexes[i+2], vertexIndexes[i+1]])
```

## Operating characteristics
*   **Time Complexity:** Proportional to the number of transition cells in the 2D grid, with each cell requiring constant-time lookup and interpolation [S3, unofficial].
*   **Memory Complexity:** Proportional to the number of vertices in the transition mesh [S3, unofficial]. The `vertexSharingIndexes` array adds overhead proportional to the boundary dimensions [S3, unofficial].
*   **Performance:** The implementation uses `UInt16` for indices, limiting the total vertex count to 65,535 [S3, unofficial]. Exceeding this requires switching to `UInt32` and `uint` [S3, unofficial].
*   **Strengths:** Ensures manifold connectivity between LOD levels, preventing visual holes [S2, unofficial].
*   **Limitations:** Requires careful handling of winding order across different faces, often necessitating manual correction flags (`faceReverseWinding`) [S3, unofficial]. The transition cell size parameter (`transitionCellSize`) affects visual quality and may require shader support to pull in vertices of the main mesh [S3, unofficial]. Suited only to smooth terrain [S1, unofficial].

## Background
The Transvoxel algorithm was partially implemented in the context of real-time volume rendering with geometry shaders, allowing for simple LOD activation and surface shifting to reduce holes between different LODs [S2, unofficial]. The specific transition face generation method described here is derived from a Unity-based implementation [S3, unofficial].

## Sources
[S1] research(render,world): LOD strategy for terraformable planet terrain, https://github.com/lobinuxsoft/kooch/issues/614, fetched 2026-10-26 (unofficial)
[S2] AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, https://github.com/AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, fetched 2026-10-27 (unofficial)
[S3] Verdant2202/TransvoxelUnityImplementation, https://github.com/Verdant2202/TransvoxelUnityImplementation, fetched 2026-10-27 (unofficial)
