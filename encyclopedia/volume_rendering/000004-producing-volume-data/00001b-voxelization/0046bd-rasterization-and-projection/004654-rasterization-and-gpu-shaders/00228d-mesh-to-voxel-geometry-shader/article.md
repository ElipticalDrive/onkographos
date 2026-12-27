# Mesh-to-Voxel Geometry Shader

Also called: DirectX geometry shader voxelization, Mesh to voxel shaders

## Overview
The Mesh-to-Voxel Geometry Shader is a real-time DirectX technique that converts mesh objects into voxel-like cubes by iterating over integer grid positions within a triangle's bounding box and emitting explicit cube geometry for grid cells close to the triangle plane [S1, unofficial]. Unlike rasterization-based voxelization which fills pixels or depth buffers, this method explicitly generates 3D cube primitives for every grid cell intersecting the triangle, resulting in significantly higher vertex and triangle counts but allowing for direct lighting calculations per voxel face [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A triangle defined by three vertices in clip space, transformed to world space. The vertex structure `appdata` contains `Position` (float3), `UV` (float4), `Normal` (float4), `Tangent` (float4), and `Binormal` (float4) [S1, unofficial].
*   **Output:** A stream of triangles forming voxel cubes. The geometry shader output structure `geoOutput` contains `HPosition` (float4, homogeneous clip-space position), `UV` (float2), and `Color` (float4) [S1, unofficial].

**Data Structures**
*   `cubes`: An array of `float4` with a maximum size of 100, storing voxel centers as the first three components and `1.0 - tempDist` as the fourth component [S1, unofficial].
*   `pos1` through `pos8`: Temporary `float4` variables storing the 8 vertices of a single voxel cube centered at a valid grid position [S1, unofficial].

**Parameters**
*   `size`: The half-extent of the generated voxel cubes. Hardcoded to `0.5` [S1, unofficial].
*   `Lamp0Pos`: World-space position of the point light source. Default `{-0.5, 2.0, 1.25}` [S1, unofficial].
*   `Lamp0Color`: Color/intensity of the point light source. Default `{2.0, 2.0, 2.0}` [S1, unofficial].
*   Distance threshold: Hardcoded to `1.0` for voxel inclusion [S1, unofficial].

**Algorithm Steps**
1.  **Transform Vertices:** Transform the three input triangle vertices (`In[0]`, `In[1]`, `In[2]`) from clip space to world space using the `WorldXf` matrix to obtain `wpos1`, `wpos2`, and `wpos3` [S1, unofficial].
2.  **Compute Bounding Box:** Calculate the axis-aligned bounding box (AABB) of the triangle in world space by finding the minimum integer coordinates `(Ax, Ay, Az)` and maximum integer coordinates `(Bx, By, Bz)` through implicit integer casting of the world-space vertex coordinates, which truncates towards zero [S1, unofficial].
3.  **Compute Triangle Normal:** Calculate the world-space normal `wNormal` by normalizing the cross product of two edge vectors: `edgeA = wpos2 - wpos1` and `edgeB = wpos3 - wpos1` [S1, unofficial].
4.  **Compute Plane Delta:** Calculate the plane constant `delta` using the formula:
    $$ \delta = \text{dot}(wpos1, wNormal) $$
    where `wpos1` is a vertex on the triangle plane and `wNormal` is the normalized plane normal [S1, unofficial].
5.  **Iterate Grid Positions:** Loop through all integer grid positions `(x, y, z)` within the bounding box `[Ax, Bx]`, `[Ay, By]`, `[Az, Bz]` [S1, unofficial].
6.  **Project and Distance Check:** For each grid point `curPos = (x, y, z)`:
    *   Project `curPos` onto the triangle plane to get `tempPos`:
        $$ tempPos = curPos + (\delta - \text{dot}(curPos, wNormal)) \times wNormal $$
    *   Calculate the Euclidean distance `tempDist` between `curPos` and `tempPos`:
        $$ tempDist = \text{distance}(curPos, tempPos) $$
    *   If `tempDist < 1.0`, proceed to the next check [S1, unofficial].
7.  **Point-in-Triangle Test:** Check if `curPos` lies inside the triangle using a `PointInTriangle` function, which verifies if the point is on the same side of all three edges defined by the triangle vertices [S1, unofficial].
8.  **Store Valid Voxels:** If the point is inside the triangle, store the voxel center and distance metric in the `cubes` array:
    ```python
    cubes[numCubes] = float4(curPos, 1.0 - tempDist)
    numCubes += 1
    ```
    If `numCubes` exceeds 100, the algorithm stops adding cubes for this triangle [S1, unofficial].
9.  **Generate Cube Geometry:** For each valid voxel center stored in `cubes`:
    *   Let `position` be the voxel center.
    *   Define the 8 vertices of a cube with half-extent `size` (0.5) centered at `position`:
        ```python
        pos1 = position + (-size,  size, -size)
        pos2 = position + (-size, -size, -size)
        pos3 = position + ( size,  size, -size)
        pos4 = position + ( size, -size, -size)
        pos5 = position + (-size,  size,  size)
        pos6 = position + (-size, -size,  size)
        pos7 = position + ( size,  size,  size)
        pos8 = position + ( size, -size,  size)
        ```
    *   Calculate diffuse lighting for each of the 6 faces [S1, unofficial]. For each face, compute the face normal via the cross product of two edges, compute the light vector from the voxel position to `Lamp0Pos`, and calculate:
        $$ diffuseValue = \max(\text{dot}(lightVector, faceNormal), 0.0) $$
        The face color is `Lamp0Color * (1,1,1) * diffuseValue` [S1, unofficial].
    *   Assign colors to the 12 triangles forming the cube [S1, unofficial]. Each triangle's color is the average of the diffuse colors of the 3 faces it belongs to, multiplied by `Lamp0Color` and a uniform color `(1,1,1)` [S1, unofficial]. Alpha is hardcoded to `1.0` [S1, unofficial].
    *   Transform each vertex to clip space using `ViewIXf` and append to the output stream [S1, unofficial].
10. **End Primitive Strip:** Call `TriStream.RestartStrip()` after processing all cubes for the input triangle [S1, unofficial].
11. **Pixel Shading:** The pixel shader multiplies the interpolated vertex color (from the geometry shader) with the sampled diffuse texture color [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def MeshToVoxelGS(In_vertices, WorldXf, ViewIXf, Lamp0Pos, Lamp0Color, size=0.5):
    # In_vertices: list of 3 vertexOutput dicts with 'HPosition' (list of 4), 'UV' (list of 2)
    wpos1 = mul(In_vertices[0]['HPosition'], WorldXf)
    wpos2 = mul(In_vertices[1]['HPosition'], WorldXf)
    wpos3 = mul(In_vertices[2]['HPosition'], WorldXf)

    # Compute AABB with integer truncation towards zero
    Ax = int(wpos1[0]); Bx = int(wpos1[0])
    if wpos2[0] < Ax: Ax = int(wpos2[0])
    if wpos2[0] > Bx: Bx = int(wpos2[0])
    if wpos3[0] < Ax: Ax = int(wpos3[0])
    if wpos3[0] > Bx: Bx = int(wpos3[0])

    Ay = int(wpos1[1]); By = int(wpos1[1])
    if wpos2[1] < Ay: Ay = int(wpos2[1])
    if wpos2[1] > By: By = int(wpos2[1])
    if wpos3[1] < Ay: Ay = int(wpos3[1])
    if wpos3[1] > By: By = int(wpos3[1])

    Az = int(wpos1[2]); Bz = int(wpos1[2])
    if wpos2[2] < Az: Az = int(wpos2[2])
    if wpos2[2] > Bz: Bz = int(wpos2[2])
    if wpos3[2] < Az: Az = int(wpos3[2])
    if wpos3[2] > Bz: Bz = int(wpos3[2])

    edgeA = sub(wpos2, wpos1)
    edgeB = sub(wpos3, wpos1)
    wNormal = normalize(cross(edgeA, edgeB))
    delta = dot(wpos1, wNormal)

    cubes = []
    for x in range(Ax, Bx + 1):
        for y in range(Ay, By + 1):
            for z in range(Az, Bz + 1):
                curPos = float3(x, y, z)
                tempPos = add(curPos, scale(wNormal, delta - dot(curPos, wNormal)))
                tempDist = distance(curPos, tempPos)
                if tempDist < 1.0 and PointInTriangle(curPos, wpos1, wpos2, wpos3):
                    cubes.append((curPos, 1.0 - tempDist))

    output_vertices = []
    for cube in cubes:
        position = cube[0]
        # Define 8 cube vertices
        pos1 = add(position, float3(-size,  size, -size))
        pos2 = add(position, float3(-size, -size, -size))
        pos3 = add(position, float3( size,  size, -size))
        pos4 = add(position, float3( size, -size, -size))
        pos5 = add(position, float3(-size,  size,  size))
        pos6 = add(position, float3(-size, -size,  size))
        pos7 = add(position, float3( size,  size,  size))
        pos8 = add(position, float3( size, -size,  size))

        # Calculate 6 face normals and diffuse colors
        n1 = normalize(cross(sub(pos2, pos1), sub(pos3, pos1)))
        l1 = normalize(sub(Lamp0Pos, position))
        c1 = scale(Lamp0Color, max(dot(l1, n1), 0.0))

        n2 = normalize(cross(sub(pos7, pos3), sub(pos4, pos3)))
        l2 = normalize(sub(Lamp0Pos, position))
        c2 = scale(Lamp0Color, max(dot(l2, n2), 0.0))

        n3 = normalize(cross(sub(pos5, pos1), sub(pos2, pos1)))
        l3 = normalize(sub(Lamp0Pos, position))
        c3 = scale(Lamp0Color, max(dot(l3, n3), 0.0))

        n4 = normalize(cross(sub(pos7, pos5), sub(pos6, pos5)))
        l4 = normalize(sub(Lamp0Pos, position))
        c4 = scale(Lamp0Color, max(dot(l4, n4), 0.0))

        n5 = normalize(cross(sub(pos3, pos1), sub(pos5, pos1)))
        l5 = normalize(sub(Lamp0Pos, position))
        c5 = scale(Lamp0Color, max(dot(l5, n5), 0.0))

        n6 = normalize(cross(sub(pos4, pos2), sub(pos6, pos2)))
        l6 = normalize(sub(Lamp0Pos, position))
        c6 = scale(Lamp0Color, max(dot(l6, n6), 0.0))

        # Compute per-vertex colors as average of 3 adjacent faces
        v1 = scale(add(add(c1, c3), c5), 1.0/3.0)
        v2 = scale(add(add(c1, c3), c6), 1.0/3.0)
        v3 = scale(add(add(c1, c2), c5), 1.0/3.0)
        v4 = scale(add(add(c1, c2), c6), 1.0/3.0)
        v5 = scale(add(add(c3, c4), c5), 1.0/3.0)
        v6 = scale(add(add(c3, c4), c6), 1.0/3.0)
        v7 = scale(add(add(c2, c4), c5), 1.0/3.0)
        v8 = scale(add(add(c2, c4), c6), 1.0/3.0)

        # Emit 12 triangles with vertex colors
        triangles = [
            (pos1, pos2, pos3, v1, v2, v3),
            (pos1, pos3, pos4, v1, v3, v4),
            (pos3, pos4, pos7, v3, v4, v7),
            (pos3, pos7, pos8, v3, v7, v8),
            (pos1, pos2, pos5, v1, v2, v5),
            (pos1, pos5, pos6, v1, v5, v6),
            (pos5, pos6, pos7, v5, v6, v7),
            (pos5, pos7, pos8, v5, v7, v8),
            (pos1, pos3, pos5, v1, v3, v5),
            (pos1, pos5, pos7, v1, v5, v7),
            (pos2, pos4, pos6, v2, v4, v6),
            (pos2, pos6, pos8, v2, v6, v8)
        ]

        for v_a, v_b, v_c, c_a, c_b, c_c in triangles:
            hpos_a = mul(v_a, ViewIXf)
            hpos_b = mul(v_b, ViewIXf)
            hpos_c = mul(v_c, ViewIXf)
            output_vertices.append({'HPosition': hpos_a, 'UV': In_vertices[0]['UV'], 'Color': list(c_a) + [1.0]})
            output_vertices.append({'HPosition': hpos_b, 'UV': In_vertices[0]['UV'], 'Color': list(c_b) + [1.0]})
            output_vertices.append({'HPosition': hpos_c, 'UV': In_vertices[0]['UV'], 'Color': list(c_c) + [1.0]})

    return output_vertices

def PointInTriangle(p, a, b, c):
    return SameSide(p, a, b, c) and SameSide(p, b, a, c) and SameSide(p, c, a, b)

def SameSide(p1, p2, a, b):
    cp1 = cross(sub(b, a), sub(p1, a))
    cp2 = cross(sub(b, a), sub(p2, a))
    return dot(cp1, cp2) >= 0

def float3(x, y, z): return (x, y, z)
def float4(x, y, z, w): return (x, y, z, w)
def add(a, b): return tuple(a[i]+b[i] for i in range(len(a)))
def sub(a, b): return tuple(a[i]-b[i] for i in range(len(a)))
def scale(v, s): return tuple(v[i]*s for i in range(len(v)))
def mul(v, m): return tuple(sum(v[i]*m[i][j] for i in range(4)) for j in range(4))
def normalize(v): return tuple(x / distance(v, (0,0,0)) for x in v)
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def dot(a, b): return sum(a[i]*b[i] for i in range(len(a)))
def distance(a, b): return math.sqrt(sum((a[i]-b[i])**2 for i in range(len(a))))
```

**Edge Cases and Pitfalls**
*   **Bounding Box Truncation:** The bounding box calculation uses integer casting which truncates towards zero. This may cause voxels to be missed if the triangle spans negative coordinates or if the bounding box is not tightly aligned with the grid [S1, unofficial].
*   **Distance Threshold:** The distance threshold for voxel inclusion is hardcoded to `1.0`. This means voxels are included if their center is within distance `1.0` of the triangle plane, regardless of the voxel size (`0.5`) [S1, unofficial].
*   **Cube Limit:** The algorithm uses a fixed-size array of 100 cubes. If a triangle intersects more than 100 grid cells, the remaining voxels are not generated [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The inner loop performs a point-in-triangle test and distance calculation for each grid point in the bounding box [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. The geometry shader uses a fixed-size array of 100 cubes per triangle, but the output vertex buffer size scales with the number of intersected voxels, with 12 triangles (36 vertices) emitted per voxel [S1, unofficial].
*   **Performance:** The method is computationally expensive due to the explicit generation of cube geometry. It results in significantly higher vertex and triangle counts compared to rasterization-based voxelization [S1, unofficial].
*   **Strengths:** Allows for direct per-voxel lighting calculations in the geometry shader. Simple to implement as a single geometry shader pass [S1, unofficial].
*   **Limitations:** High vertex count leads to performance bottlenecks. The truncation-based bounding box can be inaccurate [S1, unofficial].
*   **When to use:** Real-time applications where explicit voxel geometry is required for further processing (e.g., ray marching, physics) and performance is not the primary constraint [S1, unofficial].

## Background
The Mesh-to-Voxel Geometry Shader was developed as a real-time DirectX technique [S1, unofficial]. It is presented as an experimental method for converting mesh objects into voxel-like cubes directly on the GPU using geometry shaders. The technique is part of a broader exploration of real-time voxelization methods, contrasting with traditional rasterization-based approaches by explicitly generating 3D primitives [S1, unofficial].

## Sources
[S1] Mesh to voxel shaders and script, https://www.jonathanlessard.net/?p=18, fetched 2026-10-29 (unofficial)
