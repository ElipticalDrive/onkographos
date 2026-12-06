# Voxel Meshing with Smooth Lighting

Also called: Biome-Driven Voxel Material (TSL), VisualMeshingJob, Voxel Surface Generation

## Overview
Voxel Meshing with Smooth Lighting is a surface extraction algorithm that generates a single quad mesh for exposed voxel faces, populating a vertex and index buffer with positions, normals, UVs, and vertex colors for sun and block light based on face direction and block type [S1, unofficial]. It distinguishes itself from flat-shaded siblings by sampling 8 neighboring voxels per face to calculate smooth lighting transitions, effectively baking ambient occlusion and gradient lighting into the vertex colors [S1, S2, unofficial]. This method handles both opaque and alpha (transparent) voxels, separating them into distinct index buffers for correct rendering order [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `Voxels`: `NativeArray<VoxelData>` containing voxel IDs and flags [S1, unofficial].
    *   `SunLight`, `BlockLight`: `NativeArray<VoxelColor>` for the current chunk [S1, unofficial].
    *   `TextureRects`: `NativeArray<VoxelTextureRects>`, indexed by `voxelId - 1` [S1, unofficial].
    *   `NeighborData`: `NativeArray<VoxelColor>` for adjacent chunks (North, East, South, West) for Sun and Block light [S1, unofficial].
    *   `NeighborFlags`: `NeighborDataFlags` enum indicating which neighbor chunks have valid data [S1, unofficial].
    *   `UseSmoothLighting`: Boolean flag determining whether to use smooth lighting or flat lighting [S1, unofficial].
    *   Precomputed Tables: `FaceVerticesTable` (24 `float3`), `FaceNormalsTable` (6 `float3`), `NeighborOffsetsTable` (6 `int3`), `LightNeighborOffsetsTable` (48 `int3`) [S1, unofficial].
*   **Outputs:**
    *   `Vertices`: `NativeList<VertexNative>` [S1, unofficial].
    *   `OpaqueIndices`: `NativeList<uint>` [S1, unofficial].
    *   `AlphaIndices`: `NativeList<uint>` [S1, unofficial].

**Data Structures:**
*   `VoxelTextureRects`: Sequential struct with fields `North`, `East`, `South`, `West`, `Top`, `Bottom` (each `float4` storing `x, y, width, height`) [S1, unofficial]. Access via `GetFace(faceIndex)` switch statement [S1, unofficial].
*   `VertexNative`: Sequential struct with fields: `Position` (`float3`), `Normal` (`float3`), `TexCoord` (`float2`), `SunLight` (`uint`, packed `Color32`: `R | (G << 8) | (B << 16) | (A << 24)`), `BlockLight` (`uint`, packed `Color32`), `TileRepeat` (`float2`) [S1, unofficial].
*   `MeshConstants`: `WIDTH=16`, `HEIGHT=256`, `DEPTH=16` [S1, unofficial].
*   `VoxelFlags`: Bitmask constants `AlphaRender` and `LightSource` [S1, unofficial].
*   `NeighborDataFlags`: Enum `None=0`, `North=1<<0`, `East=1<<1`, `South=1<<2`, `West=1<<3` [S1, unofficial].

**Numbered Steps:**
1.  Initialize output lists: `Vertices`, `OpaqueIndices`, `AlphaIndices` [S1, unofficial].
2.  Loop `z` from 0 to `DEPTH-1` [S1, unofficial].
3.  Loop `y` from 0 to `HEIGHT-1` [S1, unofficial].
4.  Loop `x` from 0 to `WIDTH-1` [S1, unofficial].
5.  Calculate `voxelIdx = x + WIDTH * (y + HEIGHT * z)` [S1, unofficial].
6.  Get `voxel = Voxels[voxelIdx]` [S1, unofficial]. If `voxel.Id == 0`, continue [S1, unofficial].
7.  Create `voxelPos = int3(x, y, z)` [S1, unofficial].
8.  Loop `face` from 0 to 5 [S1, unofficial].
9.  Call `ProcessFace(voxelPos, voxel, face)` [S1, unofficial].

**ProcessFace(voxelPos, voxel, face):**
1.  Get `neighborOffset = NeighborOffsetsTable[face]` [S1, unofficial].
2.  Calculate `neighborPos = voxelPos + neighborOffset` [S1, unofficial].
3.  Determine `neighbor` voxel and light values [S1, unofficial]:
    *   If `InBounds(neighborPos)`:
        *   `neighborIdx = VoxelIndex(neighborPos)` [S1, unofficial].
        *   `neighbor = Voxels[neighborIdx]` [S1, unofficial].
        *   `neighborSun = SunLight[neighborIdx]` [S1, unofficial].
        *   `neighborBlock = BlockLight[neighborIdx]` [S1, unofficial].
    *   Else:
        *   Sample from neighbor chunks based on `face` direction and `NeighborFlags` [S1, unofficial].
        *   If no neighbor data, clamp position to current chunk bounds and sample from current chunk border [S1, unofficial].
4.  Skip face generation if `neighbor.Id != 0` AND `(neighbor.Flags & VoxelFlags.AlphaRender) == 0` (neighbor is opaque) [S1, unofficial].
5.  Skip face generation if `voxel.Id == neighbor.Id` [S1, unofficial].
6.  Retrieve texture rectangle: `texRects = TextureRects[(int)voxel.Id - 1]`; `rect = texRects.GetFace(face)` [S1, unofficial].
7.  Calculate UV coordinates for the four vertices of the face quad:
    *   `uv0` (bottom-left), `uv1` (top-left), `uv2` (top-right), `uv3` (bottom-right) derived from `rect` [S1, unofficial].
8.  Determine flags:
    *   `normal = FaceNormalsTable[face]` [S1, unofficial].
    *   `isAlpha = (voxel.Flags & VoxelFlags.AlphaRender) != 0` [S1, unofficial].
    *   `isLightSource = (voxel.Flags & VoxelFlags.LightSource) != 0` [S1, unofficial].
9.  Calculate vertex lighting [S1, unofficial]:
    *   If `UseSmoothLighting` is true:
        *   Call `CalculateSmoothLighting(neighborPos, face, out sunLight0..3, out blockLight0..3)` [S1, unofficial].
    *   Else (Flat Lighting):
        *   `flatSun = PackColor(neighborSun)` [S1, unofficial].
        *   `flatBlock = isLightSource ? PackColor(voxel.ColorData) : PackColor(neighborBlock)` [S1, unofficial].
        *   Assign `flatSun`/`flatBlock` to all 4 vertices [S1, unofficial].
10. Override block light for light source voxels: If `isLightSource`, set all `blockLight0..3` to `PackColor(voxel.ColorData)` [S1, unofficial].
11. Add 4 vertices to the vertex buffer. For each vertex `v` (0-3) [S1, unofficial]:
    *   Get `localPos` from `FaceVerticesTable[face*4 + v]` [S1, unofficial].
    *   `worldPos = voxelPos + localPos` [S1, unofficial].
    *   Assign `UV` and light values based on `v` index (`0->uv0/sun0/block0`, `1->uv1/sun1/block1`, etc.) [S1, unofficial].
    *   Add `VertexNative(worldPos, normal, uv, sunLight, blockLight)` to `Vertices` [S1, unofficial].
12. Add 6 triangle indices for the quad. Use `vertexBase = Vertices.Length - 4` [S1, unofficial].
    *   Indices: `vertexBase, vertexBase+1, vertexBase+2, vertexBase, vertexBase+2, vertexBase+3` [S1, unofficial].
    *   Append to `AlphaIndices` if `isAlpha`, else `OpaqueIndices` [S1, unofficial].

**CalculateSmoothLighting(neighborPos, face, out sunLight0..3, out blockLight0..3):**
1.  Get `centerLight` via `SampleLight(neighborPos, out centerSun, out centerBlock)` [S1, unofficial].
2.  Sample 8 neighbor positions using `LightNeighborOffsetsTable[face * 8 + i]` for `i` in 0..7. Store results in `sunSamples` and `blockSamples` arrays [S1, unofficial].
3.  Calculate vertex lighting by averaging 4 light samples per vertex [S1, unofficial]:
    *   Vertex 0: `AverageLight(center, samples[4], samples[5], samples[6])` [S1, unofficial].
    *   Vertex 1: `AverageLight(center, samples[6], samples[7], samples[0])` [S1, unofficial].
    *   Vertex 2: `AverageLight(center, samples[0], samples[1], samples[2])` [S1, unofficial].
    *   Vertex 3: `AverageLight(center, samples[2], samples[3], samples[4])` [S1, unofficial].

**AverageLight(center, s0, s1, s2):**
1.  Decompose 4 `VoxelColors` into RGB components [S1, unofficial].
2.  Calculate average for each channel:
    *   `r = (cr + s0.r + s1.r + s2.r) >> 2` [S1, unofficial].
    *   `g = (cg + s0.g + s1.g + s2.g) >> 2` [S1, unofficial].
    *   `b = (cb + s0.b + s1.b + s2.b) >> 2` [S1, unofficial].
3.  Pack back into `uint` using `PackColor(r, g, b, 255)` [S1, unofficial].

**SampleLight(pos):**
1.  If `pos.y < 0` or `pos.y >= HEIGHT`, return black `(0,0,0)` [S1, unofficial].
2.  If `InBounds(pos)`, sample directly from `SunLight`/`BlockLight` [S1, unofficial].
3.  If out of bounds in X/Z:
    *   Check `NeighborFlags` for North/South/East/West [S1, unofficial].
    *   If flag set and wrapped position is valid within neighbor chunk dimensions, sample from neighbor chunk arrays [S1, unofficial].
    *   If no neighbor data, clamp position to current chunk bounds and sample from current chunk border [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def VoxelMeshingWithSmoothLighting(Voxels, SunLight, BlockLight, TextureRects, NeighborData, NeighborFlags, UseSmoothLighting):
    WIDTH = 16
    HEIGHT = 256
    DEPTH = 16
    
    Vertices = []
    OpaqueIndices = []
    AlphaIndices = []
    
    # Precomputed tables from evidence [S1, unofficial]
    FaceVerticesTable = [
        (1,0,1), (1,1,1), (0,1,1), (0,0,1),  # Face 0 (North +Z)
        (1,0,0), (1,1,0), (1,1,1), (1,0,1),  # Face 1 (East +X)
        (0,0,0), (0,1,0), (1,1,0), (1,0,0),  # Face 2 (South -Z)
        (0,0,1), (0,1,1), (0,1,0), (0,0,0),  # Face 3 (West -X)
        (0,1,0), (0,1,1), (1,1,1), (1,1,0),  # Face 4 (Top +Y)
        (0,0,1), (0,0,0), (1,0,0), (1,0,1)   # Face 5 (Bottom -Y)
    ]
    FaceNormalsTable = [(0,0,1), (1,0,0), (0,0,-1), (-1,0,0), (0,1,0), (0,-1,0)]
    NeighborOffsetsTable = [(0,0,1), (1,0,0), (0,0,-1), (-1,0,0), (0,1,0), (0,-1,0)]
    LightNeighborOffsetsTable = [
        (0,1,0), (-1,1,0), (-1,0,0), (-1,-1,0), (0,-1,0), (1,-1,0), (1,0,0), (1,1,0),  # Face 0
        (0,1,0), (0,1,1), (0,0,1), (0,-1,1), (0,-1,0), (0,-1,-1), (0,0,-1), (0,1,-1),  # Face 1
        (0,1,0), (1,1,0), (1,0,0), (1,-1,0), (0,-1,0), (-1,-1,0), (-1,0,0), (-1,1,0),  # Face 2
        (0,1,0), (0,1,-1), (0,0,-1), (0,-1,-1), (0,-1,0), (0,-1,1), (0,0,1), (0,1,1),  # Face 3
        (0,0,1), (1,0,1), (1,0,0), (1,0,-1), (0,0,-1), (-1,0,-1), (-1,0,0), (-1,0,1),  # Face 4
        (0,0,-1), (1,0,-1), (1,0,0), (1,0,1), (0,0,1), (-1,0,1), (-1,0,0), (-1,0,-1)   # Face 5
    ]
    
    VoxelFlags = type('VoxelFlags', (), {'AlphaRender': 1, 'LightSource': 2})
    NeighborDataFlags = type('NeighborDataFlags', (), {'None': 0, 'North': 1, 'East': 2, 'South': 4, 'West': 8})
    
    def VoxelIndex(x, y, z):
        return x + WIDTH * (y + HEIGHT * z)
    
    def InBounds(pos):
        return 0 <= pos[0] < WIDTH and 0 <= pos[1] < HEIGHT and 0 <= pos[2] < DEPTH
    
    def PackColor(r, g, b, a=255):
        return (r | (g << 8) | (b << 16) | (a << 24))
    
    def SampleLight(pos):
        if pos[1] < 0 or pos[1] >= HEIGHT:
            return (0, 0, 0)
        if InBounds(pos):
            idx = VoxelIndex(pos[0], pos[1], pos[2])
            return (SunLight[idx], BlockLight[idx])
        
        # Out of bounds in X/Z
        face = 0
        if pos[0] >= WIDTH: face = 1
        elif pos[0] < 0: face = 3
        elif pos[2] >= DEPTH: face = 0
        elif pos[2] < 0: face = 2
        
        flag = NeighborDataFlags.North if face == 0 else NeighborDataFlags.East if face == 1 else NeighborDataFlags.South if face == 2 else NeighborDataFlags.West
        if NeighborFlags & flag:
            # [G] Exact neighbor chunk array indexing omitted as source cuts off; logic samples from neighbor chunk arrays if valid
            pass
        # Clamp to current chunk bounds
        clamp_x = max(0, min(pos[0], WIDTH - 1))
        clamp_z = max(0, min(pos[2], DEPTH - 1))
        idx = VoxelIndex(clamp_x, pos[1], clamp_z)
        return (SunLight[idx], BlockLight[idx])

    def AverageLight(c, s0, s1, s2):
        r = (c[0] + s0[0] + s1[0] + s2[0]) >> 2
        g = (c[1] + s0[1] + s1[1] + s2[1]) >> 2
        b = (c[2] + s0[2] + s1[2] + s2[2]) >> 2
        return PackColor(r, g, b)

    def CalculateSmoothLighting(neighborPos, face):
        centerSun, centerBlock = SampleLight(neighborPos)
        
        lightBase = face * 8
        samples = []
        for i in range(8):
            offset = LightNeighborOffsetsTable[lightBase + i]
            samplePos = (neighborPos[0] + offset[0], neighborPos[1] + offset[1], neighborPos[2] + offset[2])
            sSun, sBlock = SampleLight(samplePos)
            samples.append((sSun, sBlock))
            
        sun0 = AverageLight(centerSun, samples[4][0], samples[5][0], samples[6][0])
        block0 = AverageLight(centerBlock, samples[4][1], samples[5][1], samples[6][1])
        sun1 = AverageLight(centerSun, samples[6][0], samples[7][0], samples[0][0])
        block1 = AverageLight(centerBlock, samples[6][1], samples[7][1], samples[0][1])
        sun2 = AverageLight(centerSun, samples[0][0], samples[1][0], samples[2][0])
        block2 = AverageLight(centerBlock, samples[0][1], samples[1][1], samples[2][1])
        sun3 = AverageLight(centerSun, samples[2][0], samples[3][0], samples[4][0])
        block3 = AverageLight(centerBlock, samples[2][1], samples[3][1], samples[4][1])
        
        return (sun0, sun1, sun2, sun3), (block0, block1, block2, block3)

    def ProcessFace(voxelPos, voxel, face):
        neighborOffset = NeighborOffsetsTable[face]
        neighborPos = (voxelPos[0] + neighborOffset[0], voxelPos[1] + neighborOffset[1], voxelPos[2] + neighborOffset[2])
        
        if InBounds(neighborPos):
            neighborIdx = VoxelIndex(neighborPos[0], neighborPos[1], neighborPos[2])
            neighbor = Voxels[neighborIdx]
            neighborSun = SunLight[neighborIdx]
            neighborBlock = BlockLight[neighborIdx]
        else:
            neighborSun, neighborBlock = SampleLight(neighborPos)
            neighbor = Voxels[0]
            
        if neighbor.Id != 0 and not (neighbor.Flags & VoxelFlags.AlphaRender):
            return
            
        if voxel.Id == neighbor.Id:
            return
            
        texRects = TextureRects[voxel.Id - 1]
        rect = texRects.GetFace(face)
        
        uv0 = (rect.x, rect.y)
        uv1 = (rect.x, rect.y + rect.height)
        uv2 = (rect.x + rect.width, rect.y + rect.height)
        uv3 = (rect.x + rect.width, rect.y)
        
        normal = FaceNormalsTable[face]
        isAlpha = bool(voxel.Flags & VoxelFlags.AlphaRender)
        isLightSource = bool(voxel.Flags & VoxelFlags.LightSource)
        
        if UseSmoothLighting:
            sunLights, blockLights = CalculateSmoothLighting(neighborPos, face)
        else:
            flatSun = PackColor(neighborSun)
            flatBlock = PackColor(voxel.ColorData) if isLightSource else PackColor(neighborBlock)
            sunLights = (flatSun, flatSun, flatSun, flatSun)
            blockLights = (flatBlock, flatBlock, flatBlock, flatBlock)
            
        if isLightSource:
            lightColor = PackColor(voxel.ColorData)
            blockLights = (lightColor, lightColor, lightColor, lightColor)
            
        vertexBase = len(Vertices)
        
        for v in range(4):
            localPos = FaceVerticesTable[face * 4 + v]
            worldPos = (voxelPos[0] + localPos[0], voxelPos[1] + localPos[1], voxelPos[2] + localPos[2])
            
            if v == 0:
                uv, sun, block = uv0, sunLights[0], blockLights[0]
            elif v == 1:
                uv, sun, block = uv1, sunLights[1], blockLights[1]
            elif v == 2:
                uv, sun, block = uv2, sunLights[2], blockLights[2]
            else:
                uv, sun, block = uv3, sunLights[3], blockLights[3]
                
            Vertices.append({
                'Position': worldPos,
                'Normal': normal,
                'TexCoord': uv,
                'SunLight': sun,
                'BlockLight': block,
                'TileRepeat': (0, 0)
            })
            
        indices = [
            vertexBase, vertexBase + 1, vertexBase + 2,
            vertexBase, vertexBase + 2, vertexBase + 3
        ]
        
        if isAlpha:
            AlphaIndices.extend(indices)
        else:
            OpaqueIndices.extend(indices)

    for z in range(DEPTH):
        for y in range(HEIGHT):
            for x in range(WIDTH):
                voxelIdx = VoxelIndex(x, y, z)
                voxel = Voxels[voxelIdx]
                if voxel.Id == 0:
                    continue
                voxelPos = (x, y, z)
                for face in range(6):
                    ProcessFace(voxelPos, voxel, face)
                    
    return Vertices, OpaqueIndices, AlphaIndices
```

## Subtopics

### [Optimized Indexed Geometry](11006-optimized-indexed-geometry.md)
Generates optimized indexed quad geometry for active voxels, reducing primitive count via heightfield data. Choose when vertex sharing is critical and heightfield data is available.

### [Chunk Meshing with Damage and Burning State](15835-chunk-meshing-with-damage-and-burning-state.md)
Generates mesh geometry for voxel chunks in WebAssembly, incorporating damage and burning state to modify vertex attributes. Choose when dynamic visual states (health, fire) require per-vertex attribute modification.

### [Voxel Mesh Generation (Greedy/Immediate)](18012-voxel-mesh-generation-greedy-immediate.md)
Generates a static Unity `Mesh` object by iterating through voxels and checking face visibility, omitting smooth lighting. Choose for simple geometric representation where lighting performance is prioritized over visual smoothness.

## Operating characteristics
*   **Time Complexity:** $O(V \cdot F \cdot L)$, where $V$ is the number of voxels, $F$ is the number of faces (6), and $L$ is the cost of lighting calculation (constant for flat, higher for smooth due to 8 neighbor samples) [S1, unofficial].
*   **Memory Complexity:** $O(V)$ for vertex and index storage [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales linearly with chunk size [S1, unofficial]. Chunk dimensions are fixed at $16 \times 256 \times 16$ [S1, unofficial].
*   **Strengths:** Smooth lighting transitions improve visual quality; handles alpha and opaque voxels; supports neighbor chunk sampling for seamless world rendering [S1, S2, unofficial].
*   **Limitations:** Boundary voxels require complex neighbor data handling; smooth lighting increases computational cost per face [S1, unofficial].
*   **When to use:** When visual smoothness is important and neighbor data is available [S1, unofficial].
*   **When not:** When performance is critical and flat shading is acceptable, or when neighbor data is unavailable [S1, unofficial].

## Background
Originating from the VektorKnight/vektor-voxels project [S1, unofficial], this method is a Burst-compiled job for generating voxel chunk meshes [S1, unofficial]. It was further refined in the context of TSL/WebGPU materials for "Phase 9" voxel surface exploration, where it was integrated with biome-driven fog and normal jitter for enhanced visual fidelity [S2, unofficial].

## Sources
[S1] VektorKnight/vektor-voxels, https://github.com/VektorKnight/vektor-voxels, fetched 2026-10-27 (unofficial)
[S2] Phase 9: Voxel Surface Exploration, https://github.com/LundstedtAdam/SolarSystem/pull/4, fetched 2026-10-28 (unofficial)
