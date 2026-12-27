# Raycast Material Retrieval

Also called: GetData, GetDataFast, GetMaterialFromRaycastHit, Texture Mapping in Ray Casting, Triangle Data Retrieval, UV Mapping for Ray Casting

## Overview
Raycast Material Retrieval extracts surface attributes—normal, albedo, emissivity, and alpha—at a ray-surface intersection point to drive shading calculations [S1, unofficial]. It maps geometric data (vertices, textures) to the specific intersection location, enabling local illumination models [S3]. It operates on explicit triangle geometry and UV interpolation rather than scalar field gradients or density accumulation [S3].

## How it works
**Inputs**: Ray intersection parameters (barycentric coordinates `TUVW`, triangle index, mesh index), BVH triangle descriptors (`BVHTris`), vertex data (`BVHVertices`), material references (`BVHTextureReferences`, `BVHEntities`) [S1, unofficial].
**Outputs**: Surface normal $\mathbf{n}$, albedo color $\mathbf{c}_{albedo}$, emissivity $E$, and alpha $\alpha$ [S1, unofficial].

**Data Structures**:
*   `BVHTris`: Array of triangle descriptors. Each contains a `PackedData` field storing vertex indices and packed attributes [S1, unofficial].
*   `BVHVertices`: Array of vertex structures. Each vertex stores position and packed attributes: `PackedData.xy` stores the normal encoded as half-precision floats, and `PackedData.w` stores UV coordinates encoded as half-precision floats [S1, unofficial].
*   `BVHTextureReferences`: Array mapping mesh indices to texture resources and model colors [S1, unofficial].
*   `BVHEntities`: Array storing entity-specific data, including emissivity and alpha packed as 32-bit integers representing float bits [S1, unofficial].

**Steps**:

1.  **Validation**: Check if the hit is valid. If `TUVW.x < 0.0f` or `Mesh < 0`, return default values: $\mathbf{n} = (-1, -1, -1)$, $\mathbf{c}_{albedo} = (0, 0, 0)$, $E = 0$, $\alpha = 0$ [S1, unofficial].
2.  **Triangle Fetch**: Retrieve the triangle index from the hit result. If `hit.triangleIndex >= m_triangleCount`, return failure [S2, unofficial]. Fetch the three vertices $A, B, C$ from `BVHVertices` using indices stored in `BVHTris[hit.triangleIndex].PackedData` [S1, unofficial].
3.  **Barycentric Interpolation**:
    *   **UVs**: Unpack UVs from vertex `PackedData.w` using `unpackHalf2x16`. Interpolate using barycentric coordinates $y, z, w$ (where $y$ corresponds to vertex A, $z$ to B, $w$ to C):
        $$ \mathbf{UV} = (\mathbf{UV}_A \cdot y) + (\mathbf{UV}_B \cdot z) + (\mathbf{UV}_C \cdot w) $$ [S1, unofficial]
    *   **Normals**: Unpack normals from vertex `PackedData.xy` using `unpackHalf2x16`. Interpolate and normalize:
        $$ \mathbf{n}_{raw} = (\mathbf{n}_A \cdot y) + (\mathbf{n}_B \cdot z) + (\mathbf{n}_C \cdot w) $$
        $$ \mathbf{n} = \frac{\mathbf{n}_{raw}}{|\mathbf{n}_{raw}|} $$ [S1, unofficial]
4.  **Attribute Retrieval**:
    *   **Albedo**: If a texture reference `Ref > -1` and `Mesh > -1`, sample the texture at $\mathbf{UV}$: $\mathbf{c}_{albedo} = \text{texture}(\text{Textures}[Ref], \mathbf{UV}.xy).xyz$. If no texture, use `BVHTextureReferences[Mesh].ModelColor.xyz` [S1, unofficial].
    *   **Emissivity & Alpha**: Retrieve from `BVHEntities[EntityIdx]`. Convert packed 32-bit integers to floats:
        $$ E = \text{intBitsToFloat}(\text{BVHEntities}[EntityIdx].\text{Data}[0]) $$
        $$ \alpha = \text{intBitsToFloat}(\text{BVHEntities}[EntityIdx].\text{Data}[1]) $$ [S1, unofficial]

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def unpackHalf2x16(val):
    # Standard helper: extracts two half-precision floats from a 64-bit integer
    return (val & 0xFFFF, (val >> 16) & 0xFFFF)

def UnpackNormal(val):
    # Standard helper: unpacks normal from half-precision packed format
    return (val & 0xFFFF, (val >> 16) & 0xFFFF, 0.0)

def intBitsToFloat(bits):
    # Standard helper: converts 32-bit int to float via bit manipulation
    import struct
    return struct.unpack('!f', struct.pack('!I', bits))[0]

def texture(tex, u, v):
    # Standard helper: samples a 2D texture
    return tex.sample(u, v)

def GetMaterialFromRaycastHit(hit, BVHTris, BVHVertices, BVHTextureReferences, BVHEntities, m_triangleCount):
    # 1. Validation
    if hit.TUVW.x < 0.0 or hit.Mesh < 0:
        return (-1.0, -1.0, -1.0), (0.0, 0.0, 0.0), 0.0, 0.0

    # 2. Triangle Fetch
    tri_idx = hit.triangleIndex
    if tri_idx >= m_triangleCount:
        return None

    packed_A = BVHTris[tri_idx].PackedData.vertex_A
    packed_B = BVHTris[tri_idx].PackedData.vertex_B
    packed_C = BVHTris[tri_idx].PackedData.vertex_C

    A = BVHVertices[packed_A]
    B = BVHVertices[packed_B]
    C = BVHVertices[packed_C]

    # 3. Interpolate UVs
    uv_A = unpackHalf2x16(A.PackedData.w)
    uv_B = unpackHalf2x16(B.PackedData.w)
    uv_C = unpackHalf2x16(C.PackedData.w)

    # TUVW: x=distance, y=barycentric_A, z=barycentric_B, w=barycentric_C
    UV = (uv_A * hit.TUVW.y) + (uv_B * hit.TUVW.z) + (uv_C * hit.TUVW.w)

    # 4. Interpolate Normal
    n_A = UnpackNormal(A.PackedData.xy)
    n_B = UnpackNormal(B.PackedData.xy)
    n_C = UnpackNormal(C.PackedData.xy)

    n_raw = (n_A * hit.TUVW.y) + (n_B * hit.TUVW.z) + (n_C * hit.TUVW.w)
    Normal = n_raw / math.sqrt(sum(v**2 for v in n_raw))

    # 5. Retrieve Albedo
    Ref = BVHTextureReferences[hit.Mesh].TextureRef
    if Ref > -1:
        Albedo = texture(Textures[Ref], UV[0], UV[1])
    else:
        Albedo = BVHTextureReferences[hit.Mesh].ModelColor

    # 6. Retrieve Emissivity and Alpha
    EntityIdx = hit.EntityIndex
    Emissivity = intBitsToFloat(BVHEntities[EntityIdx].Data[0])
    Alpha = intBitsToFloat(BVHEntities[EntityIdx].Data[1])

    return Normal, Albedo, Emissivity, Alpha
```

**Parameters**:
*   `TUVW`: Barycentric coordinates and distance. `TUVW.x` is distance. `TUVW.y`, `TUVW.z`, `TUVW.w` are barycentric weights for vertices A, B, C respectively [S1, unofficial].
*   `Ref`: Texture reference index. A value `> -1` indicates a valid texture to sample; otherwise, the model color is used [S1, unofficial].

**Edge Cases**:
*   **Invalid Hit**: `TUVW.x < 0` or `Mesh < 0` returns a default invalid material state [S1, unofficial].
*   **Out of Bounds**: `triangleIndex` exceeding mesh count returns failure [S2, unofficial].

## Subtopics

### Attribute Retrieval and Shading
Retrieves normal, albedo, emissivity, and alpha for a hit triangle using barycentric interpolation for normals and UVs [S1, unofficial]. It specifically handles the unpacking of `PackedData` fields (XY for normals, W for UVs) and samples textures if a reference is valid [S1, unofficial]. It is chosen when explicit triangle-based shading is required over volume-based or gradient-based shading [S1, unofficial].

### Dominant Material Index Selection
Algorithm to determine the dominant material index from a list of material indices based on occurrence counts [S2, unofficial]. It counts occurrences of each material index using bit shifting: `materialIndex >> 2` for the array index and `materialIndex & 3` for the component within a `uint4` [S2, unofficial]. It finds the material index with the highest occurrence count and updates the dominant index if a higher count is found [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per hit, assuming BVH traversal is $O(\log N)$ and texture lookup is constant time [S1, unofficial].
*   **Memory Complexity**: Depends on the size of `BVHVertices` and `BVHTextureReferences` [S1, unofficial]. Storing normals and UVs in packed 16-bit formats reduces memory bandwidth compared to 32-bit floats [S1, unofficial].
*   **Performance**: `GetDataFast` variant uses `textureLod` with LOD 7 instead of `texture()`, likely for performance or specific filtering requirements [S1, unofficial].
*   **Strengths**: Efficiently maps complex textures to ray-cast surfaces without additional ray bounces. Supports per-vertex attribute interpolation [S3].
*   **Limitations**: Requires explicit triangle geometry (BVH). Does not handle volume-based materials directly [S3].

## Background
The method integrates texture mapping into ray casting by deriving UV coordinates from the parametric representation of the intersection point on the surface geometry, then sampling a 2D texture image at those coordinates to replace or modulate the base material color [S3]. For primitive shapes, UVs are computed analytically; for complex models, precomputed UVs on polygons are interpolated along the hit location [S3]. It is implemented in GPU-based rendering pipelines utilizing BVH acceleration structures for ray-triangle intersection [S1, unofficial][S2, unofficial].

## Sources
[S1] swr06/VolumetricDisplay, https://github.com/swr06/VolumetricDisplay, fetched 2026-10-26 (unofficial)
[S2] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
[S3] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
