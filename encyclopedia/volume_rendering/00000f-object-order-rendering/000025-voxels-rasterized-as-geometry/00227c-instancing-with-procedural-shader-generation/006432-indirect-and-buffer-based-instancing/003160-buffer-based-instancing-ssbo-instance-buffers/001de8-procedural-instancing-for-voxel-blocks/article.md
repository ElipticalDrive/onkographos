# Procedural Instancing for Voxel Blocks

Also called: Cubic Grid Voxel Rendering with Instance Buffers, Procedural Instancing Voxel Rendering, Voxel Block Procedural Instancing

## Overview
Procedural instancing for voxel blocks replaces baked mesh geometry with a compact instance record per voxel, resolving position, color, and occlusion in the vertex shader using a shared cube template [S1, S2, S3, S4, S5, unofficial]. It differs from [Buffer-Based Instancing (SSBO/Instance Buffers)](6501-buffer-based-instancing-ssbo-instance-buffers.md) by computing instance transforms and visibility flags entirely in the vertex stage, avoiding CPU-side mesh generation or complex index buffers [S4, S5, unofficial]. Unlike [Instanced Voxel Renderer](4102-instanced-voxel-renderer.md) which may use standard GPU instancing, this method leverages procedural instancing directives (e.g., `#pragma instancing_options procedural:setup`) to allow custom setup logic for each instance's transformation and parameters [S3, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- A structured buffer (SSBO/StructuredBuffer) containing per-voxel instance data (position, solidity/visibility, texture index, rotation/orientation, tint) [S2, S3, S4, S5, unofficial].
- A shared vertex buffer containing a base geometry template (typically a 24-vertex cube) [S1, S5, unofficial].
- Uniforms for view and projection matrices, chunk offsets, and vertex counts [S5, unofficial].

**Outputs:**
- Rendered voxel blocks with correct position, orientation, color, and occlusion culling [S5, unofficial].

### Data Structures
Implementation layouts vary by platform, but follow these patterns:

**Variant A (Compact Mask - [S1, unofficial]):**
- **Instance Record:** 6 bytes per occupied voxel.
  - Flat grid index (integer).
  - Six-bit surviving-face mask (`uint8`).
  - Orbit byte (`uint8`).
- **Shared Vertex Buffer:** 24-vertex cube template [S1, unofficial].
- **Axis Centre Table:** `Float64Array` on CPU (converted to `f32` for GPU copy) to prevent precision drift [S1, unofficial].

**Variant D (GLSL/C# Structured Buffer - [S5, unofficial]):**
- **ShapeInstance Struct (32 bytes total):**
  - Offset 0: `Vector3` position (12 bytes).
  - Offset 12: `int` texture index (4 bytes).
  - Offset 16: `ushort` shape ID (2 bytes).
  - Offset 18: `ushort` rotation (2 bytes).
  - Offset 20: `Vector3` tint (12 bytes).
  - In GLSL `std430`, this maps to `posX/Y/Z` (floats), `textureIndex` (int), `shapeRotation` (uint), `tintR/G/B` (floats) [S5, unofficial].
  - The `shapeRotation` uint packs two ushorts: lower 16 bits for `shape`, upper 16 bits for `rotation` [S5, unofficial].
- **ShapeVertex Struct (32 bytes total):**
  - `position` (vec3, 12 bytes), `_pad0` (float, 4 bytes), `uv` (vec2, 8 bytes), `_pad2` (float, 4 bytes), `_pad1` (float, 4 bytes) [S5, unofficial].
- **Uniforms Struct:**
  - `view` (mat4, 64 bytes), `projection` (mat4, 64 bytes), `chunkPos` (vec3, 12 bytes), `verticesPerShape` (int, 4 bytes) [S5, unofficial].

### Steps
1. **Instance Data Preparation:** Build instance records for each occupied voxel (face mask/orbit byte for Variant A; position/solidity/rotation for Variants B/C/D) [S1, S2, S3, S4, S5, unofficial]. Upload these records to a GPU buffer [S2, S3, S4, S5, unofficial].
2. **Vertex Shader Setup (Per Instance):** Retrieve instance data using the instance ID (`unity_InstanceID` in Unity, `SV_InstanceID` in HLSL/GLSL) [S2, S3, S4, S5, unofficial]. Construct a transformation matrix `_Matrix` with identity rotation/scale and translation to the voxel position [S2, S3, S4, unofficial]. Set `_Clip` to `0.0` if `isSolid` is `1.0`, or `-1.0` if `isSolid` is `0.0` [S2, S4, unofficial]; alternatively, set `_Clip` to `-1.0 + w` of the position vector [S3, unofficial]. For face occlusion, move hidden face corners outside the clip volume in the vertex shader rather than skipping them, ensuring culling survives translucent fade-ins [S1, unofficial].
3. **Vertex Transformation:** Calculate the vertex index: `Index = gl_VertexID + (shapeRotation & 0xFFFF) * verticesPerShape` [S5, unofficial]. Retrieve the base rotation matrix from a precomputed array using the upper 16 bits of `shapeRotation` (`shapeRotation >> 16u`) [S5, unofficial]. Transform the vertex position: subtract `0.5` from the local vertex position, apply the rotation matrix, add `0.5` back, add the instance position, and add the chunk position (`Uniforms.chunkPos`) [S5, unofficial]. Convert to homogeneous coordinates (`w=1.0`) and transform by view and projection matrices using `mul(mul(float4(worldPosition, 1.0), view), projection)` [S5, unofficial]. For Variants B/C, transform directly by `_Matrix` [S2, S3, S4, unofficial].
4. **Fragment Shader:** Apply clipping using `clip(_Clip)`, which discards fragments if `_Clip < 0` [S2, S3, S4, unofficial]. Output albedo color (from instance buffer or uniform `_Color`) [S3, S4, unofficial]. Output UV coordinates from the vertex buffer (Variant D) [S5, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data layouts matching GLSL std430 / C# explicit FieldOffsets [S5, unofficial]
class ShapeInstance:
    posX: float
    posY: float
    posZ: float
    textureIndex: int
    shapeRotation: int  # Lower 16 bits: shape, Upper 16 bits: rotation
    tintR: float
    tintG: float
    tintB: float

class ShapeVertex:
    position: list[float]  # vec3
    uv: list[float]        # vec2

class Uniforms:
    view: list[list[float]]  # mat4
    projection: list[list[float]]  # mat4
    chunkPos: list[float]    # vec3
    verticesPerShape: int

# Precomputed 24 orientation matrices for cube faces [S5, unofficial]
PRECOMPUTED_ROTATIONS = [...]

class ShapeVaryings:
    clip_pos: list[float]  # vec4
    uv: list[float]        # vec2
    tint: list[float]      # vec3
    texture_index: int

def mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def mat_vec_mul(M: list[list[float]], v: list[float]) -> list[float]:
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

def VSMain(vertexID: int, instanceID: int) -> ShapeVaryings:
    instance = ShapeInstances[instanceID]
    shape_idx = instance.shapeRotation & 0xFFFF
    vertex_idx = vertexID + shape_idx * Uniforms.verticesPerShape
    vert = ShapeVertices[vertex_idx]

    rot_mat = PRECOMPUTED_ROTATIONS[instance.shapeRotation >> 16]
    local_pos = [vert.position[i] - 0.5 for i in range(3)]
    rotated_pos = mat_vec_mul(rot_mat, local_pos)
    centered_pos = [rotated_pos[i] + 0.5 for i in range(3)]
    world_pos = [centered_pos[i] + instance.posX + Uniforms.chunkPos[i] for i in range(3)]
    world_pos_w = world_pos + [1.0]

    # HLSL: mul(mul(float4(worldPosition, 1.0), view), projection) [S5, unofficial]
    view_out = mat_vec_mul(Uniforms.view, world_pos_w)
    clip_pos = mat_vec_mul(Uniforms.projection, view_out)

    return ShapeVaryings(clip_pos=clip_pos, uv=vert.uv, tint=[instance.tintR, instance.tintG, instance.tintB], texture_index=instance.textureIndex)

def PSMain(input: ShapeVaryings) -> list[float]:
    color = TextureArraySample(input.uv, input.texture_index)
    color[0] *= input.tint[0]
    color[1] *= input.tint[1]
    color[2] *= input.tint[2]
    return color

# Simulated GPU buffers
ShapeInstances = [...]
ShapeVertices = [...]
def TextureArraySample(uv: list[float], tex_idx: int) -> list[float]:
    return [...] # Standard 3D texture lookup [G]
```

### Parameters
- **Memory per voxel:** 6 bytes (Variant A) vs. over 1 kilobyte for six baked quads [S1, unofficial].
- **_Color:** Albedo color for solid voxels (Unity variants) [S2, S4, unofficial].
- **_Positions:** `StructuredBuffer<float4>` containing instance data (Variant C) [S3, unofficial].
- **UNITY_PROCEDURAL_INSTANCING_ENABLED:** Preprocessor define enabling procedural instancing (Unity) [S2, unofficial].
- **_Matrix:** `Float4x4` transformation matrix (Unity) [S3, unofficial].
- **SPIRV_Cross_BaseInstance:** Uniform or built-in variable for instance ID offset (GLSL) [S5, unofficial].
- **verticesPerShape:** Uniform integer specifying vertices per shape (Variant D) [S5, unofficial].

### Edge Cases and Pitfalls
- **Vertex Work Increase:** Instancing submits whole cubes and discards hidden faces in the vertex shader. For zero-gap layouts, this causes a 2.0× to 3.3× increase in vertex work [S1, unofficial]. This is acceptable because it is vertex work only and no shipped presets cull faces [S1, unofficial].
- **Precision Drift:** GPU `f32` arithmetic drift is bounded to under 1e-7 of the unit box, which is less than half a step of an 8-bit channel [S1, unofficial]. The axis centre table is kept as `Float64Array` on CPU to prevent precision drift [S1, unofficial].
- **Matrix Multiplication Order:** Row-major vs column-major matrix multiplication must be handled correctly, often using workarounds like `spvWorkaroundRowMajor` [S5, unofficial].
- **Shader Compile Failures:** A failed shader compile may not throw an error but result in nothing being drawn, requiring screenshot-based assertions for verification [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Geometry build speed is 1.9–4.6× faster than pre-branch core methods [S1, unofficial]. Whole build speed is 1.3–1.8× faster [S1, unofficial].
- **Memory Complexity:** Memory per voxel is reduced from over 1 kilobyte to 6 bytes (Variant A) [S1, unofficial]. At R=64, specimen memory is reduced from 42.0 MB to 649 KB (19–65× smaller) [S1, unofficial]. Worker message size is reduced from 42.3 MB to 457 KB (92× reduction) [S1, unofficial].
- **Measured Performance:** Maintains interactive frame rates of approximately 60 FPS at high voxel densities [S3, unofficial]. Cache capacity at R=64 increases from 6 specimens to about 394 specimens before exhausting `CACHE_BYTES` [S1, unofficial].
- **Strengths:** Reduces memory by 19–65× and increases cache capacity from 6 to ~394 specimens at R=64 [S1, unofficial]. Faster geometry build (1.9–4.6×) [S1, unofficial]. Avoids CPU-side mesh generation [S4, S5, unofficial].
- **Limitations:** Increases vertex work by 2.0× to 3.3× for zero-gap layouts due to submitting whole cubes [S1, unofficial]. Requires careful precision handling (f32 drift <1e-7) and row/column-major matrix workarounds [S1, S5, unofficial].
- **When to Use:** When memory bandwidth is a bottleneck or dynamic voxel data requires rendering without CPU mesh generation [S1, S4, S5, unofficial].
- **When Not to Use:** When strict face culling is required and the vertex work overhead is unacceptable, or when complex per-voxel geometry beyond cubes is needed [S1, S5, unofficial].

## Background
- **Origin:** This technique is used in the block-showroom project by lardratboy, specifically in `src/scene/instancing.js` and `lattice/recipe.js` [S1, unofficial]. It is also implemented in Unity-based voxel renderers using procedural instancing directives [S2, S3, S4, unofficial].
- **History:** The method evolved from baked mesh rendering to procedural instancing to reduce memory usage and improve build times [S1, unofficial]. It was introduced as part of a feature branch to optimize voxel rendering performance [S1, unofficial].
- **Usage:** Used in block-showroom, UnityGPUMeshVoxelizer, Voxel-Shader, and Cubic-Grid_Voxel_Renderer projects [S1, S2, S3, S4, S5, unofficial].

## Sources
[S1] Feature/center instancing, https://github.com/lardratboy/block-showroom/pull/7, fetched 2026-10-26 (unofficial)
[S2] bzgeb/UnityGPUMeshVoxelizerPart5, https://github.com/bzgeb/UnityGPUMeshVoxelizerPart5, fetched 2026-10-26 (unofficial)
[S3] NotABottle/Voxel-Shader, https://github.com/NotABottle/Voxel-Shader, fetched 2026-10-26 (unofficial)
[S4] bzgeb/UnityGPUMeshVoxelizerPart4, https://github.com/bzgeb/UnityGPUMeshVoxelizerPart4, fetched 2026-10-26 (unofficial)
[S5] rarefushion/Cubic-Grid_Voxel_Renderer, https://github.com/rarefushion/Cubic-Grid_Voxel_Renderer, fetched 2026-10-27 (unofficial)
