# Instanced Voxel Renderer

Also called: Chunk-based Instanced Voxel Rendering, Cubic-Grid Voxel Renderer, Indirect Rendering via SSBO, SSBO-based Instanced Rendering (Pipeline A)

## Overview
A GPU-driven voxel rendering technique that packs shape instances into large Shader Storage Buffer Objects (SSBOs), groups them into spatial chunks, and renders them via instanced drawing with per-chunk frustum culling [S1, unofficial]. It uses a mega-SSBO for packed face data and renders via indirect draw calls with instancing to reconstruct geometry on the GPU [S2, unofficial]. This approach builds on [Buffer-Based Instancing (SSBO/Instance Buffers)](6501-buffer-based-instancing-ssbo-instance-buffers.md) by managing instance data in large contiguous regions rather than per-instance attribute arrays [G].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of shape definitions (vertex lists), texture atlas images, world chunk data (block IDs), camera matrices, and frustum planes [S1, unofficial].
- **Outputs:** Rasterized voxel geometry on the screen [S1, unofficial].

**Data Structures:**
1. **ShapeInstance:** Stores per-instance metadata [S1, unofficial]. Fields include `texture` (index), `tint` (color), `shape` (shape ID), and `rotation` [S1, unofficial]. Memory size is fixed per shape type, calculated via `ShapeInstance.MemorySize` [S1, unofficial].
2. **CondensedShapes Buffer:** A flat array of size $N_{shapes} \times V_{max}$, where $N_{shapes}$ is the number of unique shape IDs and $V_{max}$ is the maximum vertex count across all input shapes [S1, unofficial]. Missing vertices are padded with a default `Vertex()` [S1, unofficial].
3. **MegaSSBO (PackedFaceData):** Stores packed face data for all visible faces [S2, unofficial]. Each face is encoded into a `uint32_t` [S2, unofficial].
   - **PackedVertex Layout (32 bits):**
     - Bits 0–4 (5 bits): $x$ coordinate (relative to block) [S2, unofficial].
     - Bits 5–9 (5 bits): $z$ coordinate (relative to block) [S2, unofficial].
     - Bits 10–20 (11 bits): $y$ coordinate (relative to block) [S2, unofficial].
     - Bits 21–23 (3 bits): `faceId` (0–5) [S2, unofficial].
     - Bits 24–29 (6 bits): `texIndex` (texture atlas index) [S2, unofficial].
     - Bits 30–31: Unused/Reserved [S2, unofficial].
4. **DrawIndirectBuffer:** Stores indirect draw commands [S2, unofficial]. Each command contains: `count` = $N_{faces} \times 6$, `instanceCount` = 1, `first` = $Offset_{faces} \times 6$, `baseInstance` = Chunk index [S2, unofficial].
5. **ChunkRenderingData:** Stores metadata for each chunk, including `RegionInstanceIndex` (offset in the SSBO region) [S1, unofficial].

**Parameters:**
- `chunkLength`: Width/height/depth of a single chunk in blocks. Typical value: 33 [S1, unofficial].
- `vramBufferRegionSize`: VRAM batch size in bytes to reserve for SSBO regions. Must be $\ge$ `chunkVolumeSize` and $\le$ `MaxShaderStorageBlockSize` [S1, unofficial].
- `u_AtlasTileSize`: Uniform $(1.0/AtlasWidth, 1.0/AtlasHeight)$ [S2, unofficial].
- **Face Lights:** +X=0.6, -X=0.6, +Y=1.0, -Y=0.3, +Z=0.8, -Z=0.8 [S2, unofficial].

**Steps:**
1. **Initialize Texture Atlas:** Find $MaxX$ and $MaxY$ from all input images [S1, unofficial]. Call `GL.TexImage3D` with `Texture2DArray`, format `Rgba`, dimensions $MaxX \times MaxY \times N_{textures}$ [S1, unofficial]. Set min/mag filters to `Nearest`, wrap to `Repeat` [S1, unofficial]. Upload each image $i$ via `GL.TexSubImage3D` at z-offset $i$ [S1, unofficial].
2. **Condense Shapes:** Find $V_{max} = \max_{s} (|Vertices_s|)$ [S1, unofficial]. Allocate `condensedShapes` of size $N_{shapes} \times V_{max}$ [S1, unofficial]. For each shape $s$ and vertex $v$: If $v < |Vertices_s|$, copy `shapeByShapeID[s].Vertices[v]` [S1, unofficial]. Else, assign default `Vertex()` [S1, unofficial]. Upload to SSBO at binding point 3 [S1, unofficial].
3. **Register Chunks and Build SSBO:** For each chunk, calculate required size: $Size = N_{shapes} \times ShapeInstance.MemorySize$ [S1, unofficial]. If the current region cannot fit the chunk, allocate a new SSBO region [S1, unofficial]. Write shape instances to the SSBO at the current `BytePointer` [S1, unofficial]. Store `ChunkRenderingData` with `RegionInstanceIndex = Index / ShapeInstance.MemorySize` [S1, unofficial]. Advance `BytePointer` by $Size$ [S1, unofficial]. If `vramBufferRegionSize` is not a multiple of `chunkVolumeSize`, waste $Waste = vramBufferRegionSize \pmod{chunkVolumeSize}$ bytes [S1, unofficial].
4. **Render Pass:** Compute view/projection matrices and extract frustum planes [S1, unofficial]. For each region, bind the SSBO [S1, unofficial]. For each chunk: Compute $OffsetPos = Chunk.Position - Camera.Position$ [S1, unofficial]. Cull if `!MatrixPlanes.IsBoxInFrustum(Planes, OffsetPos, OffsetPos + Vector3.One * chunkLength)` [S1, unofficial]. Set `chunkPos` uniform [S1, unofficial]. Call `GL.DrawArraysInstancedBaseInstance(Triangles, 0, V_{max}, chunk.Shapes.Length, chunk.RegionInstanceIndex)` [S1, unofficial].

**Vertex Shader Logic:**
- Unpack face data from SSBO using `gl_VertexID` to determine face and corner index [S2, unofficial].
- Decode chunk position from `gl_BaseInstance`: $ChunkX = (BaseInstance \ \& \ 0xFFFF) - 32768$, $ChunkZ = ((BaseInstance \gg 16) \ \& \ 0xFFFF) - 32768$ [S2, unofficial].
- Compute world position: $WorldPos = ChunkWorldPos + BlockPos + Corner$, where $BlockPos = (bx, by, bz)$ and $Corner$ is from `faceCorners[faceId][cornerIndex]` [S2, unofficial].
- Apply face-specific lighting from `faceLights` array [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Step 1: Texture Atlas Initialization
max_x = max(img.width for img in textures)
max_y = max(img.height for img in textures)
texture_array = create_3d_texture_array(width=max_x, height=max_y, depth=len(textures), format="RGBA")
set_texture_filter(texture_array, "MIN", "NEAREST")
set_texture_filter(texture_array, "MAG", "NEAREST")
set_texture_wrap(texture_array, "S", "REPEAT")
set_texture_wrap(texture_array, "T", "REPEAT")
for i, img in enumerate(textures):
    upload_3d_texture_subimage(texture_array, zoffset=i, data=img.pixels)

# Step 2: Condense Shapes
v_max = max(len(shape.vertices) for shape in shapes)
condensed_vertices = [None] * (len(shapes) * v_max)
for s_idx, shape in enumerate(shapes):
    for v_idx in range(v_max):
        if v_idx < len(shape.vertices):
            condensed_vertices[s_idx * v_max + v_idx] = shape.vertices[v_idx]
        else:
            condensed_vertices[s_idx * v_max + v_idx] = default_vertex()
upload_to_ssbo(condensed_vertices, binding_point=3)

# Step 3: Register Chunks
vram_region_size = VramRegionSize  # Parameter from configuration [S1, unofficial]
ssbo_regions = []
byte_pointer = 0
for chunk in chunks:
    chunk_size = len(chunk.shapes) * ShapeInstance.memory_size
    if byte_pointer + chunk_size > vram_region_size:
        new_region = create_ssbo_buffer(size=vram_region_size)
        ssbo_regions.append(new_region)
        byte_pointer = 0
    write_shapes_to_ssbo(ssbo_regions[-1], byte_pointer, chunk.shapes)
    chunk.region_instance_index = byte_pointer // ShapeInstance.memory_size
    byte_pointer += chunk_size

# Step 4: Render Pass
cam_matrices = compute_view_projection(camera)
frustum_planes = extract_frustum_planes(cam_matrices)
for region in ssbo_regions:
    bind_ssbo(region, binding_point=0)
    for chunk in chunks_in_region(region):
        offset_pos = chunk.position - camera.position
        if not is_box_in_frustum(frustum_planes, offset_pos, offset_pos + Vector3(1, 1, 1) * chunk_length):
            continue
        set_uniform("chunk_pos", chunk.position)
        draw_arrays_instanced_base_instance(
            primitive_type="TRIANGLES",
            first=0,
            count=v_max,
            instance_count=len(chunk.shapes),
            base_instance=chunk.region_instance_index
        )
```

## Subtopics

### [Per-Frame SSBO Reconstruction for Voxel Buckets](16072-per-frame-ssbo-reconstruction-for-voxel-buckets.md)
Per-Frame SSBO Reconstruction is a GPU-driven voxel rendering architecture that abandons incremental instance management in favor of completely discarding and recreating Shader Storage Buffer Objects (SSBOs) every frame for each non-empty render bucket. It differs from its parent, the [Instanced Voxel Renderer](4102-instanced-voxel-renderer.md), by rejecting persistent buffers, double buffering, swap-and-pop optimizations, and partial uploads, opting instead for a full reconstruction model where instance data is rebuilt from scratch each frame. This approach simplifies synchronization and state management at the cost of higher memory bandwidth and allocation overhead.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, S2, unofficial].
- **Memory Complexity:** Not given in the sources [S1, S2, unofficial].
- **Performance:** Depends heavily on `vramBufferRegionSize` [S1, unofficial]. If too small, frequent reallocations occur [G]. If too large, memory waste occurs if not a multiple of `chunkVolumeSize` [S1, unofficial].
- **Strengths:** Efficient culling at chunk level [S1, unofficial]. Simple vertex shader logic [S2, unofficial]. Reuses condensed vertex data [S1, unofficial].
- **Limitations:** VRAM usage can be high due to large SSBOs [S1, unofficial]. Padding waste if region size is not aligned [S1, unofficial].
- **When to use:** Large voxel worlds with static or semi-static geometry where chunk-level culling is effective [G].
- **When not to use:** Highly dynamic scenes with frequent per-vertex changes where full reconstruction overhead is prohibitive [G].

## Background
Originated from open-source voxel engine implementations [S1, S2, unofficial]. The technique leverages modern OpenGL features (SSBO, Indirect Drawing) to offload geometry generation to the GPU [G]. The specific implementation details (condensed shapes, packed vertices) are derived from community-driven repositories [S1, S2, unofficial].

## Sources
[S1] rarefushion/Cubic-Grid_Voxel_Renderer, https://github.com/rarefushion/Cubic-Grid_Voxel_Renderer, fetched 2026-10-27 (unofficial)
[S2] adrienlabayle/VoxelEngine, https://github.com/adrienlabayle/VoxelEngine, fetched 2026-10-27 (unofficial)
