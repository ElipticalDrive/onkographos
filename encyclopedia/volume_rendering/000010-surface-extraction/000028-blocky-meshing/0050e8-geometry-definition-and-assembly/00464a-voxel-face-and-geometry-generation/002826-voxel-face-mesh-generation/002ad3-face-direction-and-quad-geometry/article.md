# Face Direction and Quad Geometry

Also called: FaceDir, Index Generation, Quad Position Generation, UV Generation, OrientedBlockFace, Standard Vertex Buffer Rendering (Pipeline B/C)

## Overview
This method defines the geometric primitives for the six axis-aligned faces of a voxel cube, generating the vertex positions, indices, normals, and UV coordinates required to render an exposed voxel face as a single quad [S1, unofficial][S3]. It solves the problem of translating discrete voxel grid coordinates and face orientations into continuous 3D mesh data suitable for standard graphics pipelines [S2, unofficial][S3]. It differs from [Block Face Mesh Generation](10913-block-face-mesh-generation.md) by focusing on the low-level geometric assembly of individual quads rather than higher-level block-type optimizations, and from [Voxel Face Mesh Generation](4212-voxel-face-mesh-generation.md) by explicitly handling the orientation logic (winding, axis permutation) for each of the six face directions [S3].

## How it works
**Inputs:**
- `face_direction`: The orientation of the face (XNeg, XPos, YNeg, YPos, ZNeg, ZPos) [S1, unofficial].
- `voxel`: The minimum-corner voxel coordinates `[u32; 3]` in padded chunk coordinates [S1, unofficial].
- `width`, `height`: The dimensions of the quad in voxel units [S1, unofficial].
- `voxel_size`: The physical size of a single voxel (typically 1.0) [S3].
- `chunk_world_pos`: The world-space offset of the chunk [S2, unofficial].
- `u_flip_face`: The axis along which U is flipped for positive faces [S3].
- `flip_v`: Boolean indicating if the V axis is flipped (required if UV origin is top-left) [S3].

**Outputs:**
- `vertices`: Array of 4 vertices, each containing position `[f32; 3]`, UV `[f32; 2]`, and normal `[f32; 3]` [S2, unofficial][S3].
- `indices`: Array of 6 indices forming two triangles [S3].

**Data Structures:**
- `FaceDir`: An enum with `#[repr(u8)]` mapping `XNeg=0`, `XPos=1`, `YNeg=2`, `YPos=3`, `ZNeg=4`, `ZPos=5` [S1, unofficial].
- `Quad`: Struct containing `voxel: [u32; 3]`, `width: u32`, `height: u32` [S1, unofficial].
- `OrientedBlockFace`: Metadata struct constructed via `new(n_sign: i32, permutation: AxisPermutation)` or `canonical(normal: SignedAxis)` [S3].

**Steps:**

1. **Normal Calculation**: Determine the integer normal vector for the face direction [S1, unofficial]:
   - XNeg: `[-1, 0, 0]`
   - XPos: `[1, 0, 0]`
   - YNeg: `[0, -1, 0]`
   - YPos: `[0, 1, 0]`
   - ZNeg: `[0, 0, -1]`
   - ZPos: `[0, 0, 1]`

2. **Axis Identification**: Determine the axes for the UV mapping based on the face normal [S1, unofficial]:
   - `normal_axis()`: Returns 0 for X faces, 1 for Y faces, 2 for Z faces.
   - `u_axis()`: Returns 2 (Z) for X faces, 2 (Z) for Y faces, 0 (X) for Z faces.
   - `v_axis()`: Returns 1 (Y) for X faces, 0 (X) for Y faces, 1 (Y) for Z faces.

3. **Quad Position Generation**: Calculate the world-space positions of the four vertices [S1, unofficial][S3]:
   - Determine the origin. If the face is positive (`is_positive()`), add 1.0 to the normal axis coordinate of the voxel minimum [S1, unofficial].
   - Vertices in order 0 (min_u_min_v), 1 (max_u_min_v), 2 (min_u_max_v), 3 (max_u_max_v) are: `v0 = origin`, `v1 = origin + width * unit(u_axis)`, `v2 = origin + height * unit(v_axis)`, `v3 = origin + width * unit(u_axis) + height * unit(v_axis)` [S1, unofficial].
   - Add `chunk_world_pos` to all vertices to convert to world space [S2, unofficial].

4. **Index Generation**: Generate indices for two triangles [S1, unofficial][S3]:
   - Let `base` be the starting vertex index [S3].
   - If the face is XNeg, YPos, or ZPos, use Counter-Clockwise (CCW) winding: `[base, base+1, base+2, base+1, base+3, base+2]` [S1, unofficial][S3].
   - Otherwise (XPos, YNeg, ZNeg), use Clockwise (CW) winding: `[base, base+2, base+1, base+1, base+2, base+3]` [S1, unofficial][S3].
   - Front faces are wound CCW, back faces CW [S3]. (Note: One source defines the second triangle as `[base+2, base+3, base]` instead, which is topologically equivalent but splits the quad differently [S2, unofficial].)
   - Winding order is critical for backface culling [S3].

5. **UV Generation**: Calculate texture coordinates [S1, unofficial][S3]:
   - Base UVs for corners 0, 1, 2, 3 are `(0,0)`, `(1,0)`, `(0,1)`, `(1,1)` [S2, unofficial].
   - Positive faces flip U (`flip_u = true`) [S1, unofficial].
   - If `flip_v` is true, V is flipped [S1, unofficial].
   - Resulting UVs correspond to vertex order: min_u_min_v, max_u_min_v, min_u_max_v, max_u_max_v [S1, unofficial].

6. **Normal Assignment**: Assign the face normal to all four vertices [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_face_quad(face_dir, voxel, width, height, voxel_size, chunk_world_pos, u_flip_face, flip_v):
    # Step 1: Normal Calculation
    normals = {
        'XNeg': [-1, 0, 0], 'XPos': [1, 0, 0],
        'YNeg': [0, -1, 0], 'YPos': [0, 1, 0],
        'ZNeg': [0, 0, -1], 'ZPos': [0, 0, 1]
    }
    normal = normals[face_dir]
    
    # Step 2: Axis Identification
    # 0=X, 1=Y, 2=Z
    if face_dir in ['XNeg', 'XPos']:
        normal_axis = 0
        u_axis = 2 # Z
        v_axis = 1 # Y
    elif face_dir in ['YNeg', 'YPos']:
        normal_axis = 1
        u_axis = 2 # Z
        v_axis = 0 # X
    else: # Z faces
        normal_axis = 2
        u_axis = 0 # X
        v_axis = 1 # Y
        
    # Step 3: Quad Position Generation
    origin_voxel = list(voxel)
    is_positive = face_dir in ['XPos', 'YPos', 'ZPos']
    if is_positive:
        origin_voxel[normal_axis] += 1
        
    origin_world = [
        origin_voxel[0] * voxel_size + chunk_world_pos[0],
        origin_voxel[1] * voxel_size + chunk_world_pos[1],
        origin_voxel[2] * voxel_size + chunk_world_pos[2]
    ]
    
    u_offset = [0.0, 0.0, 0.0]
    u_offset[u_axis] = width * voxel_size
    v_offset = [0.0, 0.0, 0.0]
    v_offset[v_axis] = height * voxel_size
    
    # Vertices: 0=min_u_min_v, 1=max_u_min_v, 2=min_u_max_v, 3=max_u_max_v
    v0 = list(origin_world)
    v1 = [v0[i] + u_offset[i] for i in range(3)]
    v2 = [v0[i] + v_offset[i] for i in range(3)]
    v3 = [v0[i] + u_offset[i] + v_offset[i] for i in range(3)]
    
    positions = [v0, v1, v2, v3]
    
    # Step 4: Index Generation
    base = 0
    if face_dir in ['XNeg', 'YPos', 'ZPos']:
        # CCW
        indices = [base, base+1, base+2, base+1, base+3, base+2]
    else:
        # CW
        indices = [base, base+2, base+1, base+1, base+2, base+3]
        
    # Step 5: UV Generation
    # Base UVs for 0,1,2,3: (0,0), (1,0), (0,1), (1,1)
    uvs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    
    # Flip U if positive face
    if is_positive:
        uvs[0][0] = 1.0; uvs[1][0] = 0.0
        uvs[2][0] = 1.0; uvs[3][0] = 0.0
        
    # Flip V if requested
    if flip_v:
        uvs[0][1] = 1.0; uvs[1][1] = 1.0
        uvs[2][1] = 0.0; uvs[3][1] = 0.0
        
    # Step 6: Assemble Vertices
    vertices = []
    for i in range(4):
        vertices.append({'position': positions[i], 'uv': uvs[i], 'normal': normal})
        
    return vertices, indices
```

**Parameters:**
- `voxel_size`: Typically 1.0 [S3].
- `u_flip_face`: Depends on the texture coordinate configuration (e.g., `RIGHT_HANDED_Y_UP_CONFIG`) [S1, unofficial][S3].

**Edge Cases and Pitfalls:**
- If UV coordinates have (0,0) at the top-left, `flip_v` must be true [S3].
- The standard `tex_coords` method assumes a single tile texture with wrapping coordinates [S3]. It does not support texture atlases directly; custom coordinates must be calculated for atlases [S3].
- Winding order is critical for backface culling. The conventions are chosen to match `block-mesh-rs`'s `RIGHT_HANDED_Y_UP_CONFIG` [S1, unofficial].

## Subtopics

### [Static Index Buffer Generation](6255-static-index-buffer-generation.md)
Pre-generates triangle index buffers for all LOD levels, shifting computation to initialization to eliminate CPU-GPU sync overhead during rendering.

### [Voxel Face Normal and Offset Mapping](6771-voxel-face-normal-and-offset-mapping.md)
Maps discrete face identifiers to continuous 3D geometric properties (normals and offsets) for neighbor access and shading.

### [DCx Face Generation Priority Rules](9329-dcx-face-generation-priority-rules.md)
Directional constraints for Dual Contouring over Expanded Cubes to prevent duplicate face generation in overlapping expanded cubes.

## Operating characteristics
- **Time Complexity**: Not given in the sources [G].
- **Memory Complexity**: Not given in the sources [G].
- **Performance**: Not given in the sources.
- **Strengths**: Simple, deterministic, and matches standard graphics pipeline expectations for winding and UVs [S1, unofficial][S3].
- **Limitations**: Does not support texture atlases natively; requires custom UV calculation for atlases [S3].

## Background
The method originates from voxel rendering implementations such as `block-mesh-rs` and `infinigen`, where efficient mesh generation is critical for real-time performance [S1, unofficial][S3]. The specific winding and axis conventions are designed to ensure consistency with right-handed, Y-up coordinate systems [S1, unofficial].

## Sources
[S1] jameshiew/infinigen, https://github.com/jameshiew/infinigen, fetched 2026-10-27 (unofficial)
[S2] adrienlabayle/VoxelEngine, https://github.com/adrienlabayle/VoxelEngine, fetched 2026-10-27 (unofficial)
[S3] OrientedBlockFace struct block_mesh::OrientedBlockFace, https://docs.rs/block-mesh/latest/block_mesh/struct.OrientedBlockFace.html, fetched 2026-10-27
