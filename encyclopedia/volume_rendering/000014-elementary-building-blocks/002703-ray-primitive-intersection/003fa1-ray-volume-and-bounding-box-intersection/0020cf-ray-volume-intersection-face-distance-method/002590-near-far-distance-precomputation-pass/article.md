# Near/Far Distance Precomputation Pass

Also called: Voxel Brick Distance Pass, tNear-tFar Rendering

## Overview
The Near/Far Distance Precomputation Pass renders voxel bricks to a render target to compute the entry ($t_{Near}$) and exit ($t_{Far}$) distances of viewing rays intersecting the volume for each pixel [S1, unofficial]. This pass prepares the depth bounds for the subsequent raymarching pass, allowing the main rendering pass to skip empty space and focus computation only on occupied regions [S1, unofficial]. It differs from [Homogeneous Volume Intersection](3260-homogeneous-volume-intersection.md) by explicitly rasterizing the volume geometry to derive depth bounds rather than analytically solving for intersections with a homogeneous bounding box [G].

## How it works
**Inputs:**
- A flag volume texture (`m_pFlagVolumeSRV`) indicating which bricks are active [S1, unofficial].
- Camera matrices (`cb_mView`, `cb_mViewProj`) and view position (`cb_f4ViewPos`) [S1, unofficial].
- Volume parameters: `VOXEL_NUM_X/Y/Z`, `VOXEL_BRICK_RATIO`, `VOXEL_SIZE`, `g_cf3VoxelReso`, `g_cf3HalfBrickSize` [S1, unofficial].
- A render target view (`m_pFarNearRTV`) for output [S1, unofficial].

**Outputs:**
- A render target where each pixel stores $t_{Near}$ in the RGB channels and $t_{Far}$ in the Alpha channel [S1, unofficial].

**Data Structures:**
- **Render Target (`m_pFarNearRTV`):** Format not given in the sources.
- **Vertex Buffer (`m_pPassVB`):** Contains point primitives with stride `sizeof(short)` [S1, unofficial]. The content acts as a dummy list of primitive indices, as the actual geometry is generated in the Geometry Shader [S1, unofficial].
- **Flag Volume (`tex_FlagVolume`):** A 3D texture where active bricks are marked with `1` and inactive with `0` [S1, unofficial].

**Numbered Steps:**
1. **Clear Render Target:** Clear `m_pFarNearRTV` with `{50.0f, 50.0f, 50.0f, -10.0f}` [S1, unofficial]. This sets an initial background value where RGB equals 50 and Alpha equals -10 [S1, unofficial].
2. **Set Topology:** Set primitive topology to `D3D11_PRIMITIVE_TOPOLOGY_POINTLIST` [S1, unofficial].
3. **Bind Resources:** Bind input layout `m_pOutVL`, vertex buffer `m_pPassVB` (stride `sizeof(short)`), vertex shader `m_pPassVS`, geometry shader `m_pActiveCellAndSOGS`, and pixel shader `m_pFarNearPS` [S1, unofficial].
4. **Bind Shaders:** Bind GS constant buffer `m_pCBperFrame` and GS shader resource `m_pFlagVolumeSRV` [S1, unofficial].
5. **Set States:** Set rasterizer state `m_pBackFaceRS` and blend state `m_pBlendState` [S1, unofficial].
6. **Draw:** Issue a draw call for `VOXEL_NUM_X * VOXEL_NUM_Y * VOXEL_Z / VOXEL_BRICK_RATIO^3` primitives [S1, unofficial].
7. **Restore:** Restore previous blend state [S1, unofficial].

**Blend State Configuration (`m_pBlendState`):**
- `BlendEnable = true`
- **RGB Channels ($t_{Near}$):** `SrcBlend=D3D11_BLEND_ONE`, `DestBlend=D3D11_BLEND_ONE`, `BlendOp=D3D11_BLEND_OP_MIN` [S1, unofficial]. Result: $t_{Near} = \min(t_{Near}, \text{new\_value})$ [S1, unofficial].
- **Alpha Channel ($t_{Far}$):** `SrcBlendAlpha=D3D11_BLEND_ONE`, `DestBlendAlpha=D3D11_BLEND_ONE`, `BlendOpAlpha=D3D11_BLEND_OP_MAX` [S1, unofficial]. Result: $t_{Far} = \max(t_{Far}, \text{new\_value})$ [S1, unofficial].
- `RenderTargetWriteMask=D3D11_COLOR_WRITE_ENABLE_ALL` [S1, unofficial].

**Pseudocode (Geometry Shader Logic):**
The Geometry Shader iterates over active bricks, generates a cube for each, transforms it to clip space, and outputs it [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def geometry_shader(prim_id, flag_volume, bricks_per_x, bricks_per_y, bricks_per_z,
                    voxel_size, brick_ratio, voxel_reso, half_brick_size, view_proj_matrix):
    # Decode 3D brick index from flat primitive ID
    stride_yx = bricks_per_x * bricks_per_y
    idx_z = prim_id // stride_yx
    idx_y = (prim_id // bricks_per_x) % bricks_per_y
    idx_x = prim_id % bricks_per_x

    # Check if the current cell is active, discard if inactive
    if flag_volume[idx_z, idx_y, idx_x] != 1:
        return

    # Adjust Y coordinate (source flips Y)
    idx_y = bricks_per_y - 1 - idx_y

    # Calculate the offset vector to move (0,0,0,1) to current cell center
    center_offset = (
        (idx_x, idx_y, idx_z) -
        (voxel_reso[0] * 0.5 / brick_ratio, voxel_reso[1] * 0.5 / brick_ratio, voxel_reso[2] * 0.5 / brick_ratio) +
        (0.5, 0.5, 0.5)
    ) * voxel_size * brick_ratio

    # Get half cell size to expand the cell center point to full cell cube geometry
    half_size = (half_brick_size[0], half_brick_size[1], half_brick_size[2])

    # Define cube vertices in local space (-1 to 1)
    verts = [
        (-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1),
        (-1, -1, 1),  (-1, 1, 1),  (1, 1, 1),  (1, -1, 1)
    ]

    # Output front face vertices as a line strip
    for i in range(4):
        v = (verts[i][0] * half_size[0], verts[i][1] * half_size[1], verts[i][2] * half_size[2])
        pos = (v[0] + center_offset[0], v[1] + center_offset[1], v[2] + center_offset[2], 1.0)
        proj_pos = mul(pos, view_proj_matrix)
        line_stream.append(pos)
    line_stream.append(None)  # restart_strip marker

    # Output back face vertices as a line strip
    for i in range(4, 8):
        v = (verts[i][0] * half_size[0], verts[i][1] * half_size[1], verts[i][2] * half_size[2])
        pos = (v[0] + center_offset[0], v[1] + center_offset[1], v[2] + center_offset[2], 1.0)
        proj_pos = mul(pos, view_proj_matrix)
        line_stream.append(pos)
    line_stream.append(None)  # restart_strip marker

def mul(v, m):
    return (
        m[0][0]*v[0] + m[1][0]*v[1] + m[2][0]*v[2] + m[3][0]*v[3],
        m[0][1]*v[0] + m[1][1]*v[1] + m[2][1]*v[2] + m[3][1]*v[3],
        m[0][2]*v[0] + m[1][2]*v[1] + m[2][2]*v[2] + m[3][2]*v[3],
        m[0][3]*v[0] + m[1][3]*v[1] + m[2][3]*v[2] + m[3][3]*v[3]
    )

# Pixel Shader (m_pFarNearPS)
# Calculates depth for the projected cube faces.
# Exact PS code is not provided in the sources; standard view-space depth conversion is used [G].
def pixel_shader(proj_pos):
    # Convert clip space position to view space depth
    z_clip = proj_pos[2] / proj_pos[3]
    # Convert to linear view space depth (standard D3D11 mapping)
    linear_depth = -(z_clip * 2.0 - 1.0)
    return (linear_depth, linear_depth, linear_depth, linear_depth)
```

**Edge Cases and Pitfalls:**
- **Topology vs Emission:** The input topology is `POINTLIST`, but the Geometry Shader emits line strips [S1, unofficial]. Back-face culling via `m_pBackFaceRS` does not apply to points or lines [S1, unofficial].
- **Y-Axis Flip:** The source explicitly flips the Y brick index (`bricks_per_y - 1 - idx_y`) to match the coordinate system [S1, unofficial].
- **Clear Value Range:** The clear color `{50.0f, 50.0f, 50.0f, -10.0f}` must lie outside the expected range of valid scene depths to ensure correct MIN/MAX accumulation [S1, unofficial].
- **Empty Bricks:** Inactive bricks (flag != 1) are discarded early in the GS, preventing unnecessary rendering and blending operations [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Performance depends on the number of active bricks, as only active bricks are drawn [S1, unofficial].
- **Strengths:** Efficiently culls empty space using standard rasterization hardware [S1, unofficial].
- **Limitations:** Requires a second raymarching pass; accuracy depends on the rasterization of the cube geometry [S1, unofficial].

## Background
Origin: Part of the Dynamic Volume Raycasting implementation [S1, unofficial]. History: The technique leverages the GPU's rasterization pipeline to compute depth bounds, avoiding the need for complex CPU-side bounding volume hierarchy traversal or analytical intersection tests for every ray [S1, unofficial]. Usage: It is used in real-time volume rendering applications where efficient culling of empty space is critical for performance [S1, unofficial].

## Sources
[S1] pengliu916/DynamicVolumeRayCasting, https://github.com/pengliu916/DynamicVolumeRayCasting, fetched 2026-10-26 (unofficial)
