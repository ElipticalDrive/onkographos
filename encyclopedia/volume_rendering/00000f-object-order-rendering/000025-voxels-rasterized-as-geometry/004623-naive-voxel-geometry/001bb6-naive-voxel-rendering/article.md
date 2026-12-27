# Naive Voxel Rendering

Also called: Cube based approach, Naive Per-Voxel Rendering, Per-voxel draw call, Voxel Cuboid Rendering

## Overview
Naive Voxel Rendering is a brute-force object-order technique that represents every active voxel in a volume as an individual geometric primitive (typically a cube) and submits it to the graphics pipeline for rasterization [S1, unofficial][S2, unofficial][S4, unofficial][S5, unofficial][S9, unofficial][S10]. It solves the problem of visualizing scalar field data by directly rasterizing discrete grid elements as screen-space polygons [S2, unofficial][S9, unofficial]. Unlike [Chunk-based Voxel Rendering Pipeline](14105-chunk-based-voxel-rendering-pipeline.md) which merges adjacent faces to reduce draw calls, or [Front-to-Back Object-Order Projection](11222-front-to-back-object-order-projection.md) which sorts voxels for alpha blending, this method renders every filled voxel individually, often resulting in one draw call per voxel [S4, unofficial][S8, unofficial].

## How it works
**Inputs:** A 3D grid of voxel data (scalar values, colors, or boolean occupancy) and camera parameters (projection and view matrices) [G].
**Outputs:** Rasterized pixels on the screen [G].

**Data Structures:**
- **Voxel Grid:** A 3D array `data[x][y][z]` where each element represents the presence and properties (color, normal) of a voxel at integer coordinates [S4, unofficial][S6, unofficial][S9, unofficial].
- **Cube Geometry:** A cube is defined by 8 vertices and 12 triangles (6 faces × 2 triangles) [S6, unofficial]. Vertices are stored in a `std::vector<GLfloat>` in interleaved triangle-strip-like order for 6 faces, with 6 vertices per face [S6, unofficial]. Normals are stored in a separate `std::vector<GLfloat>` with 108 entries (3 floats per vertex × 36 vertices) [S6, unofficial].

**Steps:**
1. **Initialize:** Load voxel data into CPU memory or upload to GPU texture/buffer [S7, unofficial][S9, unofficial].
2. **Iterate:** Loop through voxel coordinates $(x, y, z)$ within the defined bounds [S8, unofficial]. For a full 3D volume, bounds are typically $x \in [-x_{max}/2, x_{max}/2)$, $y \in [-y_{max}/2, y_{max}/2)$, $z \in [-z_{max}/2, z_{max}/2)$ [S8, unofficial]. For 2D planes, loops may iterate only $x$ and $z$ with a fixed $y$ [S5, unofficial].
3. **Check Activity:** Determine if the voxel at $(x, y, z)$ is active (e.g., `data[x][y][z] == 1` or `> 0`) [S4, unofficial][S7, unofficial]. If inactive, skip rendering [S7, unofficial].
4. **Culling (Optional):** Perform back-face culling [S3, unofficial]. If `cullInvisibleFaces` is enabled, calculate the dot product between the vector from the voxel position to the camera (origin in view space) and the view-space normal; if the result is $< 0$, the face is back-facing and the function returns [S3, unofficial]. Frustum culling may also check if the voxel's Y coordinate exceeds the frustum border [S3, unofficial]. Naive implementations often skip adjacency culling (hiding faces between two active voxels) [S6, unofficial][S8, unofficial].
5. **Transform:** Calculate the vertex position components in world space: $P_x = x \cdot VoxelSize - VoxelHalfSize$, $P_y = y \cdot VoxelSize - VoxelHalfSize$, $P_z = z \cdot VoxelSize \pm VoxelHalfSize$, where $VoxelSize = 1.0f$ and $VoxelHalfSize = 0.5f$ [S6, unofficial]. The sign of $VoxelHalfSize$ for Z depends on the face (front/back) [S6, unofficial]. Transform the normal to view space by multiplying it with the Model-View matrix (MV), treating it as a vector ($w=0$) [S3, unofficial]. Calculate the bottom-left corner position in view space by adding half the voxel offset to the voxel position, then set `gl_Position` using the Projection matrix (P) and emit the vertex with texture coordinates $(0, 0)$ [S3, unofficial]. Repeat for other corners with appropriate offsets ($x=0.5, y=-0.5$ for bottom-right; $x=-0.5, y=0.5$ for top-left; $x=0.5, y=0.5$ for top-right) and texture coordinates $(1, 0)$, $(0, 1)$, $(1, 1)$ respectively [S3, unofficial].
6. **Render:** Issue a draw call for the voxel [S8, unofficial]. For each active voxel, set the model matrix and call `glDrawArrays` or `glDrawElements` for the cube geometry [S4, unofficial][S8, unofficial]. Call `EndPrimitive` to finalize the geometry primitive [S3, unofficial].

**Parameters:**
- `VoxelSize`: The physical size of a voxel in world units. Default value is $1.0f$ [S6, unofficial].
- `CHUNK_SIZE`: The width and depth dimension of the voxel chunk. In examples, this is $128$ [S4, unofficial].
- `CHUNK_HEIGHT`: The height dimension of the voxel chunk. In examples, this is $32$ [S4, unofficial].
- `Cube size`: The size of the cube is usually predetermined [S10].

**Pitfalls:**
- Using very small voxels results in very small triangles, which consume significant GPU resources [S2, unofficial].
- Performance suffers greatly when increasing platform size because it uploads and draws $36 \times \text{voxel\_count}$ vertices every frame if not using instancing or static meshes [S5, unofficial].
- The engine does not cull faces hidden by other voxels [S6, unofficial]. Every voxel generates 36 vertices regardless of adjacency, leading to high draw call or vertex buffer overhead [S6, unofficial].
- High CPU overhead from repeated matrix uploads and draw calls causes frame times to scale linearly with voxel count [S8, unofficial].
- Extremely slow and memory intensive; can crash the kernel or cause swapping issues with large datasets [S9, unofficial].
- Displaying larger models (millions of cubes) causes serious problems to the GPU due to the high number of polygons [S10].
- Shadow mapping requires multiple passes; point lights require cubemaps (6 depth textures) [S10]. Shadow volume construction is problematic with large datasets [S10].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_naive_voxels(voxel_grid, voxel_size, chunk_size, chunk_height, projection_matrix, view_matrix):
    voxel_half_size = voxel_size / 2.0
    # Iterate over 3D grid bounds [S4, S8, unofficial]
    for z in range(-chunk_size // 2, chunk_size // 2):
        for y in range(-chunk_height // 2, chunk_height // 2):
            for x in range(-chunk_size // 2, chunk_size // 2):
                if voxel_grid[x, y, z] == 0:
                    continue

                base_x = x * voxel_size
                base_y = y * voxel_size
                base_z = z * voxel_size

                # Generate vertices for all 6 faces [S6, unofficial]
                # Each face has 6 vertices (2 triangles)
                faces = [
                    {"axis": "z", "offset": voxel_half_size, "verts": [(-1,-1), (-1,1), (1,1), (-1,-1), (1,-1), (1,1)]},
                    {"axis": "z", "offset": -voxel_half_size, "verts": [(1,-1), (-1,-1), (-1,1), (1,-1), (-1,1), (1,1)]},
                    {"axis": "y", "offset": voxel_half_size, "verts": [(-1,1), (1,1), (1,-1), (-1,1), (1,-1), (-1,-1)]},
                    {"axis": "y", "offset": -voxel_half_size, "verts": [(-1,-1), (1,-1), (1,1), (-1,-1), (1,1), (-1,1)]},
                    {"axis": "x", "offset": voxel_half_size, "verts": [(1,-1), (1,1), (1,1), (1,-1), (1,1), (1,1)]},
                    {"axis": "x", "offset": -voxel_half_size, "verts": [(-1,-1), (-1,1), (-1,1), (-1,-1), (-1,1), (-1,1)]}
                ]

                for face in faces:
                    for dx, dy in face["verts"]:
                        if face["axis"] == "z":
                            wx, wy, wz = base_x + dx * voxel_half_size, base_y + dy * voxel_half_size, base_z + face["offset"]
                        elif face["axis"] == "y":
                            wx, wy, wz = base_x + dx * voxel_half_size, base_y + face["offset"], base_z + dy * voxel_half_size
                        else:
                            wx, wy, wz = base_x + face["offset"], base_y + dy * voxel_half_size, base_z + dx * voxel_half_size

                        # Transform to clip space [S3, unofficial]
                        view_pos = view_matrix * vec4(wx, wy, wz, 1.0)
                        clip_pos = projection_matrix * view_pos
                        # Rasterization pipeline processes vertices [G]
```

## Subtopics

### [Per-voxel Projection (Object-order)](1816-per-voxel-projection-object-order.md)
Projects individual voxels to 2D, prioritizing value-sorted traversal for MIP rather than geometric depth sorting. Choose when rendering specific volume properties like MIP without expensive GPU blending cycles.

### Quantized Voxel Projection
Uses precomputed lookup tables for acceleration, unlike the naive approach which relies on direct data structure iteration. Choose when memory allows precomputation and traversal speed is critical.

## Operating characteristics
**Time Complexity:** $O(N)$ where $N$ is the number of voxels [S8, unofficial]. The number of draw calls scales linearly with the number of active voxels if using per-voxel draw calls [S8, unofficial].
**Memory Complexity:** $O(N)$ for storing voxel data and geometry buffers [S9, unofficial].
**Performance:**
- Extremely slow for large datasets [S9, unofficial]. Rendering a 32x32x32 grid can take ~50ms per frame due to CPU overhead from repeated matrix uploads and draw calls [S8, unofficial].
- A 128x32x32 chunk rendered with per-face draw calls generates 786,432 draw calls [S4, unofficial].
- Performance suffers greatly when increasing platform size because it uploads and draws $36 \times \text{voxel\_count}$ vertices every frame if not using instancing or static meshes [S5, unofficial].
- Can crash the kernel or cause swapping issues with large datasets due to memory intensity [S9, unofficial].
**Strengths:**
- Simple to implement [S2, unofficial].
- Easy to understand and produces cubic, retro-style visuals [S10].
**Limitations:**
- High GPU overhead due to small triangles and high polygon counts [S2, unofficial][S10].
- Lighting and visual effects are harder to implement compared to other methods [S2, unofficial].
- Shadow mapping requires multiple passes; point lights require cubemaps (6 depth textures) [S10].
- Shadow volume construction is problematic with large datasets [S10].
- Does not cull faces hidden by adjacent voxels by default, leading to unnecessary rendering [S6, unofficial].

## Background
The cube-based approach is one of the simplest methods for visualizing voxel data [S10]. It is popular in games like Minecraft, FEZ, and Stonehearth due to its simplicity and aesthetic [S10]. The method was highlighted in various educational contexts and open-source projects as a starting point for voxel engines [S2, unofficial][S5, unofficial][S6, unofficial]. It is often contrasted with more advanced techniques like Marching Cubes or Raycasting, which offer better performance or visual quality at the cost of complexity [S2, unofficial].

## Sources
[S1] dubiousconst282/VoxelRT, https://github.com/dubiousconst282/VoxelRT, fetched 2026-10-24 (unofficial)
[S2] Voxel Rendering Techniques - Breck Massey, https://breckmassey.com/project?id=voxelRenderingTechniques, fetched 2026-10-25 (unofficial)
[S3] mmalesadev/svo_renderer, https://github.com/mmalesadev/svo_renderer, fetched 2026-10-26 (unofficial)
[S4] OpenGL Meshing Slower Than Not Meshing, https://stackoverflow.com/questions/66466017/opengl-meshing-slower-than-not-meshing, fetched 2026-10-26 (unofficial)
[S5] Make yourself a Voxel Engine THIS weekend, https://daymare.net/blogs/voxel-engine-in-a-weekend/, fetched 2026-10-26 (unofficial)
[S6] JamesRandall/SimpleVoxelEngine, https://github.com/JamesRandall/SimpleVoxelEngine, fetched 2026-10-26 (unofficial)
[S7] jaafersheriff/Cloud-Renderer, https://github.com/jaafersheriff/Cloud-Renderer, fetched 2026-10-27 (unofficial)
[S8] Voxel engine to draw cubes, https://codereview.stackexchange.com/questions/184258, fetched 2026-10-30 (unofficial)
[S9] How to show solid bodies using volumetric rendering?, https://mathematica.stackexchange.com/questions/6247, fetched 2026-10-30 (unofficial)
[S10] Simplified voxel based visualization, https://ojs.uni-miskolc.hu/index.php/psaie/article/view/3824, fetched 2026-10-31
