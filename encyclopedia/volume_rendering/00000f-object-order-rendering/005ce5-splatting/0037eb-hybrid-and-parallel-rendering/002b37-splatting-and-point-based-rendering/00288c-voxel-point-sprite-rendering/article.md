# Voxel Point Sprite Rendering

Also called: Draw Points Pass, GL_POINTS voxel rendering, OpenGL Voxel Splatting, Point-based Voxel Rendering, Rendering with Point Sprites and Kernel Footprints, Voxel Splatting

## Overview
Voxel Point Sprite Rendering is a technique that stores voxels as points (splatting) in a buffer and renders them using point sprites or geometry shaders, allowing mipmapped voxel data to be drawn as points with a specific scale [S4, unofficial]. It visualizes voxels as points with size and color based on solidity [S2, unofficial]. The method reduces vertex traffic by using the `glPoint` primitive with the Point Sprites extension to create automatic quads, reducing vertex traffic from four to one [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid defined by dimensions $width \times height \times depth$ (default 200x50x200 in [S3, unofficial] or 4x4x4 cubes in [S4, unofficial]). Each voxel contains position and color/albedo data [S3, unofficial].
*   **Output:** A rendered image where voxels are drawn as point sprites, with size and LOD determined by camera distance [S4, unofficial].

**Data Structures:**
Two distinct packing layouts are cited in the sources:
1.  **Layout A (Source [S3, unofficial]):** Voxel data is packed into pairs of `uint32_t`.
    *   **Position (`uint32_t`):** Bits 0-10 (11 bits): $x$; Bits 11-20 (10 bits): $y$; Bits 21-31 (11 bits): $z$.
    *   **Albedo (`uint32_t`):** Bits 0-4 (5 bits): $R$; Bits 5-10 (6 bits): $G$; Bits 11-15 (5 bits): $B$.
    *   Stored in a flat `uint32_t` array of size `no_of_vertices * 2` [S3, unofficial].
2.  **Layout B (Source [S4, unofficial]):** Used within `CUBE256::MipMap::voxels` (`std::vector<uint>`).
    *   Single `uint32_t` per voxel: $x$ (8 bits) | $(y \ll 8)$ (8 bits) | $(z \ll 16)$ (8 bits) | $(color \ll 24)$ (8 bits) [S4, unofficial].
    *   The VBO layout for the geometry shader consists of four 4-component attributes (`vertex0` to `vertex3`), each reading 4 unsigned bytes (`GL_UNSIGNED_BYTE`) with normalization (`GL_TRUE`) from a stride of 16 bytes. `vertex0` reads bytes 0-3, `vertex1` reads bytes 4-7, `vertex2` reads bytes 8-11, `vertex3` reads bytes 12-15 [S4, unofficial].

**Parameters:**
*   `voxelSize`: Physical size of a single voxel in world units (e.g., 0.05) [S3, unofficial].
*   `halfScreenSize`: Half of the viewport dimensions, used to scale projected AABB to screen space [S3, unofficial].
*   `cubes_x, cubes_y, cubes_z`: Grid dimensions for the voxel space (default 4, 4, 4) [S4, unofficial].
*   `scale`: Rendering scale of splats, calculated as $0.1 \times (1 \ll \text{mipmap})$ [S4, unofficial].
*   `_Color`: Color for non-solid voxels. Default (1, 0, 0, 1) (red) [S2, unofficial].
*   `_CollisionColor`: Color for solid voxels. Default (0, 1, 0, 1) (green) [S2, unofficial].

**Steps:**
1.  **Initialize Voxel Grid:**
    *   Resize the cubes vector to `cubes_x * cubes_y * cubes_z` (default 64 cubes) [S4, unofficial].
    *   For each voxel index $i$, compute packed position and albedo using bitwise shifts and random color generation [S3, unofficial].
2.  **Set Voxel Position and Mipmap:**
    *   Shift $x, y, z$ by mipmap level: $x \ll= \text{mipmap}$ [S4, unofficial].
    *   Calculate cube ID: $\text{cubeID} = (x \gg 8) + (y \gg 8) \times \text{cubes\_x} + (z \gg 8) \times \text{cubes\_x} \times \text{cubes\_y}$ [S4, unofficial].
    *   Store local voxel $(x \& 255, y \& 255, z \& 255)$ in the corresponding cube's mipmap [S4, unofficial].
    *   Boundary check: If $x, y,$ or $z$ exceed 255, discard the voxel [S4, unofficial].
3.  **Calculate Mipmap Level:**
    *   Determine mipmap based on camera distance:
        $$ \text{mipmap} = \sqrt{\sqrt{\|\text{screen.pos} + (\text{pos} + \text{vec3}(0.5, 0.5, 0.5) + \text{add}) \times 16\|}} - 1 $$
    *   Clamp mipmap to $\ge 0$ [S4, unofficial].
4.  **Generate VBOs:**
    *   For each mipmap with voxels, create a `GL_ARRAY_BUFFER`, bind it, and upload voxel data with `GL_STATIC_DRAW_ARB` [S4, unofficial].
    *   Bind to a VAO using `glVertexAttribIPointer(0, 2, GL_INT, 2 * sizeof(uint32_t), 0)` for Layout A [S3, unofficial].
5.  **Vertex Shader Processing:**
    *   Unpack voxel coordinates from the packed position `uint32_t` using bitmasks:
        $$ u_x = \text{data.x} \& \text{uint}(2047) $$
        $$ u_y = (\text{data.x} \& \text{uint}(2095104)) \gg \text{uint}(11) $$
        $$ u_z = (\text{data.x} \& (\text{uint}(2047) \ll \text{uint}(21))) \gg \text{uint}(21) $$
    *   Convert to world space by multiplying by 0.1 [S3, unofficial].
    *   Transform position to clip space: $\text{o.position} = \text{UnityWorldToClipPos}(\text{float4}(\text{pos.xyz}, 1.0))$ [S2, unofficial].
6.  **Stochastic Culling:**
    *   Apply stochastic culling for distant/small voxels to maintain performance [S3, unofficial].
    *   Calculate projected area: $\text{stochasticCoverage} = \text{point\_size} \times \text{point\_size}$ [S3, unofficial].
    *   If $\text{stochasticCoverage} < 0.8$, discard vertex with probability proportional to size:
        ```glsl
        if ((stochasticCoverage < 0.8) && ((gl_VertexID & 0xffff) > stochasticCoverage * (0xffff / 0.8))) {
            position = vec4(-1, -1, -1, -1);
            point_size = 0.0;
        }
        ```
    *   Discard voxels behind the camera ($\text{position.z} \le 0.0$) by setting `position = vec4(-1,-1,-1,-1)` and `point_size = 0.0` [S3, unofficial].
7.  **Sphere Radius and Quadric Projection:**
    *   Approximate sphere radius: $\text{sphereRadius} = \text{voxelSize} \times 1.732051$ (where $1.732051 \approx \sqrt{3}$) [S3, unofficial].
    *   Calculate quadric projection coefficients:
        $$ \text{eqCoefs} = \frac{\text{vec4}(\text{dot}(\text{matD}[0], \text{matT}[2]), \text{dot}(\text{matD}[1], \text{matT}[2]), \text{dot}(\text{matD}[0], \text{matT}[0]), \text{dot}(\text{matD}[1], \text{matT}[1]))}{\text{dot}(\text{matD}[2], \text{matT}[2])} $$
        where $\text{matT}$ and $\text{matD}$ are derived from the model-view-projection matrix scaled by $\text{sphereRadius}$ [S3, unofficial].
8.  **Draw:**
    *   Enable `GL_PROGRAM_POINT_SIZE` [S3, unofficial].
    *   Draw with `glDrawArrays(GL_POINTS, 0, no_of_vertices)` [S3, unofficial].
    *   For Layout B: Bind shader, set projection matrix uniform, enable 4 vertex attributes pointing to VBO with stride 16, set `block_pos` and `scale` uniforms, draw `GL_POINTS` with count `voxels.size()/4`, then disable attributes and unbind buffer [S4, unofficial].
    *   For Point Sprites, compute correct texture coordinates in a vertex shader to index into the sub-texture containing the corresponding footprint, as texture coordinates are otherwise computed automatically [S1, unofficial].
    *   Instead of storing one footprint and modulating it with a slab coefficient, this method computes all different kernel footprints for different slabs and stores them in one 2D texture [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxel_point_sprite_rendering(voxel_grid, camera_pos, screen_size, add_offset=(0, 0, 0)):
    # Parameters
    voxel_size = 0.05
    half_screen_size = screen_size * 0.5
    cubes_x, cubes_y, cubes_z = 4, 4, 4
    num_mipmaps = 8

    # Step 1 & 2: Initialize Grid and Set Voxel Position
    cubes = [None] * (cubes_x * cubes_y * cubes_z)
    for mipmap_level in range(num_mipmaps):
        for cube_id in range(len(cubes)):
            cubes[cube_id] = {"mipmaps": [None] * num_mipmaps}
            cubes[cube_id]["mipmaps"][mipmap_level] = []

            for voxel in voxel_grid:
                x, y, z = voxel.position
                x_shifted = x << mipmap_level
                y_shifted = y << mipmap_level
                z_shifted = z << mipmap_level

                # Boundary check: x, y, z must be within 0-255 for the local cube
                if x_shifted > 255 or y_shifted > 255 or z_shifted > 255:
                    continue

                # Store local voxel
                local_x = x_shifted & 255
                local_y = y_shifted & 255
                local_z = z_shifted & 255
                cubes[cube_id]["mipmaps"][mipmap_level].append((local_x, local_y, local_z, voxel.color))

    # Step 3: Calculate Mipmap Level for each voxel based on camera distance
    def calculate_mipmap(screen_pos, voxel_pos_world):
        # Formula: mipmap = sqrt(sqrt(length)) - 1
        # length = ||screen.pos + (pos + vec3(0.5,0.5,0.5) + add) * 16||
        vec = [screen_pos[i] + (voxel_pos_world[i] + 0.5 + add_offset[i]) * 16 for i in range(3)]
        length = math.sqrt(sum(v * v for v in vec))
        mipmap = math.sqrt(math.sqrt(length)) - 1
        return max(0, int(mipmap))

    # Step 4: Generate VBOs
    vbo_list = []
    for cube in cubes:
        for mipmap_level in range(num_mipmaps):
            voxels = cube["mipmaps"][mipmap_level]
            if not voxels:
                continue

            # Create VBO data (Layout B: 4 attributes of 4 bytes each, stride 16)
            data = []
            for i in range(0, len(voxels), 4):
                for j in range(4):
                    if i + j < len(voxels):
                        vx, vy, vz, vc = voxels[i+j]
                        data.extend([vx, vy, vz, vc])
                    else:
                        data.extend([0, 0, 0, 0])
            vbo_list.append((data, len(voxels) // 4, mipmap_level))

    # Step 5 & 6: Vertex Shader Logic & Stochastic Culling
    def vertex_shader(packed_data, point_size, vertex_id):
        data_x = packed_data[0]
        # Unpack voxel coordinates
        u_x = data_x & 2047
        u_y = (data_x & 2095104) >> 11
        u_z = (data_x & (2047 << 21)) >> 21

        world_pos = (u_x * 0.1, u_y * 0.1, u_z * 0.1)

        # Discard voxels behind the camera (position.z <= 0.0)
        if world_pos[2] <= 0.0:
            return (-1, -1, -1, -1), 0.0

        # Stochastic culling for distant/small voxels
        stochastic_coverage = point_size * point_size
        if stochastic_coverage < 0.8:
            # Discard with probability proportional to size
            if (vertex_id & 0xffff) > stochastic_coverage * (0xffff / 0.8):
                return (-1, -1, -1, -1), 0.0

        return world_pos, point_size

    # Step 7: Sphere Radius and Quadric Projection
    def calculate_quadric_coefs(model_view_proj, sphere_radius):
        matT = [[c * sphere_radius for c in row] for row in model_view_proj]
        # matD derivation not provided in sources; typically involves inverse transpose of projection matrix [G]
        matD = [[1.0 / matT[i][j] for j in range(3)] for i in range(3)]

        eq_coefs = [
            sum(matD[0][k] * matT[k][2] for k in range(3)),
            sum(matD[1][k] * matT[k][2] for k in range(3)),
            sum(matD[0][k] * matT[k][0] for k in range(3)),
            sum(matD[1][k] * matT[k][1] for k in range(3))
        ] / sum(matD[2][k] * matT[k][2] for k in range(3))
        return eq_coefs

    # Step 8: Draw Loop
    for vbo, count, mipmap_level in vbo_list:
        scale = 0.1 * (1 << mipmap_level)
        sphere_radius = voxel_size * 1.732051
        point_size = sphere_radius * scale
        # In a real renderer: bind_shader(), set_uniform("projection_matrix", ...),
        # set_uniform("block_pos", ...), set_uniform("scale", scale),
        # enable_vertex_attributes(stride=16, type=GL_UNSIGNED_BYTE, normalized=True),
        # bind_buffer(vbo), draw_arrays(GL_POINTS, 0, count), disable/unbind
        pass
```

## Subtopics

### [Hybrid Voxel Rendering (Mesh/Splatting)](5766-hybrid-voxel-rendering-mesh-splatting.md)
Hybrid Voxel Rendering is a strategy that combines OpenGL splatting for distant voxels with mesh rendering for nearby voxels to reduce vertex count while maintaining visual quality. It addresses the performance bottleneck of slow fragment shaders in pure splatting methods when rendering voxels close to the camera, a problem inherent to its parent method, [Splatting and Point-based Rendering](4975-splatting-and-point-based-rendering.md).

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels, $O(N)$, where $N$ is the number of active voxels [G]. Stochastic culling reduces the effective $N$ for distant voxels [S3, unofficial].
*   **Memory Complexity:** Linear with respect to the voxel grid size [G]. Packing data into `uint32_t` arrays minimizes memory footprint [S3, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales well with voxel count due to point sprite efficiency. Mipmapping allows distant voxels to be rendered with lower resolution, reducing fragment shader load [S4, unofficial].
*   **Strengths:** Stochastic culling improves performance for distant objects [S3, unofficial]. Reduces vertex traffic by creating automatic quads from `glPoint` primitives [S1, unofficial].
*   **Limitations:** Requires Shader Model 5.0 for point size support [S2, unofficial]. Blending quality varies across scenes [S5, unofficial].
*   **When to use:** Real-time rendering of large voxel datasets where performance is critical and visual quality can be approximated by splats [S4, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Voxel Point Sprite Rendering is an implementation technique found in open-source voxel rendering experiments, specifically associated with the "OpenGL-Voxel-Splatting" project by sp4cerat [S4, unofficial] and the "voxel-renderer" by clayjohn [S3, unofficial]. These projects demonstrate the use of OpenGL point sprites and geometry shaders for efficient voxel visualization [S4, unofficial].

## Sources
[S1] Image-space sheet-buffered splatting on the GPU, https://openalex.org/W2419486389, fetched 2026-10-27 (unofficial)
[S2] bzgeb/UnityGPUMeshVoxelizerPart4, https://github.com/bzgeb/UnityGPUMeshVoxelizerPart4, fetched 2026-10-26 (unofficial)
[S3] GitHub - clayjohn/voxel-renderer: A short experiment in high ..., https://github.com/clayjohn/voxel-renderer, fetched 2026-10-27 (unofficial)
[S4] sp4cerat/OpenGL-Voxel-Splatting, https://github.com/sp4cerat/OpenGL-Voxel-Splatting, fetched 2026-10-27 (unofficial)
[S5] Cloud Animation and Rendering, Final Project for CSC570 by Kendall Merriman, http://users.csc.calpoly.edu/~zwood/teaching/csc570/final07/kmerrima/, fetched 2026-10-30 (unofficial)
