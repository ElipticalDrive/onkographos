# Voxel Block Grid Initialization

Also called: Light Injection Pipeline Initialization, VoxelBlockGrid Setup, Voxelization Setup, VoxelizeController Initialization

## Overview
Voxel Block Grid Initialization prepares the data structures and GPU resources required for voxel-based volume rendering and light injection [S2, unofficial]. It establishes the 3D voxel grid for scene geometry (TSDF, weight, color) and allocates depth buffers and compute shaders for directional and point light injection pipelines [S2, unofficial]. It differs from sibling methods by focusing on the allocation of the voxel block grid and the associated light injection resources, whereas [Scene Geometry and Scalar Range Initialization](1679-scene-geometry-and-scalar-range-initialization.md) handles scalar range mapping and [General Volume Pipeline](21590-general-volume-pipeline.md) manages the broader rendering loop [G].

## How it works
**Inputs:**
- `voxel_size`: Physical size of a single voxel, set to half of the input value [S1, unofficial].
- `block_resolution`: Number of voxels per side in a block [S1, unofficial].
- `block_count`: Maximum number of blocks that can be allocated in the grid [S1, unofficial].
- `center`: `glm::vec3`, center position of the voxel volume [S2, unofficial].
- `extent`: `glm::vec3`, spatial extent (size) of the voxel volume [S2, unofficial].
- `voxel_dim`: `uint32_t`, dimension of the cubic voxel grid, used as width, height, and depth for all 3D voxel textures [S2, unofficial].
- `light_injection_res`: `uint32_t`, resolution for directional light depth maps, stored in `m_DirLightInjectionRes` [S2, unofficial].
- `point_light_injection_res`: `uint32_t`, resolution for point light depth maps [S2, unofficial].
- `dir_light_max_num`: Maximum number of directional lights [S2, unofficial].
- `point_light_max_num`: Maximum number of point lights [S2, unofficial].
- Shader source paths for injection and mipmap generation [S2, unofficial].

**Outputs:**
- Initialized `VoxelBlockGrid` with `tsdf`, `weight`, and `color` attributes [S1, unofficial].
- GPU textures for voxel channels (Albedo, Normal, Radiance) [S2, unofficial].
- Depth framebuffers and textures for light injection [S2, unofficial].
- Compute shader programs for light injection and mipmap generation [S2, unofficial].
- Uniform buffers for light data [S2, unofficial].

**Data Structures:**
1.  **Voxel Block Grid:**
    -   Type: `o3d.t.geometry.VoxelBlockGrid` [S1, unofficial].
    -   Attributes:
        -   `tsdf`: float32, 1 channel [S1, unofficial].
        -   `weight`: float32, 1 channel [S1, unofficial].
        -   `color`: float32, 3 channels [S1, unofficial].
    -   Parameters:
        -   `voxel_size`: Physical size of a single voxel. Set to half of the input `voxel_size` [S1, unofficial].
        -   `block_resolution`: Number of voxels per side in a block [S1, unofficial].
        -   `block_count`: Maximum number of allocatable blocks [S1, unofficial].
        -   `center`: `glm::vec3`, center position of the volume [S2, unofficial].
        -   `extent`: `glm::vec3`, spatial extent (size) of the volume [S2, unofficial].

2.  **Voxel Textures (`m_VoxelizeTex`):**
    -   Array of 3 3D textures [S2, unofficial].
    -   Dimensions: `voxel_dim` × `voxel_dim` × `voxel_dim` (uint32_t) [S2, unofficial].
    -   Channels:
        -   `TexVoxelAlbedo`: `GL_R32UI` (`GL_RED_INTEGER`, `GL_UNSIGNED_INT`), point filtering [S2, unofficial].
        -   `TexVoxelNormal`: `GL_R32UI` (`GL_RED_INTEGER`, `GL_UNSIGNED_INT`), point filtering [S2, unofficial].
        -   `TexVoxelRadiance`: `GL_RGBA8` (`GL_RGBA`, `GL_UNSIGNED_BYTE`), bilinear filtering [S2, unofficial].

3.  **Directional Light Depth Maps (`m_DirectionalDepthMap`):**
    -   Array of 2D textures. Size is `LightManager::s_DirLightMaxNum` per notes [S2, unofficial].
    -   Format: `GL_DEPTH_COMPONENT` [S2, unofficial].
    -   Resolution: `m_DirLightInjectionRes` × `m_DirLightInjectionRes` [S2, unofficial].
    -   Filter: `GL_NEAREST` [S2, unofficial].
    -   Wrap: `GL_REPEAT` [S2, unofficial].

4.  **Point Light Cube Depth Maps (`m_CubeDepthMap`):**
    -   Array of cube maps. Size is `LightManager::s_PointLightMaxNum` per notes [S2, unofficial].
    -   Each cube map has 6 faces [S2, unofficial].
    -   Format: `GL_DEPTH_COMPONENT24` [S2, unofficial].
    -   Resolution: `m_PointLightInjectionRes` × `m_PointLightInjectionRes` per face [S2, unofficial].
    -   Filter: `GL_NEAREST` [S2, unofficial].
    -   Wrap: `GL_CLAMP_TO_EDGE` [S2, unofficial].

5.  **Uniform Buffers:**
    -   `m_DirLightViewUBuffer`: Stores directional light view matrices [S2, unofficial].
    -   `m_PointLightCaptureUBuffer`: Stores point light capture data [S2, unofficial].
    -   Size determined by `Camera::GetUBufferSize()` and `GetPointLightCaptureUBufferSize()` [S2, unofficial].

6.  **Compute Shaders:**
    -   Directional light injection: `src/shaders/dirlight_injection_comp.glsl` [S2, unofficial].
    -   Point light injection: `src/shaders/pointlight_injection_comp.glsl` [S2, unofficial].
    -   Anisotropic mipmap generation:
        -   Leaf shader: `anisotropic_mipmap_start_comp.glsl` [S2, unofficial].
        -   Interior shaders (6): `anisotropic_mipmap_xpos_comp.glsl`, `anisotropic_mipmap_xneg_comp.glsl`, `anisotropic_mipmap_ypos_comp.glsl`, `anisotropic_mipmap_yneg_comp.glsl`, `anisotropic_mipmap_zpos_comp.glsl`, `anisotropic_mipmap_zneg_comp.glsl` [S2, unofficial].

**Steps:**
1.  Initialize the `VoxelBlockGrid` with attributes `tsdf`, `weight`, and `color` [S1, unofficial].
2.  Create 3D textures for voxel channels: Albedo and Normal use 32-bit unsigned integer formats with point filtering; Radiance uses 8-bit RGBA format with bilinear filtering [S2, unofficial].
3.  Create uniform buffers for directional light view matrices and point light capture [S2, unofficial].
4.  Create a depth framebuffer (`m_DepthFBO`) for rendering depth passes [S2, unofficial].
5.  Initialize directional light depth maps: loop `i` from 0 to `LightManager::s_DirLightMaxNum - 1`, bind 2D texture, allocate `GL_DEPTH_COMPONENT` buffer, set nearest filter and repeat wrap [S2, unofficial].
6.  Initialize point light cube depth maps: loop `i` from 0 to `LightManager::s_PointLightMaxNum - 1`, bind cube map, loop `j` from 0 to 5, allocate `GL_DEPTH_COMPONENT24` for each face, set nearest filter and clamp-to-edge wrap [S2, unofficial].
7.  Create and link directional light injection compute shader [S2, unofficial].
8.  Create and link point light injection compute shader [S2, unofficial].
9.  Create and link anisotropic mipmap compute shaders (leaf and 6 interior shaders) [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_voxel_block_grid(voxel_size, block_resolution, block_count, center, extent, voxel_dim, light_injection_res, point_light_injection_res, dir_light_max_num, point_light_max_num, shader_paths):
    # Step 1: Initialize VoxelBlockGrid with attributes 'tsdf', 'weight', and 'color' [S1, unofficial]
    grid = VoxelBlockGrid(voxel_size=voxel_size / 2.0, block_resolution=block_resolution, block_count=block_count, center=center, extent=extent)
    grid.add_attribute('tsdf', dtype='float32', num_channels=1)
    grid.add_attribute('weight', dtype='float32', num_channels=1)
    grid.add_attribute('color', dtype='float32', num_channels=3)

    # Step 2: Create 3D textures for voxel channels [S2, unofficial]
    m_VoxelizeTex = []
    m_VoxelizeTex.append(create_3d_texture(voxel_dim, voxel_dim, voxel_dim, 'GL_R32UI', 'GL_RED_INTEGER', 'GL_UNSIGNED_INT', 'GL_NEAREST', 'GL_NEAREST'))
    m_VoxelizeTex.append(create_3d_texture(voxel_dim, voxel_dim, voxel_dim, 'GL_R32UI', 'GL_RED_INTEGER', 'GL_UNSIGNED_INT', 'GL_NEAREST', 'GL_NEAREST'))
    m_VoxelizeTex.append(create_3d_texture(voxel_dim, voxel_dim, voxel_dim, 'GL_RGBA8', 'GL_RGBA', 'GL_UNSIGNED_BYTE', 'GL_LINEAR', 'GL_LINEAR'))

    # Step 3: Create uniform buffers [S2, unofficial]
    m_DirLightViewUBuffer = create_uniform_buffer(get_uniform_buffer_size())
    m_PointLightCaptureUBuffer = create_uniform_buffer(get_point_light_capture_buffer_size())

    # Step 4: Create depth framebuffer [S2, unofficial]
    m_DepthFBO = create_depth_framebuffer()

    # Step 5: Initialize directional light depth maps [S2, unofficial]
    m_DirectionalDepthMap = []
    for i in range(dir_light_max_num):
        tex = create_2d_texture(light_injection_res, light_injection_res, 'GL_DEPTH_COMPONENT', 'GL_NEAREST', 'GL_REPEAT')
        m_DirectionalDepthMap.append(tex)

    # Step 6: Initialize point light cube depth maps [S2, unofficial]
    m_CubeDepthMap = []
    for i in range(point_light_max_num):
        cube_map = create_cube_map_texture(point_light_injection_res, point_light_injection_res, 'GL_DEPTH_COMPONENT24', 'GL_NEAREST', 'GL_CLAMP_TO_EDGE')
        for j in range(6):
            allocate_cube_map_face(cube_map, j, 'GL_DEPTH_COMPONENT24')
        m_CubeDepthMap.append(cube_map)

    # Step 7: Create and link directional light injection compute shader [S2, unofficial]
    m_DirLightInjectionShader = create_compute_shader(shader_paths['dirlight_injection_comp.glsl'])
    link_shader_program(m_DirLightInjectionShader)

    # Step 8: Create and link point light injection compute shader [S2, unofficial]
    m_PointLightInjectionShader = create_compute_shader(shader_paths['pointlight_injection_comp.glsl'])
    link_shader_program(m_PointLightInjectionShader)

    # Step 9: Create and link anisotropic mipmap compute shaders [S2, unofficial]
    m_AnisotropicMipmapShaderLeaf = create_compute_shader(shader_paths['anisotropic_mipmap_start_comp.glsl'])
    link_shader_program(m_AnisotropicMipmapShaderLeaf)

    m_AnisotropicMipmapShaderInterior = []
    interior_paths = ['anisotropic_mipmap_xpos_comp.glsl', 'anisotropic_mipmap_xneg_comp.glsl', 'anisotropic_mipmap_ypos_comp.glsl', 'anisotropic_mipmap_yneg_comp.glsl', 'anisotropic_mipmap_zpos_comp.glsl', 'anisotropic_mipmap_zneg_comp.glsl']
    for path in interior_paths:
        shader = create_compute_shader(shader_paths[path])
        link_shader_program(shader)
        m_AnisotropicMipmapShaderInterior.append(shader)

    return grid, m_VoxelizeTex, m_DirectionalDepthMap, m_CubeDepthMap, m_DirLightViewUBuffer, m_PointLightCaptureUBuffer, m_DepthFBO, m_DirLightInjectionShader, m_PointLightInjectionShader, m_AnisotropicMipmapShaderLeaf, m_AnisotropicMipmapShaderInterior

# Helper functions implementing standard OpenGL operations [G]
def create_3d_texture(width, height, depth, internal_format, format, type, min_filter, mag_filter):
    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_3D, tex_id)
    glTexImage3D(GL_TEXTURE_3D, 0, internal_format, width, height, depth, 0, format, type, None)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, min_filter)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, mag_filter)
    return tex_id

def create_uniform_buffer(size):
    buf_id = glGenBuffers(1)
    glBindBuffer(GL_UNIFORM_BUFFER, buf_id)
    glBufferData(GL_UNIFORM_BUFFER, size, None, GL_DYNAMIC_DRAW)
    return buf_id

def create_depth_framebuffer():
    fbo_id = glGenFramebuffers(1)
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_id)
    return fbo_id

def create_2d_texture(width, height, internal_format, min_filter, wrap):
    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexImage2D(GL_TEXTURE_2D, 0, internal_format, width, height, 0, internal_format, GL_FLOAT, None)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, min_filter)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap)
    return tex_id

def create_cube_map_texture(width, height, internal_format, min_filter, wrap):
    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_CUBE_MAP, tex_id)
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, min_filter)
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, wrap)
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, wrap)
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, wrap)
    return tex_id

def allocate_cube_map_face(cube_map, face_index, internal_format):
    glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face_index, 0, internal_format, 256, 256, 0, internal_format, GL_FLOAT, None)

def create_compute_shader(path):
    shader_id = glCreateShader(GL_COMPUTE_SHADER)
    with open(path, 'r') as f:
        source = f.read()
    glShaderSource(shader_id, source)
    glCompileShader(shader_id)
    return shader_id

def link_shader_program(shader):
    program_id = glCreateProgram()
    glAttachShader(program_id, shader)
    glLinkProgram(program_id)
    return program_id

def get_uniform_buffer_size():
    return 1024 # Placeholder size [G]

def get_point_light_capture_buffer_size():
    return 1024 # Placeholder size [G]
```

**Edge Cases and Pitfalls:**
-   **Precision:** Voxel attributes use float32, while Albedo/Normal use uint32. Ensure correct type conversion when writing to textures [S1, S2, unofficial].
-   **Boundaries:** Cube map faces must be allocated individually with `GL_DEPTH_COMPONENT24` [S2, unofficial].
-   **Degenerate Input:** If `voxel_dim` is zero, texture creation will fail [G].
-   **Light Count Limits:** Respect `LightManager::s_DirLightMaxNum` and `LightManager::s_PointLightMaxNum` [S2, unofficial].

## Subtopics

### [Voxelizer Initialization](19368-voxelizer-initialization.md)
Creates a `Voxelizer` instance, either empty or with dimensions derived from a mesh's axis-aligned bounding box (AABB). Choose this when you need to initialize the voxelizer for a specific mesh geometry.

## Operating characteristics
-   **Time Complexity:** Not given in the sources.
-   **Memory Complexity:** Not given in the sources.
-   **Measured Performance:** Not given in the sources.
-   **Scaling:** Scales with the number of lights and voxel resolution [G].
-   **Strengths:** Centralized resource management for voxel and light injection pipelines [G].
-   **Limitations:** Fixed maximum number of lights (`s_DirLightMaxNum`, `s_PointLightMaxNum`) [S2, unofficial].
-   **When to use:** When setting up a voxel-based volume renderer with light injection [G].
-   **When not to use:** When not using voxel-based rendering or light injection [G].

## Background
This method is part of the HarshLight and NeRF-SLAM projects, which implement voxel-based volume rendering and SLAM systems [S1, S2, unofficial]. It was developed to manage the complex resource allocation required for real-time voxelization and light injection [S2, unofficial].

## Sources
[S1] ToniRV/NeRF-SLAM, https://github.com/ToniRV/NeRF-SLAM, fetched 2026-10-26 (unofficial)
[S2] MangoSister/HarshLight, https://github.com/MangoSister/HarshLight, fetched 2026-10-26 (unofficial)
