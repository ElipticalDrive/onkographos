# Voxel Block Grid Initialization

Also called: Light Injection Pipeline Initialization, VoxelBlockGrid Setup, Voxelization Setup, VoxelizeController Initialization

## Overview
Voxel Block Grid Initialization prepares the data structures and GPU resources required for voxel-based volume rendering and light injection [S2, unofficial]. It establishes the 3D voxel grid, allocates textures for voxel channels (Albedo, Normal, Radiance), and sets up depth buffers and compute shaders for directional and point light injection [S1, S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- Voxel configuration parameters: `voxel_size` (physical size of a single voxel), `block_resolution` (voxels per block side), `block_count` (max blocks), `center` (volume center), `extent` (volume size) [S1, S2, unofficial].
- Light configuration: Number of directional lights (`LightManager::s_DirLightMaxNum`), number of point lights (`LightManager::s_PointLightMaxNum`), light injection resolutions (`light_injection_res` for directional, `m_PointLightInjectionRes` for point) [S2, unofficial].
- Shader source paths for light injection and mipmap generation [S2, unofficial].

**Outputs:**
- A `VoxelBlockGrid` instance with attributes 'tsdf', 'weight', and 'color' [S1, unofficial].
- 3D textures for voxel channels: Albedo, Normal, Radiance [S2, unofficial].
- Depth framebuffers and textures for directional and point lights [S2, unofficial].
- Compute shader programs for light injection and anisotropic mipmap generation [S2, unofficial].
- Uniform buffers for light data [S2, unofficial].

### Data Structures and Layouts
1. **Voxel Block Grid:**
   - Type: `o3d.t.geometry.VoxelBlockGrid` [S1, unofficial].
   - Attributes:
     - `tsdf`: float32, 1 channel [S1, unofficial].
     - `weight`: float32, 1 channel [S1, unofficial].
     - `color`: float32, 3 channels [S1, unofficial].
   - Block resolution: `block_resolution` voxels per side [S1, unofficial].
   - Max blocks: `block_count` [S1, unofficial].

2. **Voxel Textures (`m_VoxelizeTex[VoxelChannel::Count]`):**
   - Array of 3 3D textures [S2, unofficial].
   - `TexVoxelAlbedo`:
     - Format: `GL_R32UI` (Red, 32-bit Unsigned Integer) [S2, unofficial].
     - Internal Format: `GL_RED_INTEGER` [S2, unofficial].
     - Type: `GL_UNSIGNED_INT` [S2, unofficial].
     - Filter: Point filtering (`GL_NEAREST`) [S2, unofficial].
   - `TexVoxelNormal`:
     - Format: `GL_R32UI` (Red, 32-bit Unsigned Integer) [S2, unofficial].
     - Internal Format: `GL_RED_INTEGER` [S2, unofficial].
     - Type: `GL_UNSIGNED_INT` [S2, unofficial].
     - Filter: Point filtering (`GL_NEAREST`) [S2, unofficial].
   - `TexVoxelRadiance`:
     - Format: `GL_RGBA8` (RGBA, 8-bit Unsigned Byte per channel) [S2, unofficial].
     - Internal Format: `GL_RGBA` [S2, unofficial].
     - Type: `GL_UNSIGNED_BYTE` [S2, unofficial].
     - Filter: Bilinear filtering (`GL_LINEAR`) [S2, unofficial].
   - Dimensions: `voxel_dim` × `voxel_dim` × `voxel_dim` (cubic grid) [S2, unofficial].

3. **Directional Light Depth Maps (`m_DirectionalDepthMap`):**
   - Array of `LightManager::s_DirLightMaxNum` 2D textures [S2, unofficial].
   - Format: `GL_DEPTH_COMPONENT` [S2, unofficial].
   - Resolution: `m_DirLightInjectionRes` × `m_DirLightInjectionRes` [S2, unofficial].
   - Filter: `GL_NEAREST` [S2, unofficial].
   - Wrap: `GL_REPEAT` [S2, unofficial].

4. **Point Light Cube Depth Maps (`m_CubeDepthMap`):**
   - Array of `LightManager::s_PointLightMaxNum` cube maps [S2, unofficial].
   - Each cube map has 6 faces [S2, unofficial].
   - Format: `GL_DEPTH_COMPONENT24` [S2, unofficial].
   - Resolution per face: `m_PointLightInjectionRes` × `m_PointLightInjectionRes` [S2, unofficial].
   - Filter: `GL_NEAREST` [S2, unofficial].
   - Wrap: `GL_CLAMP_TO_EDGE` [S2, unofficial].

5. **Uniform Buffers:**
   - `m_DirLightViewUBuffer`: Stores directional light view matrices [S2, unofficial]. Size determined by `Camera::GetUBufferSize()` [S2, unofficial].
   - `m_PointLightCaptureUBuffer`: Stores point light capture data [S2, unofficial]. Size determined by `GetPointLightCaptureUBufferSize()` [S2, unofficial].
   - `m_LightUBuffer`: Combined uniform buffer for light data (DirLights, PointLights, Ambient, PointLightAtten, counts) [S2, unofficial].

6. **Compute Shaders:**
   - Directional Light Injection: `src/shaders/dirlight_injection_comp.glsl` [S2, unofficial].
   - Point Light Injection: `src/shaders/pointlight_injection_comp.glsl` [S2, unofficial].
   - Anisotropic Mipmap Leaf Shader: `anisotropic_mipmap_start_comp.glsl` [S2, unofficial].
   - Anisotropic Mipmap Interior Shaders (6):
     - `anisotropic_mipmap_xpos_comp.glsl` [S2, unofficial].
     - `anisotropic_mipmap_xneg_comp.glsl` [S2, unofficial].
     - `anisotropic_mipmap_ypos_comp.glsl` [S2, unofficial].
     - `anisotropic_mipmap_yneg_comp.glsl` [S2, unofficial].
     - `anisotropic_mipmap_zpos_comp.glsl` [S2, unofficial].
     - `anisotropic_mipmap_zneg_comp.glsl` [S2, unofficial].

### Steps
1. **Initialize Voxel Block Grid:**
   - Create an `o3d.t.geometry.VoxelBlockGrid` instance [S1, unofficial].
   - Set attributes: 'tsdf' (float32, 1 channel), 'weight' (float32, 1 channel), 'color' (float32, 3 channels) [S1, unofficial].
   - Set `voxel_size` to half of the provided `self.voxel_size` [S1, unofficial].
   - Set `block_resolution` and `block_count` [S1, unofficial].

2. **Create Voxel Textures:**
   - Allocate 3D textures for Albedo, Normal, and Radiance with dimensions `voxel_dim` × `voxel_dim` × `voxel_dim` [S2, unofficial].
   - Set `TexVoxelAlbedo` and `TexVoxelNormal` to `GL_R32UI`/`GL_RED_INTEGER`/`GL_UNSIGNED_INT` with `GL_NEAREST` filtering [S2, unofficial].
   - Set `TexVoxelRadiance` to `GL_RGBA8`/`GL_RGBA`/`GL_UNSIGNED_BYTE` with `GL_LINEAR` filtering [S2, unofficial].

3. **Create Uniform Buffers:**
   - Create `m_DirLightViewUBuffer` with size from `Camera::GetUBufferSize()` [S2, unofficial].
   - Create `m_PointLightCaptureUBuffer` with size from `GetPointLightCaptureUBufferSize()` [S2, unofficial].

4. **Create Depth Framebuffer:**
   - Create `m_DepthFBO` for rendering depth passes [S2, unofficial].

5. **Initialize Directional Light Depth Maps:**
   - Loop `i` from 0 to `LightManager::s_DirLightMaxNum - 1`:
     - Bind 2D texture [S2, unofficial].
     - Allocate `GL_DEPTH_COMPONENT` buffer [S2, unofficial].
     - Set filter to `GL_NEAREST` and wrap to `GL_REPEAT` [S2, unofficial].

6. **Initialize Point Light Cube Depth Maps:**
   - Loop `i` from 0 to `LightManager::s_PointLightMaxNum - 1`:
     - Bind cube map [S2, unofficial].
     - Loop `j` from 0 to 5:
       - Allocate `GL_DEPTH_COMPONENT24` for face `j` [S2, unofficial].
       - Set filter to `GL_NEAREST` and wrap to `GL_CLAMP_TO_EDGE` [S2, unofficial].

7. **Create and Link Compute Shaders:**
   - Create and link directional light injection shader from `src/shaders/dirlight_injection_comp.glsl` [S2, unofficial].
   - Create and link point light injection shader from `src/shaders/pointlight_injection_comp.glsl` [S2, unofficial].
   - Create and link anisotropic mipmap leaf shader from `anisotropic_mipmap_start_comp.glsl` [S2, unofficial].
   - Create and link 6 anisotropic mipmap interior shaders from respective `anisotropic_mipmap_*_comp.glsl` files [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_voxel_block_grid(voxel_size, block_resolution, block_count, center, extent, 
                                voxel_dim, light_injection_res, point_light_injection_res,
                                dir_light_max_num, point_light_max_num, shader_paths):
    """
    Initializes the voxel block grid and associated GPU resources.
    """
    # 1. Initialize Voxel Block Grid
    voxel_grid = VoxelBlockGrid()
    voxel_grid.add_attribute('tsdf', dtype='float32', channels=1)
    voxel_grid.add_attribute('weight', dtype='float32', channels=1)
    voxel_grid.add_attribute('color', dtype='float32', channels=3)
    voxel_grid.set_voxel_size(voxel_size / 2.0)
    voxel_grid.set_block_resolution(block_resolution)
    voxel_grid.set_max_blocks(block_count)
    voxel_grid.set_center(center)
    voxel_grid.set_extent(extent)

    # 2. Create Voxel Textures
    tex_albedo = create_3d_texture(voxel_dim, voxel_dim, voxel_dim)
    set_texture_params(tex_albedo, internal_format='GL_R32UI', format='GL_RED_INTEGER', type='GL_UNSIGNED_INT', filter='GL_NEAREST')
    tex_normal = create_3d_texture(voxel_dim, voxel_dim, voxel_dim)
    set_texture_params(tex_normal, internal_format='GL_R32UI', format='GL_RED_INTEGER', type='GL_UNSIGNED_INT', filter='GL_NEAREST')
    tex_radiance = create_3d_texture(voxel_dim, voxel_dim, voxel_dim)
    set_texture_params(tex_radiance, internal_format='GL_RGBA8', format='GL_RGBA', type='GL_UNSIGNED_BYTE', filter='GL_LINEAR')
    m_voxelize_tex = [tex_albedo, tex_normal, tex_radiance]

    # 3. Create Uniform Buffers
    dir_light_view_u_buffer_size = camera_get_u_buffer_size()
    m_dir_light_view_u_buffer = create_uniform_buffer(dir_light_view_u_buffer_size)
    point_light_capture_u_buffer_size = get_point_light_capture_u_buffer_size()
    m_point_light_capture_u_buffer = create_uniform_buffer(point_light_capture_u_buffer_size)

    # 4. Create Depth Framebuffer
    m_depth_fbo = create_framebuffer()

    # 5. Initialize Directional Light Depth Maps
    m_directional_depth_map = []
    for i in range(dir_light_max_num):
        tex = create_2d_texture(light_injection_res, light_injection_res)
        set_texture_params(tex, internal_format='GL_DEPTH_COMPONENT', format=None, type=None, filter='GL_NEAREST', wrap='GL_REPEAT')
        m_directional_depth_map.append(tex)

    # 6. Initialize Point Light Cube Depth Maps
    m_cube_depth_map = []
    for i in range(point_light_max_num):
        cube_tex = create_cube_map(point_light_injection_res, point_light_injection_res)
        for j in range(6):
            set_texture_params(cube_tex, face=j, internal_format='GL_DEPTH_COMPONENT24', format=None, type=None, filter='GL_NEAREST', wrap='GL_CLAMP_TO_EDGE')
        m_cube_depth_map.append(cube_tex)

    # 7. Create and Link Compute Shaders
    dir_light_injection_shader = create_compute_shader(shader_paths['dirlight_injection_comp.glsl'])
    link_shader_program([dir_light_injection_shader])
    point_light_injection_shader = create_compute_shader(shader_paths['pointlight_injection_comp.glsl'])
    link_shader_program([point_light_injection_shader])
    anisotropic_mipmap_leaf_shader = create_compute_shader(shader_paths['anisotropic_mipmap_start_comp.glsl'])
    link_shader_program([anisotropic_mipmap_leaf_shader])
    anisotropic_mipmap_interior_shaders = []
    for path in ['anisotropic_mipmap_xpos_comp.glsl', 'anisotropic_mipmap_xneg_comp.glsl',
                 'anisotropic_mipmap_ypos_comp.glsl', 'anisotropic_mipmap_yneg_comp.glsl',
                 'anisotropic_mipmap_zpos_comp.glsl', 'anisotropic_mipmap_zneg_comp.glsl']:
        shader = create_compute_shader(shader_paths[path])
        link_shader_program([shader])
        anisotropic_mipmap_interior_shaders.append(shader)

    return {
        'voxel_grid': voxel_grid,
        'm_voxelize_tex': m_voxelize_tex,
        'm_dir_light_view_u_buffer': m_dir_light_view_u_buffer,
        'm_point_light_capture_u_buffer': m_point_light_capture_u_buffer,
        'm_depth_fbo': m_depth_fbo,
        'm_directional_depth_map': m_directional_depth_map,
        'm_cube_depth_map': m_cube_depth_map,
        'dir_light_injection_shader': dir_light_injection_shader,
        'point_light_injection_shader': point_light_injection_shader,
        'anisotropic_mipmap_leaf_shader': anisotropic_mipmap_leaf_shader,
        'anisotropic_mipmap_interior_shaders': anisotropic_mipmap_interior_shaders
    }

# Helper definitions
class VoxelBlockGrid:
    def add_attribute(self, name, dtype, channels): pass
    def set_voxel_size(self, size): pass
    def set_block_resolution(self, res): pass
    def set_max_blocks(self, count): pass
    def set_center(self, center): pass
    def set_extent(self, extent): pass

def create_3d_texture(w, h, d): return object()
def create_2d_texture(w, h): return object()
def create_cube_map(w, h): return object()
def create_uniform_buffer(size): return object()
def create_framebuffer(): return object()
def create_compute_shader(path): return object()
def link_shader_program(shaders): pass
def camera_get_u_buffer_size(): return 0
def get_point_light_capture_u_buffer_size(): return 0
def set_texture_params(tex, internal_format=None, format=None, type=None, filter=None, wrap=None, face=None): pass
```

### Parameters
- `voxel_size`: Physical size of a single voxel. Set to half of `self.voxel_size` [S1, unofficial].
- `voxel_dim`: Dimension of the cubic voxel grid (width, height, depth) for all 3D voxel textures [S2, unofficial].
- `block_resolution`: Resolution of each voxel block (number of voxels per side) [S1, unofficial].
- `light_injection_res`: Resolution for directional light depth maps, stored in `m_DirLightInjectionRes` [S2, unofficial].
- `block_count`: Maximum number of blocks that can be allocated in the grid [S1, unofficial].
- `center`: Center position of the voxel volume (`glm::vec3`) [S2, unofficial].
- `extent`: Spatial extent (size) of the voxel volume (`glm::vec3`) [S2, unofficial].
- `m_PointLightInjectionRes`: Resolution for point light depth maps [S2, unofficial].

### Edge Cases and Pitfalls
- **Precision:** Voxel attributes use `float32`, while Albedo and Normal use `uint32` for storage [S1, S2, unofficial].
- **Boundaries:** Point light depth maps use `GL_CLAMP_TO_EDGE` wrap, while directional light depth maps use `GL_REPEAT` [S2, unofficial].
- **Degenerate Input:** Not given in the sources.
- **Shader Compilation:** Not given in the sources.

## Subtopics

### [Voxelizer Initialization](19368-voxelizer-initialization.md)
Creates a `Voxelizer` instance with dimensions derived from a mesh's AABB, establishing the spatial structure (`VoxModel`) and memory constraints before geometry processing. Choose this when you need to initialize the voxelizer for a specific mesh geometry.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Memory usage is dominated by the voxel textures (`voxel_dim^3 * 3` textures) and depth maps (`dir_light_max_num * light_injection_res^2 + point_light_max_num * 6 * point_light_injection_res^2`) [S2, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales linearly with the number of lights and the resolution of the voxel grid and depth maps [S2, unofficial].
- **Strengths:** Provides a structured approach to managing voxel data and light injection resources [S1, S2, unofficial].
- **Limitations:** Requires careful management of GPU resources (textures, buffers, shaders) [S2, unofficial].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
The method originates from implementations of voxel-based volume rendering and light injection pipelines, specifically in the context of neural radiance fields (NeRF) and real-time rendering [S1, S2, unofficial]. It is used in projects like NeRF-SLAM and HarshLight to manage voxel data and light transport resources [S1, S2, unofficial].

## Sources
[S1] ToniRV/NeRF-SLAM, https://github.com/ToniRV/NeRF-SLAM, fetched 2026-10-26 (unofficial)
[S2] MangoSister/HarshLight, https://github.com/MangoSister/HarshLight, fetched 2026-10-26 (unofficial)
