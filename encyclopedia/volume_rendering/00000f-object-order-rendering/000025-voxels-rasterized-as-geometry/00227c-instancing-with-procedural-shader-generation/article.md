# Instancing with Procedural/Shader Generation

Also called: Instanced Voxel Rendering with Palette Textures, Palette-based Voxel Rendering

## Overview
This method renders a voxel model by instancing a single unit cube mesh, where each instance represents a voxel positioned via per-instance 3D offsets and colored via per-instance UV coordinates sampled from a 2D palette texture [S1, unofficial]. It solves the problem of efficiently rendering large numbers of voxels by reducing draw calls to a single instanced draw command, leveraging the graphics pipeline's hardware instancing capabilities [S1, unofficial]. It differs from [Naive Voxel Geometry](11683-naive-voxel-geometry.md) by avoiding the creation of unique mesh assets for every voxel, and from [Geometry Shader Processing](2524-geometry-shader-processing.md) by relying on pre-computed instance buffers rather than on-the-fly primitive generation [S1, S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid (implicit or explicit list of occupied indices), a 2D palette texture containing base colors, and a single unit cube mesh geometry [S1, unofficial].
*   **Output:** A rasterized image of the voxel model with Phong lighting [S1, unofficial].

**Data Structures:**
1.  **Instance Buffer (VBO):** A contiguous array of floats uploaded to the GPU [S1, unofficial]. Each instance contains exactly 5 floats in the following order:
    *   `offsetX` (float): X-coordinate of the voxel center.
    *   `offsetY` (float): Y-coordinate of the voxel center.
    *   `offsetZ` (float): Z-coordinate of the voxel center.
    *   `u` (float): S-coordinate for palette texture sampling.
    *   `v` (float): T-coordinate for palette texture sampling.
    *   Total size: `instanceCount * 5 * 4` bytes [S1, unofficial].
2.  **Palette Texture:** A 2D texture storing the color map [S1, unofficial]. Wrap modes must be set to `GL_CLAMP_TO_EDGE` for both S and T axes to prevent sampling artifacts at boundaries [S1, unofficial].
3.  **Cube Mesh:** A single unit cube geometry stored in a VBO/EBO [S1, unofficial].

**Numbered Steps:**
1.  **Data Preparation:** Iterate through the voxel data [S1, unofficial]. For each occupied voxel at grid coordinates $(i, j, k)$, calculate the world-space offset [S1, unofficial]. If the source format uses a different up-axis (e.g., Z-up), swap Y and Z components during offset calculation to match the rendering API's coordinate system (e.g., OpenGL's Y-up) [S1, unofficial].
2.  **Palette Mapping:** Assign a $(u, v)$ pair to each voxel based on its material type or color index [S1, unofficial].
3.  **Buffer Upload:** Pack the offsets and UVs into the contiguous float array [S1, unofficial]. Upload this array to a Vertex Buffer Object (VBO) bound to `GL_ARRAY_BUFFER` with `GL_STATIC_DRAW` usage hint [S1, unofficial].
4.  **Shader Setup:** Bind the single cube mesh VBO and the instance VBO [S1, unofficial]. Set up vertex attributes:
    *   Attribute 0: Local vertex position (from cube mesh) [S1, unofficial].
    *   Attribute 1: Instance offset (from instance VBO, stride 20 bytes, offset 0) [S1, unofficial].
    *   Attribute 2: Instance UV (from instance VBO, stride 20 bytes, offset 12 bytes) [S1, unofficial].
5.  **Vertex Shader Execution:** For each vertex of each instance:
    *   Combine local vertex position with instance offset: $P_{combined} = P_{local} + P_{offset}$ [S1, unofficial].
    *   Transform combined position to clip space: $gl\_Position = MVP \times vec4(P_{combined}, 1.0)$ [S1, unofficial].
    *   Pass instance UVs to the fragment shader [S1, unofficial].
6.  **Fragment Shader Execution:**
    *   Sample base color from palette texture: $C_{base} = texture(uPaletteTexture, vUV).rgb$ [S1, unofficial].
    *   Compute Phong lighting:
        *   Ambient: $C_{ambient} = C_{base} \times I_{ambient}$ [S1, unofficial].
        *   Diffuse: $C_{diffuse} = C_{base} \times \max(N \cdot L, 0.0)$ [S1, unofficial].
        *   Specular: $C_{specular} = \vec{1.0} \times \text{spec} \times I_{specular}$ [S1, unofficial].
        *   Final Color: $C_{final} = C_{ambient} + C_{diffuse} + C_{specular}$ [S1, unofficial].
7.  **Rendering:** Issue a single instanced draw call (e.g., `glDrawArraysInstanced` or equivalent) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_vbo(data, usage_hint):
    """Allocates GPU memory and copies data. usage_hint: STATIC_DRAW, DYNAMIC_DRAW, etc."""
    return data  # Simulates GPU buffer handle for pseudocode clarity

def compile_shader_program(vertex_src, fragment_src):
    """Compiles and links a shader program."""
    return {"uniforms": {}, "attributes": []}  # Simulates program handle

def set_uniform_matrix4fv(program, name, matrix):
    """Sets a 4x4 matrix uniform."""
    program["uniforms"][name] = matrix

def set_uniform3f(program, name, x, y, z):
    """Sets a vec3 uniform."""
    program["uniforms"][name] = (x, y, z)

def set_uniform1f(program, name, value):
    """Sets a float uniform."""
    program["uniforms"][name] = value

def bind_texture(program, name, texture_id):
    """Binds a texture to a sampler uniform."""
    program["uniforms"][name] = texture_id

def bind_buffer(target, buffer_id):
    """Binds a buffer to a target (e.g., ARRAY_BUFFER)."""
    pass  # Standard OpenGL state change

def enable_vertex_attrib_array(index):
    """Enables a vertex attribute array."""
    pass  # Standard OpenGL state change

def vertex_attrib_pointer(index, size, type, normalized, stride, offset):
    """Specifies the layout of vertex attribute data."""
    pass  # Standard OpenGL state change

def vertex_attrib_divisor(index, divisor):
    """Sets the divisor for instanced vertex attributes."""
    pass  # Standard OpenGL state change

def draw_arrays_instanced(mode, first, count, instance_count):
    """Issues an instanced draw call."""
    pass  # Standard OpenGL state change

def prepare_instance_data(voxels, palette_width, palette_height):
    instance_data = []
    for x, y, z, color_idx in voxels:
        # Coordinate system adjustment: swap Y and Z if source is Z-up to match OpenGL Y-up [S1, unofficial]
        offset_x = x
        offset_y = z
        offset_z = y
        # Map color index to UV coordinates [S1, unofficial]
        u = (color_idx % palette_width) / palette_width
        v = (color_idx // palette_width) / palette_height
        instance_data.extend([offset_x, offset_y, offset_z, u, v])
    return instance_data

def render_voxels(voxels, cube_mesh_vbo, cube_mesh_ebo, palette_texture_id, mvp_matrix, cube_mesh_vertex_count, palette_width=16, palette_height=16):
    # 1. Pack instance data into contiguous float array [S1, unofficial]
    instance_data = prepare_instance_data(voxels, palette_width, palette_height)
    # 2. Upload to GPU VBO with GL_STATIC_DRAW hint [S1, unofficial]
    instance_vbo = create_vbo(instance_data, usage_hint="STATIC_DRAW")
    # 3. Compile and link shaders [S1, unofficial]
    shader_program = compile_shader_program(vertex_src, fragment_src)
    # 4. Set uniforms [S1, unofficial]
    set_uniform_matrix4fv(shader_program, "uMVPMatrix", mvp_matrix)
    set_uniform3f(shader_program, "uLightPosWorld", 10.0, 15.0, 10.0)
    set_uniform1f(shader_program, "uAmbientIntensity", 0.35)
    set_uniform1f(shader_program, "uSpecularIntensity", 0.5)
    set_uniform1f(shader_program, "uShininess", 32.0)
    # 5. Bind palette texture with GL_CLAMP_TO_EDGE [S1, unofficial]
    bind_texture(shader_program, "uPaletteTexture", palette_texture_id)
    # 6. Setup vertex attributes [S1, unofficial]
    bind_buffer("ARRAY_BUFFER", cube_mesh_vbo)
    enable_vertex_attrib_array(0)
    vertex_attrib_pointer(0, 3, "FLOAT", False, 0, 0)

    bind_buffer("ARRAY_BUFFER", instance_vbo)
    enable_vertex_attrib_array(1)
    vertex_attrib_pointer(1, 3, "FLOAT", False, 20, 0)
    vertex_attrib_divisor(1, 1)

    enable_vertex_attrib_array(2)
    vertex_attrib_pointer(2, 2, "FLOAT", False, 20, 12)
    vertex_attrib_divisor(2, 1)

    # 7. Issue single instanced draw call [S1, unofficial]
    draw_arrays_instanced("TRIANGLES", 0, cube_mesh_vertex_count, len(voxels))
```

**Parameters:**
*   `AMBIENT_INTENSITY`: 0.35 [S1, unofficial]
*   `SPECULAR_INTENSITY`: 0.5 [S1, unofficial]
*   `SHININESS`: 32 [S1, unofficial]
*   `LIGHT_POS_WORLD`: (10, 15, 10) [S1, unofficial]
*   `MIN_ZOOM`: 0.3 [S1, unofficial]
*   `MAX_ZOOM`: 3.0 [S1, unofficial]

**Edge Cases and Pitfalls:**
*   **Coordinate System Mismatch:** Source formats may use Z-up while OpenGL uses Y-up. This is handled by swapping Y and Z during offset calculation [S1, unofficial].
*   **Palette Texture Artifacts:** Sampling at the edges of the palette texture can cause bleeding from adjacent colors. Mitigated by setting texture wrap modes to `GL_CLAMP_TO_EDGE` [S1, unofficial].

## Subtopics

### [Surface-based Instancing with Noise Modulation](1582-surface-based-instancing-with-noise-modulation.md)
Surface-based Instancing with Noise Modulation is a technique for rendering volumetric primitives by generating a dense cloud of instanced points on a parametric surface, where point density and position are modulated by procedural noise functions. It solves the problem of creating smooth, organic volumetric appearances from discrete surface meshes by distributing millions of sample points across the geometry.

### [3D Gaussian Splatting via Instancing](1586-3d-gaussian-splatting-via-instancing.md)
This method renders sorted 2D Gaussians by submitting instanced quads to the standard hardware vertex/fragment pipeline, avoiding the memory overhead of tile-based rasterization. It solves the problem of efficiently projecting these Gaussians onto the screen by dynamically sizing quads based on opacity cutoffs and evaluating the Gaussian decay function in the fragment shader. It differs from [Volumetric Spot Noise Rendering](2360-volumetric-spot-noise-rendering.md) by relying on deterministic instanced geometry and standard blending rather than stochastic noise functions and hybrid OIT pipelines.

### [Procedural Particle Rendering](2926-procedural-particle-rendering.md)
Procedural Particle Rendering generates particle attributes on-the-fly by seeding a random number generator (RNG) with a particle ID, eliminating the need to store particle data in memory buffers. This approach allows particles to be generated directly inside a simple shader, reducing data management overhead.

### [Geometry Shader Advanced Instancing for Cubes](4576-geometry-shader-advanced-instancing-for-cubes.md)
A technique using geometry shaders to generate cube meshes from instanced points, optimizing for visibility by emitting at most 12 vertices (3 quads) per cube. It differs from creating full 24-vertex cubes by leveraging the fact that backface culling always removes one of two opposite faces, allowing the shader to emit only the visible subset.

### [Procedural Point Rendering with Billboard Transformation](6422-procedural-point-rendering-with-billboard-transformation.md)
A rendering technique using Unity procedural instancing to render surface points as billboards. It transforms a grid-based point cloud into world space, orients each point to face the camera, and scales them based on a step size.

### [Procedural and Rule-Based Spawning](13402-procedural-and-rule-based-spawning.md)
Procedural and Rule-Based Spawning populates voxel terrains with large numbers of objects by evaluating spawn rules against terrain geometry rather than manual placement. It distinguishes itself from static instancing by dynamically generating instance positions and properties through procedural generators tied to the terrain system.

### [Indirect and Buffer-Based Instancing](19066-indirect-and-buffer-based-instancing.md)
This family decouples the definition of instance data and the issuance of draw commands from the CPU, allowing the GPU to manage large numbers of dynamic objects (such as voxels) efficiently [G]. It solves the high CPU overhead and driver latency associated with issuing thousands of individual draw calls. Unlike standard hardware instancing which relies on CPU-provided instance counts and fixed divisors, this approach uses GPU-accessible buffers for data and indirect commands for execution, enabling compute-driven or dynamic batching [G].

### [Minecraft-style Voxel Chunk Rendering](22277-minecraft-style-voxel-chunk-rendering.md)
This method renders voxel chunks by storing block types in a compact integer array and using instancing to draw a single block mesh at each occupied position. It differs from per-block or per-chunk nested buffer approaches by using a single block mesh and instancing, reducing object overhead and redundant state binding.

### [Multi-Level Acceleration Structures (mLAS/nLAS)](23958-multi-level-acceleration-structures-mlas-nlas.md)
Multi-Level Acceleration Structures (mLAS/nLAS) is a hierarchical instancing method that uses a three-level RTX acceleration structure tree to render complex, large-scale biological scenes without explicitly storing massive atomic models in memory. Unlike standard NVIDIA OptiX 7 multi-level instancing, which requires pre-defined and stored transformation matrices for all instances at every level, this method virtually instantiates instances by computing transformation matrices on the fly, while inserting BLAS nodes as intermediate levels to gain control over ray traversal termination.

### Sphere Impostors for DEM Pebbles
Rendering of Discrete Element Method (DEM) pebble beds using instanced sphere impostors [S2, unofficial]. Each pebble is drawn as a quad with an exact orthographic ray-sphere hit test in the fragment shader, providing sphere shading and depth [S2, unofficial]. Draw instanced quads: For each pebble, submit an instance of a quad geometry [S2, unofficial]. The shader performs an exact orthographic ray-sphere intersection test per fragment [S2, unofficial]. Render to offscreen target: Draw the impostors into an offscreen target, which egui then displays [S2, unofficial]. This allows interaction (orbit, zoom) while positions stream [S2, unofficial]. Scale: 27,000 pebbles are rendered at interactive rates [S2, unofficial]. CPU Overhead: Submitting a frame takes 1.2-1.3 ms of CPU time [S2, unofficial]. Fallback: If no wgpu device is available, egui discs are used as the fallback rendering method [S2, unofficial].

### Splat quad vertex layout
Sets up a 4-vertex quad with specific coordinates for shader-based scaling of projected 2D Gaussian eigenvectors [S3, unofficial]. Define vertex positions: (-2,-2), (2,-2), (2,2), (-2,2) [S3, unofficial]. Define indices: 0,1,2,0,2,3 [S3, unofficial]. Create vertex buffer with VET_FLOAT2 at VES_POSITION [S3, unofficial]. Create index buffer with IT_16BIT [S3, unofficial]. Bind to render operation [S3, unofficial]. Vertex buffer: 4 vertices, 2 floats per vertex (VET_FLOAT2, VES_POSITION) [S3, unofficial]. Index buffer: 6 indices, 16-bit (IT_16BIT) [S3, unofficial]. Instance buffer: 1 float per instance (VET_FLOAT1, VES_TEXTURE_COORDINATES[0], location 8) [S3, unofficial].

### Uniform Object Distribution via Modulo Instancing
A technique where a modulo function is applied to the scene distance function to repeat a single SDF component with a defined interval, generating a uniform grid of object copies [S4]. Cutting off the previous grid hit by a ray may result in 3D objects associated with the cell and potentially intersected by the ray being removed from the scene [S4]. The original single-pass approach causes visible artifacts from many vantage points despite using Existence operators to reduce visibility [S4].

### Mesh and Material Reuse
Optimization technique to improve rendering performance by avoiding the creation of unique mesh and material assets for every individual voxel instance, instead reusing a single handle for all instances [S5, unofficial]. 1. Create a single mesh handle by adding a cube mesh to the assets: `let mesh_handle = meshes.add(Mesh::from(shape::Cube{ size: 1.0 }));` 2. Create a single material handle by adding a standard material to the assets: `let material_handle = materials.add(StandardMaterial { albedo: Color::rgba(1.0, 1.0, 1.0, 1.0), albedo_texture: Some(texture_handle.clone()), ..Default::default() });` 3. Inside the generation loop, spawn PbrBundle entities using the pre-created `mesh_handle` and `material_handle` instead of calling `meshes.add()` and `materials.add()` for each voxel [S5, unofficial].

### Geometry Instancing in GigaVoxels
A technique to instance the same object multiple times with different transformations [S6, unofficial]. The implementation iterates over instances within the rendering kernel without pre-processing the matrix list, using inverse model matrices directly [S6, unofficial]. Iterate over different instances within the kernel performing the rendering, without pre-processing the matrix list [S6, unofficial]. Input: Inverse model matrices. The prototype requires inverse model matrices directly, as they are used within GigaVoxels. The model matrix characteristics guarantee that its inverse exists [S6, unofficial]. Performance degrades with a very large number of objects (e.g., a forest) [S6, unofficial]. Good performance is only achieved with a relatively small number of objects [S6, unofficial]. Rendering a single instance of a torus achieves 10^3 images per second [S6, unofficial]. Rendering 27 instances of the same torus achieves 74 images per second [S6, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** O(V) for the instance buffer (5 floats per voxel), O(P) for the palette texture, where V is the number of voxels and P is the palette size [S1, unofficial].
*   **Setup Time:** O(V) to compute offsets and pack data [S1, unofficial].
*   **Draw Time:** O(1) draw call with instancing, fragment shader cost proportional to visible voxels [S1, unofficial].

**Measured Performance:**
*   Implemented in the VoxelRenderer Android application for rendering .vly voxel models using OpenGL ES 3.0 [S1, unofficial].
*   Specific FPS numbers are not provided for the general method, but related instancing techniques show scalability: GigaVoxels prototype renders 1 torus instance at 10^3 FPS and 27 instances at 74 FPS [S6, unofficial].
*   Sphere impostors for DEM pebbles render 27,000 pebbles at interactive rates with 1.2-1.3 ms CPU overhead per frame [S2, unofficial].

**Scaling:**
*   Scales well with voxel count due to single draw call, limited by fragment shader throughput and instance buffer size [S1, unofficial].
*   Performance degrades with a very large number of objects if per-instance matrix transformations are computed on the GPU without acceleration structures, as seen in GigaVoxels prototype [S6, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Minimal draw calls, efficient memory usage for color data (palette), simple implementation [S1, unofficial].
*   **Limitations:** Limited to uniform cube geometry (unless combined with other techniques), palette texture size limits color variety, coordinate system mismatches require manual handling [S1, unofficial].

**When to Use:**
*   Use for rendering large, static or semi-static voxel models where color variation is limited and can be mapped to a palette [S1, unofficial].
*   Use when CPU overhead for draw calls is a bottleneck [S1, unofficial].

**When Not to Use:**
*   Not given in the sources.

## Background
**Origin:**
The method is implemented in the VoxelRenderer Android application for rendering .vly voxel models using OpenGL ES 3.0 [S1, unofficial]. It builds on the principles of [Voxels rasterized as geometry](27-voxels-rasterized-as-geometry.md) by using instancing to submit voxel data to the graphics pipeline [S1, unofficial].

**History and Development:**
The technique leverages OpenGL ES 3.0 instancing features to render voxel models efficiently [S1, unofficial]. It addresses the inefficiency of rendering each voxel as a separate draw call, which is common in naive implementations [S1, unofficial].

**Where it is used:**
Used in Android applications for rendering voxel models, specifically .vly format [S1, unofficial].

## Sources
[S1] Il-castor/VoxelRenderer, https://github.com/Il-castor/VoxelRenderer, fetched 2026-10-26 (unofficial)
[S2] dhoby-ghaut: GPU rendering for the 3D and 2D views (sphere impostors for pebbles; GPU or accelerated CSG ray tracing), https://github.com/theodoreOnzGit/outram-park-backend/issues/587, fetched 2026-10-26 (unofficial)
[S3] splat-ros/RVizSplat, https://github.com/splat-ros/RVizSplat, fetched 2026-10-27 (unofficial)
[S4] Real-time visualization of Dynamic Unlimited Objects Instancing, https://doi.org/10.24132/csrn.2018.2802.4, fetched 2026-10-26
[S5] How can I draw multiple(10000) cubes in the bevy game engine for my 3D voxel game?, https://stackoverflow.com/questions/66609344/how-can-i-draw-multiple10000-cubes-in-the-bevy-game-engine-for-my-3d-voxel-gam, fetched 2026-10-26 (unofficial)
[S6] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
