# Proxy-GS Cluster Rasterizer

Also called: RendererRasterClustersLod

## Overview
The Proxy-GS Cluster Rasterizer is a GPU-accelerated rasterization pipeline for clustered 3D primitives that uses Vulkan mesh shaders and compute shaders for traversal and culling [S1, unofficial]. It provides the rendering backend for the Proxy-GS method, which applies unified occlusion priors to structured 3D Gaussian Splatting [S1, unofficial]. It builds on the general principles of [Rasterization and GPU Shaders](11755-rasterization-and-gpu-shaders.md) [G].

## How it works
The method implements a Vulkan-based pipeline where geometry is preprocessed into clusters and rasterized using specialized shaders [S1, unofficial]. The core mechanism involves compiling mesh, fragment, and compute shaders, allocating structured buffers for scene data and traversal, and executing a graphics pipeline that utilizes mesh shaders for primitive generation and compute shaders for spatial traversal [S1, unofficial].

### Inputs and Outputs
- **Inputs**: A proxy mesh (e.g., `.glb` or `.ply`), camera parameters, and configuration flags for cluster size and sorting [S1, unofficial].
- **Outputs**: Rendered depth maps saved as `.npy` files [S1, unofficial].

### Data Structures
The scene data is managed through several Vulkan buffers defined in the `shaderio::SceneBuilding` structure [S1, unofficial]:
- `numRenderInstances`: Number of render instances.
- `maxRenderClusters`: Maximum number of clusters.
- `maxTraversalInfos`: Maximum number of traversal information entries.
- `indirectDispatchGroups`: Dispatch group counts (gridY=1, gridZ=1) [S1, unofficial].
- `renderClusterInfos`: Storage for cluster information.
- `instanceSortKeys` / `instanceSortValues`: Buffers for sorting instances if `USE_SORTING` is enabled [S1, unofficial].
- `traversalGroupInfos`: Buffer for traversal group information if `USE_SEPARATE_GROUPS` is enabled [S1, unofficial].
- `traversalNodeInfos`: Storage buffer for traversal node information [S1, unofficial].

### Parameters
- `CLUSTER_VERTEX_COUNT`: Macro defining the vertex count per cluster, set to `rscene.scene->m_maxClusterVertices` [S1, unofficial].
- `CLUSTER_TRIANGLE_COUNT`: Macro defining the triangle count per cluster, set to `rscene.scene->m_maxClusterTriangles` [S1, unofficial].
- `MESHSHADER_WORKGROUP_SIZE`: Sets the mesh shader workgroup size to 32 [S1, unofficial].
- `USE_SORTING`: Configuration flag to enable instance sort keys and values buffers [S1, unofficial].
- `USE_SEPARATE_GROUPS`: Configuration flag to enable traversal group infos buffer and separate compute shader [S1, unofficial].

### Steps
1. **Shader Compilation**: Compile mesh and fragment shaders with macros for cluster size and features. Compile compute shaders for traversal presort, init, run, groups, and build setup [S1, unofficial].
2. **Buffer Allocation**:
   - Allocate `m_sceneBuildBuffer` for `shaderio::SceneBuilding` struct with storage, uniform, and indirect buffer usage [S1, unofficial].
   - Allocate `m_sceneDataBuffer` for cluster info, sort keys/values, and traversal group infos with 4 or 8 byte alignment [S1, unofficial].
   - Allocate `m_sceneTraversalBuffer` for traversal node infos as a storage buffer [S1, unofficial].
3. **Descriptor Binding**: Bind descriptors for frame UBO, readback SSBO, geometries SSBO, render instances SSBO, scene building SSBO/UBO, HiZ texture, and streaming buffers [S1, unofficial].
4. **Pipeline Creation**:
   - Create pipeline layout with descriptor set layout and push constant range of 4 bytes [S1, unofficial].
   - Create graphics pipeline with mesh and fragment shaders, setting rasterization state for front face and cull mode [S1, unofficial].
5. **Execution**: Dispatch compute shaders for traversal and culling, then execute the graphics pipeline to rasterize the clustered primitives [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for Vulkan buffer usage flags and rasterization states
STORAGE = 0x00000001
UNIFORM = 0x00000002
INDIRECT = 0x00000004
FRONT_FACE_CW = 0
CULL_MODE_BACK = 0x00000001

def compile_shader(source_code, macros=None):
    """Compiles a shader source with optional preprocessor macros."""
    # Source does not specify exact compilation API details [G]
    return {"source": source_code, "macros": macros or {}}

def allocate_buffer(size, usage, alignment=1):
    """Allocates a GPU buffer with specified usage flags and alignment."""
    # Source specifies alignment of 4 or 8 bytes for scene data buffer [S1, unofficial]
    return {"size": size, "usage": usage, "alignment": alignment}

def create_descriptor_set(buffers):
    """Binds buffers to descriptor sets for shader access."""
    # Source lists specific buffers to bind [S1, unofficial]
    return {"buffers": buffers}

def create_pipeline_layout(descriptor_set, push_constant_range_bytes):
    """Creates a pipeline layout with descriptor sets and push constants."""
    return {"descriptor_set": descriptor_set, "push_constant_range": push_constant_range_bytes}

def create_graphics_pipeline(mesh_shader, fragment_shader, rasterization_state, pipeline_layout):
    """Creates the graphics pipeline with mesh and fragment shaders."""
    return {
        "mesh_shader": mesh_shader,
        "fragment_shader": fragment_shader,
        "rasterization_state": rasterization_state,
        "pipeline_layout": pipeline_layout
    }

def dispatch_compute(shader, buffer):
    """Dispatches a compute shader to process the given buffer."""
    # Source lists presort, init, run, groups, build_setup compute shaders [S1, unofficial]
    pass

def bind_pipeline(pipeline):
    """Binds the graphics pipeline for drawing."""
    pass

def bind_descriptor_set(descriptor_set):
    """Binds the descriptor set to the current command buffer."""
    pass

def set_viewport_and_scissor(viewpoint):
    """Sets the viewport and scissor rectangle based on camera parameters."""
    pass

def draw_mesh(mesh, shader):
    """Issues a draw call using the mesh shader for clustered primitives."""
    pass

def readback_buffer(buffer):
    """Reads buffer data back to host memory."""
    return buffer["data"]

def setup_proxy_gs_rasterizer(scene_config):
    # 1. Compile Shaders
    mesh_shader = compile_shader(scene_config.mesh_shader_source, macros={
        "CLUSTER_VERTEX_COUNT": scene_config.max_cluster_vertices,
        "CLUSTER_TRIANGLE_COUNT": scene_config.max_cluster_triangles,
        "MESHSHADER_WORKGROUP_SIZE": 32
    })
    fragment_shader = compile_shader(scene_config.fragment_shader_source)
    compute_shaders = {
        "presort": compile_shader(scene_config.traversal_presort_source),
        "init": compile_shader(scene_config.traversal_init_source),
        "run": compile_shader(scene_config.traversal_run_source),
        "groups": compile_shader(scene_config.traversal_groups_source),
        "build_setup": compile_shader(scene_config.build_setup_source)
    }

    # 2. Allocate Buffers
    m_sceneBuildBuffer = allocate_buffer(
        size=scene_config.scene_building_struct_size,
        usage=STORAGE | UNIFORM | INDIRECT
    )
    m_sceneDataBuffer = allocate_buffer(
        size=scene_config.cluster_and_sort_buffer_size,
        usage=STORAGE,
        alignment=8  # 4 or 8 byte alignment as per source [S1, unofficial]
    )
    m_sceneTraversalBuffer = allocate_buffer(
        size=scene_config.traversal_node_size,
        usage=STORAGE
    )

    # 3. Bind Descriptors
    descriptor_set = create_descriptor_set([
        "frame_ubo", "readback_ssbo", "geometries_ssbo",
        "render_instances_ssbo", "scene_building_ssbo",
        "scene_building_ubo", "hiz_texture", "streaming_buffers"
    ])

    # 4. Create Pipelines
    pipeline_layout = create_pipeline_layout(descriptor_set, push_constant_range_bytes=4)
    graphics_pipeline = create_graphics_pipeline(
        mesh_shader, fragment_shader,
        rasterization_state={
            "front_face": FRONT_FACE_CW,
            "cull_mode": CULL_MODE_BACK
        },
        pipeline_layout=pipeline_layout
    )

    return {
        "mesh_shader": mesh_shader,
        "fragment_shader": fragment_shader,
        "compute_shaders": compute_shaders,
        "buffers": {
            "scene_build": m_sceneBuildBuffer,
            "scene_data": m_sceneDataBuffer,
            "traversal": m_sceneTraversalBuffer
        },
        "pipeline": graphics_pipeline,
        "descriptor_set": descriptor_set
    }

def render_proxy_gs(rasterizer_state, viewpoint_cam, mesh):
    # 5. Execution
    dispatch_compute(rasterizer_state["compute_shaders"]["presort"], rasterizer_state["buffers"]["scene_data"])
    dispatch_compute(rasterizer_state["compute_shaders"]["init"], rasterizer_state["buffers"]["scene_data"])
    dispatch_compute(rasterizer_state["compute_shaders"]["run"], rasterizer_state["buffers"]["scene_data"])
    if rasterizer_state["config"].use_separate_groups:
        dispatch_compute(rasterizer_state["compute_shaders"]["groups"], rasterizer_state["buffers"]["scene_data"])
    dispatch_compute(rasterizer_state["compute_shaders"]["build_setup"], rasterizer_state["buffers"]["scene_data"])

    bind_pipeline(rasterizer_state["pipeline"])
    bind_descriptor_set(rasterizer_state["descriptor_set"])
    set_viewport_and_scissor(viewpoint_cam)
    draw_mesh(mesh, rasterizer_state["mesh_shader"])

    depth_map = readback_buffer(rasterizer_state["buffers"]["readback_ssbo"])
    return depth_map
```

### Edge Cases and Pitfalls
- **DLSS Limitation**: DLSS is not supported in raster mode and is disabled by default [S1, unofficial].
- **Degenerate Input**: The method relies on valid proxy meshes; degenerate triangles or invalid cluster configurations may lead to undefined behavior in the mesh shader [G].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Memory usage scales with the number of render instances, clusters, and traversal nodes allocated in the scene buffers [S1, unofficial].
- **Performance**: The pipeline is optimized for GPU acceleration using Vulkan mesh and compute shaders [S1, unofficial].
- **Strengths**: Configurable shader compilation with macros; Vulkan mesh and compute shader usage for traversal and culling [S1, unofficial].
- **Limitations**: Requires Vulkan support and an NVIDIA RTX-series compute GPU for the Vulkan-CUDA interop backend; DLSS is not supported in raster mode [S1, unofficial].
- **When to Use**: Applications requiring a Vulkan-based rasterization pipeline for clustered 3D primitives in structured 3D Gaussian Splatting workflows [S1, unofficial].
- **When Not to Use**: Systems lacking Vulkan support or NVIDIA RTX GPUs; applications requiring DLSS in raster mode [S1, unofficial].

## Background
The Proxy-GS Cluster Rasterizer was introduced in the paper "Proxy-GS: Unified Occlusion Priors for Training and Inference in Structured 3D Gaussian Splatting" by Gao et al., presented at CVPR 2026 (Oral, Best Paper Candidate) [S1, unofficial]. The method builds upon previous work in structured 3D Gaussian Splatting, such as Octree-GS and Scaffold-GS, and utilizes techniques from NVIDIA's `vk_lod_clusters` sample for cluster-based continuous level of detail rasterization [S1, unofficial]. The rasterizer is part of the Proxy-GS-Vulkan-Cuda-Interop project, which provides a Vulkan backend for rendering proxy meshes in the context of 3D Gaussian Splatting [S1, unofficial].

## Sources
[S1] Visionary-Laboratory/Proxy-GS, https://github.com/Visionary-Laboratory/Proxy-GS, fetched 2026-10-27 (unofficial)
