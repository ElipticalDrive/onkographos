# Proxy-GS Cluster Rasterizer

Also called: RendererRasterClustersLod

## Overview
The Proxy-GS Cluster Rasterizer is a GPU-accelerated rasterization pipeline for clustered 3D primitives using Vulkan mesh shaders and compute shaders for traversal and culling [S1, unofficial]. It differs from standard rasterization by employing a cluster-based traversal mechanism to handle Level of Detail structures efficiently, building on the general principles of [Rasterization and GPU Shaders](11755-rasterization-and-gpu-shaders.md) [S1, unofficial].

## How it works
### Inputs and Outputs
Inputs include scene geometry, camera parameters, and configuration flags for cluster size and traversal features [S1, unofficial]. Outputs are rendered image buffers and depth maps [S1, unofficial].

### Data Structures
The core data management relies on the `shaderio::SceneBuilding` structure, which aggregates scene state into a single buffer object allocated as `m_sceneBuildBuffer` with storage, uniform, and indirect buffer usage [S1, unofficial]. Its layout contains `numRenderInstances`, `maxRenderClusters`, `maxTraversalInfos`, `indirectDispatchGroups` (gridY=1, gridZ=1), `renderClusterInfos`, `instanceSortKeys`, `instanceSortValues`, `traversalGroupInfos`, and `traversalNodeInfos` [S1, unofficial]. Additional buffers include `m_sceneDataBuffer` for cluster info, sort keys/values, and traversal group infos, and `m_sceneTraversalBuffer` for traversal node infos as a storage buffer [S1, unofficial].

### Parameters
The behavior is controlled by compile-time macros and configuration flags [S1, unofficial]. `CLUSTER_VERTEX_COUNT` macro defines the vertex count per cluster, set to `rscene.scene->m_maxClusterVertices` [S1, unofficial]. `CLUSTER_TRIANGLE_COUNT` macro defines the triangle count per cluster, set to `rscene.scene->m_maxClusterTriangles` [S1, unofficial]. `MESHSHADER_WORKGROUP_SIZE` macro sets the mesh shader workgroup size to 32 [S1, unofficial]. `USE_SORTING` config flag enables instance sort keys and values buffers [S1, unofficial]. `USE_SEPARATE_GROUPS` config flag enables traversal group infos buffer and separate compute shader [S1, unofficial].

### Steps
1. Compile mesh and fragment shaders with macros for cluster size and features [S1, unofficial].
2. Compile compute shaders for traversal presort, init, run, groups, and build setup [S1, unofficial].
3. Allocate `m_sceneBuildBuffer` for `shaderio::SceneBuilding` struct [S1, unofficial].
4. Allocate `m_sceneDataBuffer` for cluster info, sort keys/values, and traversal group infos [S1, unofficial].
5. Allocate `m_sceneTraversalBuffer` for traversal node infos [S1, unofficial].
6. Bind descriptors for frame UBO, readback SSBO, geometries SSBO, render instances SSBO, scene building SSBO/UBO, HiZ texture, and streaming buffers [S1, unofficial].
7. Create pipeline layout with descriptor set layout and push constant range of 4 bytes [S1, unofficial].
8. Create graphics pipeline with mesh and fragment shaders, setting rasterization state for front face and cull mode [S1, unofficial].
9. Execute the graphics pipeline to render the clusters [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_proxy_gs_rasterizer(scene_config):
    cluster_vertex_count = scene_config.max_cluster_vertices
    cluster_triangle_count = scene_config.max_cluster_triangles
    meshshader_workgroup_size = 32
    use_sorting = scene_config.enable_instance_sorting
    use_separate_groups = scene_config.enable_separate_traversal_groups

    # 1. Compile mesh and fragment shaders with macros
    mesh_shader = compile_shader('mesh_shader.comp', macros={
        'CLUSTER_VERTEX_COUNT': cluster_vertex_count,
        'CLUSTER_TRIANGLE_COUNT': cluster_triangle_count,
        'MESHSHADER_WORKGROUP_SIZE': meshshader_workgroup_size
    })
    fragment_shader = compile_shader('fragment_shader.frag')

    # 2. Compile compute shaders for traversal
    compute_shaders = [
        compile_shader('traversal_presort.comp'),
        compile_shader('traversal_init.comp'),
        compile_shader('traversal_run.comp'),
        compile_shader('traversal_groups.comp'),
        compile_shader('traversal_build_setup.comp')
    ]

    # 3. Allocate m_sceneBuildBuffer
    m_scene_build_buffer = allocate_buffer(
        size=calculate_struct_size('shaderio::SceneBuilding'),
        usage=STORAGE_BUFFER | UNIFORM_BUFFER | INDIRECT_BUFFER
    )

    # 4. Allocate m_sceneDataBuffer
    m_scene_data_buffer = allocate_buffer(
        size=calculate_cluster_and_sort_size(scene_config),
        usage=STORAGE_BUFFER
    )

    # 5. Allocate m_sceneTraversalBuffer
    m_scene_traversal_buffer = allocate_buffer(
        size=calculate_traversal_node_size(scene_config),
        usage=STORAGE_BUFFER
    )

    # 6. Bind descriptors
    descriptor_set = create_descriptor_set()
    descriptor_set.bind(
        frame_ubo=bind_ubo(scene_config.frame_data),
        readback_ssbo=bind_ssbo(m_scene_build_buffer),
        geometries_ssbo=bind_ssbo(scene_config.geometries),
        render_instances_ssbo=bind_ssbo(scene_config.instances),
        scene_building_ssbo=bind_ssbo(m_scene_build_buffer),
        scene_building_ubo=bind_ubo(scene_config.scene_uniforms),
        hiz_texture=bind_texture(scene_config.hiz_texture),
        streaming_buffers=bind_ssbo(scene_config.streaming_data)
    )

    # 7. Create pipeline layout
    pipeline_layout = create_pipeline_layout(
        descriptor_set_layout=descriptor_set.layout,
        push_constant_range=4
    )

    # 8. Create graphics pipeline
    graphics_pipeline = create_graphics_pipeline(
        mesh_shader=mesh_shader,
        fragment_shader=fragment_shader,
        pipeline_layout=pipeline_layout,
        rasterization_state=RasterizationState(
            front_face=COUNTER_CLOCKWISE,
            cull_mode=BACK_BIT
        )
    )

    return {
        'pipeline': graphics_pipeline,
        'buffers': {
            'scene_build': m_scene_build_buffer,
            'scene_data': m_scene_data_buffer,
            'traversal': m_scene_traversal_buffer
        },
        'config': {
            'use_sorting': use_sorting,
            'use_separate_groups': use_separate_groups
        },
        'compute_shaders': compute_shaders
    }

def render_frame(rasterizer_state, camera, scene_data):
    # Update scene build buffer with current frame data
    update_buffer(rasterizer_state['buffers']['scene_build'], scene_data)

    # Dispatch compute shaders if separate groups are enabled
    if rasterizer_state['config']['use_separate_groups']:
        dispatch_compute(rasterizer_state['compute_shaders'][2])

    # Bind pipeline and descriptors
    bind_pipeline(rasterizer_state['pipeline'])
    bind_descriptor_set(rasterizer_state['pipeline'], rasterizer_state['descriptor_set'])

    # 9. Execute graphics pipeline
    draw_mesh_indirect()

# Standard helper definitions for valid Python execution
def compile_shader(path, macros=None): return {'path': path, 'macros': macros}
def allocate_buffer(size, usage): return {'size': size, 'usage': usage}
def calculate_struct_size(name): return 0
def calculate_cluster_and_sort_size(cfg): return 0
def calculate_traversal_node_size(cfg): return 0
def create_descriptor_set(): return {'layout': {}}
def bind_ubo(data): return data
def bind_ssbo(buffer): return buffer
def bind_texture(tex): return tex
def create_pipeline_layout(descriptor_set_layout, push_constant_range): return {'layout': descriptor_set_layout, 'push_constant': push_constant_range}
def create_graphics_pipeline(mesh_shader, fragment_shader, pipeline_layout, rasterization_state): return {'shaders': [mesh_shader, fragment_shader], 'layout': pipeline_layout, 'rasterization': rasterization_state}
def update_buffer(buffer, data): pass
def dispatch_compute(shader): pass
def bind_pipeline(pipeline): pass
def bind_descriptor_set(pipeline, descriptor_set): pass
def draw_mesh_indirect(): pass

STORAGE_BUFFER = 1
UNIFORM_BUFFER = 2
INDIRECT_BUFFER = 4
COUNTER_CLOCKWISE = 0
BACK_BIT = 1
```

### Edge Cases and Pitfalls
DLSS is not supported in raster mode and is disabled by default [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Measured Performance**: Not given in the sources [S1, unofficial].
*   **Strengths**: Enables real-time rendering of structured 3D Gaussians with LOD support via cluster-based culling [S1, unofficial]. Integrates with Vulkan for low-level GPU control [S1, unofficial].
*   **Limitations**: Requires specific Vulkan extensions and shader compilation [S1, unofficial]. DLSS is incompatible with the raster mode [S1, unofficial].
*   **When to use**: When rendering large-scale structured 3D Gaussian scenes with LOD requirements on compatible NVIDIA hardware using Vulkan [S1, unofficial].
*   **When not to use**: When DLSS is required [S1, unofficial].

## Background
The Proxy-GS Cluster Rasterizer is part of the Proxy-GS project, which was presented as a CVPR 2026 Oral and Best Paper Candidate [S1, unofficial]. The paper "Proxy-GS: Unified Occlusion Priors for Training and Inference in Structured 3D Gaussian Splatting" by Gao et al. (2025) introduces the method as a unified approach for training and inference [S1, unofficial]. The project builds upon previous works including Octree-GS, Scaffold-GS, and 3D Gaussian Splatting, and utilizes the `vk_lod_clusters` sample from NVIDIA for cluster-based LOD rasterization [S1, unofficial].

## Sources
[S1] Visionary-Laboratory/Proxy-GS, https://github.com/Visionary-Laboratory/Proxy-GS, fetched 2026-10-27 (unofficial)
