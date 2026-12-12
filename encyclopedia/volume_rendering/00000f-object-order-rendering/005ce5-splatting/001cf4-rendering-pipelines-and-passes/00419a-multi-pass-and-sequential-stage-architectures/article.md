# Multi-Pass and Sequential Stage Architectures
## Overview
Multi-pass and sequential stage architectures decompose volume rendering into distinct, ordered computational phases to manage complexity, memory bandwidth, or specific visual effects that cannot be achieved in a single rasterization pass [G]. Unlike single-pass splatting or ray-marching methods, these architectures explicitly separate data traversal, shading, compositing, or post-processing into separate GPU passes, often utilizing intermediate Framebuffer Objects (FBOs) or fragment lists [S1, unofficial][S2]. They are chosen when the rendering workload requires decoupling geometry processing from shading logic, managing complex fragment storage for accurate transparency, or integrating screen-space effects like ambient occlusion [S1, unofficial][S2].

## Shared principles
The family shares the fundamental mechanism of decomposing the rendering workload into sequential, ordered stages that communicate via intermediate buffers or lists [G]. Each stage performs a specific transformation or accumulation step, allowing complex lighting, transparency, and post-processing effects to be computed without re-rasterizing geometry or recomputing ray samples [G]. Common implementation patterns include:
1. **Stage Separation:** Geometry traversal, shading, compositing, and post-processing are isolated into distinct shader programs or pipeline states [S1, unofficial][S3].
2. **Intermediate Storage:** Results are written to dedicated buffers (e.g., FBOs, fragment lists, or texture arrays) and read back in subsequent passes [S1, unofficial][S3].
3. **Sequential Execution:** Passes execute in a strict order, with later stages depending on the accumulated or filtered data from earlier stages [S4, unofficial].
4. **Hardware Utilization:** Stages leverage GPU rasterization pipelines, z-buffers, and parallel fragment processing to maintain real-time performance [S5].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def execute_multi_pass_pipeline(stages, buffers):
    """
    Executes a sequence of rendering passes, writing intermediate results
    to dedicated buffers and synchronizing memory between stages.
    """
    for stage in stages:
        bind_framebuffer(stage.output_buffer)
        clear_buffer(stage.output_buffer)
        stage.shader_program.bind()
        stage.shader_program.set_uniforms(stage.uniforms)
        if stage.requires_geometry:
            draw_geometry(stage.geometry)
        else:
            draw_fullscreen_quad()
        unbind_framebuffer()
        # Memory barrier ensures subsequent stages see written data
        sync_memory(stage.output_buffer)
```

## Subtopics

### [Volume Rendering Pipeline](1318-volume-rendering-pipeline.md)
A standard implementation structure for direct volume rendering that processes scalar field data through a sequence of stages to produce a 2D image without fitting geometric primitives. It solves the problem of visualizing 3D volumetric data by discretizing the continuous volume rendering integral along light rays, mapping scalar values to optical properties, and compositing the results. What sets it apart from its siblings, such as the [Fragment List-Based Rendering Pipeline](3488-fragment-list-based-rendering-pipeline.md) or the [Deferred Rendering Pipeline](10584-deferred-rendering-pipeline.md), is its explicit separation of classification (opacity assignment) and shading (color assignment) into distinct, often parallel, steps before ray casting, allowing for independent control of surface appearance and transparency.

### [Fragment List-Based Rendering Pipeline](3488-fragment-list-based-rendering-pipeline.md)
A multi-pass architecture for real-time smoke volume rendering that processes geometry through four distinct stages to store per-pixel fragment data in GPU memory structures. It is chosen to maintain high accuracy and circumvent the self-intersection and global intersection problems inherent in raytracing approaches. Unlike the [Volume Rendering Pipeline](1318-volume-rendering-pipeline.md) which typically evaluates rays directly, or the [Deferred Rendering Pipeline](10584-deferred-rendering-pipeline.md) which separates shading from geometry, this method explicitly decouples fragment construction and insertion from their final evaluation to manage complex storage requirements.

### [Deferred Rendering Pipeline](10584-deferred-rendering-pipeline.md)
A multi-pass deferred rendering sequence that computes depth, position/normal, materials, filtered normals, shadows, SSAO, blurred AO, and final shading in separate framebuffer objects. It sets itself apart from the [Volume Rendering Pipeline](1318-volume-rendering-pipeline.md) by decoupling geometry traversal from shading logic, and from the [Fragment List-Based Rendering Pipeline](3488-fragment-list-based-rendering-pipeline.md) by relying on screen-space post-processing for effects like ambient occlusion rather than explicit fragment lists.

### Eye/Light/Composite Pass Pipeline
- **Definition:** Renders volumetric data in three sequential passes: eye pass (direct lighting/color), light pass (opacity accumulation for shadows), and composite pass (blends results) [S1, unofficial].
- **Steps:**
    1. **Eye pass:** Render volume to `m_eyeBuffer` with direct lighting, using `m_eyePipeline` and `m_eyeSet` [S1, unofficial].
    2. **Light pass:** Accumulate opacity into `m_lightBuffer` using `m_lightPipeline` and `m_volSet`, transitioning layout from `ColorAttachmentOptimal` to `ShaderReadOnlyOptimal` [S1, unofficial].
    3. **Composite pass:** Bind `m_compositePipeline` and `m_compSet`, draw 3 triangles (full-screen quad) using `m_eyeBuffer` as a sampled texture [S1, unofficial].
- **Layout:** Buffers include `m_eyeBuffer` (eye pass output), `m_lightBuffer` (light pass opacity accumulation), `m_volumeTex` (3D volume data, R8G8Unorm), and `m_tfTex` (transfer function) [S1, unofficial].

### Jrender Rendering Pipeline
- **Definition:** A modular differentiable rendering pipeline containing four stages: vertex processing, rasterization, fragment shading, and post-processing [S2].
- **Steps:** Supports various rasterization algorithms and shading models through efficient interpolation between Jittor and CUDA [S2].
- **Usage:** Supports surface rendering for 3D meshes and volume rendering for 3D volumes. Supports PBR materials and shading effects such as soft shadows, ambient occlusions, subsurface scattering, and global illumination [S2].

### Label Pass
- **Definition:** A pass that renders scene labels into the framebuffer produced by the previous pass, utilizing existing depth information for depth testing [S3].
- **Steps:** Render all labels into the framebuffer from the previous pass [S3].
- **Pitfall:** Depth testing can be enabled for labels because the framebuffer still contains depth information from previous passes [S3].

### Historical Order Overlap
- **Definition:** A method using historical order to overlap stages [S4, unofficial].
- **Steps:** Reuses previously computed order to avoid sorting every list from scratch, locally reordering previous frame’s lists to reduce sorting work and list storage [S4, unofficial].

### DepthCube Rendering Pipeline
- **Definition:** A GPU-accelerated rendering method for multiplanar volumetric displays that maps Cartesian geometry to the GPU, leverages the GPU z-buffer for per-pixel depth, and projects synchronized 2D slices onto a stack of liquid crystal panels [S5].
- **Steps:**
    1. Render scene to GPU frame buffer using 3D texture maps, vertex/fragment shaders, and multiple passes [S5].
    2. Read rendered frame buffer contents back to main memory [S5].
    3. Transfer data to DepthCube via API or GLInterceptor [S5].
    4. High-speed digital projector illuminates successive planar regions of the multiplanar optical element (MOE) [S5].
    5. MOE driver synchronizes projector to the single light-scattering panel at the target depth [S5].
    6. Process repeats 50 times per second in noninterlaced mode [S5].
- **Parameters:** Frame rate: 50 Hz in noninterlaced mode. Resolution: 1,024 × 768 × 20 voxels. Color depth: 15-bit per voxel. Update rate: <15 Hz for images containing single 3D surfaces [S5].
- **Layout:** Dual-volume buffer in computer subsystem holds sequence; digital projector relays sequence into MOE; each relayed image corresponds to single liquid crystal panel [S5].

## Background
Multi-pass rendering in volume visualization evolved to handle complex lighting and transparency effects that single-pass rasterization could not efficiently support [G]. Early direct volume rendering methods established the separation of opacity and color assignment to improve visual fidelity [G]. As GPU architectures advanced, fragment list-based approaches emerged to handle complex smoke and fire simulations by decoupling fragment storage from evaluation, addressing issues like self-intersection in ray-tracing [S1, unofficial]. Deferred rendering techniques were adapted for volume rendering to integrate screen-space effects like ambient occlusion and shadows without the performance penalty of explicit ray casting [S1, unofficial]. The rise of differentiable rendering has further refined these pipelines, allowing for gradient computation through the entire multi-stage process for applications in computer vision and optimization [S2]. Modern implementations also leverage historical order overlap to reduce sorting overhead in tile-based splatting pipelines [S4, unofficial], and specialized hardware pipelines like DepthCube utilize multi-pass GPU rendering to drive multiplanar volumetric displays at 50 Hz [S5].

## Sources
[S1] sho3la/GPUGemsVolumeRendering, https://github.com/sho3la/GPUGemsVolumeRendering, fetched 2026-10-26 (unofficial)
[S2] Jrender: An efficient differentiable rendering library based on Jittor, https://www.sciencedirect.com/science/article/pii/S1524070323000322?via%3Dihub, fetched 2026-11-01
[S3] Rendering, https://met3d.readthedocs.io/en/latest/05_developer_manual/04_rendering/index.html, fetched 2026-10-27
[S4] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
[S5] Volumetric 3D displays and application infrastructure, https://doi.org/10.1109/mc.2005.276, fetched 2026-11-01
