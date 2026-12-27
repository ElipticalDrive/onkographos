# Forward Rendering Pipeline Integration

Also called: Opaque-to-transparent pass insertion

## Overview
Forward Rendering Pipeline Integration incorporates voxel-based global illumination into a standard forward rendering pipeline by inserting dedicated rendering passes between the opaque and transparent geometry passes [S1]. It solves the problem of integrating volumetric lighting data into existing mesh-based renderers without requiring a full deferred rendering architecture [S1]. It is distinguished by its seamless integration with mesh rendering, enabling developers to mix voxel and mesh representations for different objects within the same scene [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Opaque voxel geometry data, camera matrices, and standard forward rendering state (lighting parameters, material properties) [G].
*   **Outputs:** A final color buffer containing both mesh and voxel contributions [G].

**Data Structures:**
*   **Voxel Volume:** Stored as a sparse structure (e.g., chunks) managed via a streaming factor to control active memory [S1].
*   **Render Passes:** The pipeline executes in three sequential stages: an opaque mesh pass, inserted voxel lighting pass(es), and a transparent mesh pass [S1].

**Steps:**
1.  **Execute Opaque Mesh Pass:** Render all opaque mesh geometry to the color buffer using standard forward shading [G].
2.  **Insert Voxel Passes:** Execute one or more rendering passes dedicated to processing voxel data between the opaque and transparent passes [S1].
3.  **Process Voxel Data:** For each active chunk, perform shading and classification calculations by examining only a small surrounding area, which allows parallel execution [S2].
4.  **Blend Voxel Lighting:** Blend the voxel results into the existing color buffer while respecting the depth buffer state established by the opaque pass [G].
5.  **Execute Transparent Mesh Pass:** Render transparent mesh geometry [G].

**Parameters:**
*   **Streaming Factor:** Controls the trade-off between visual quality and performance by determining how many chunks are loaded into active memory. Typical values range from 1.2 to 2.4 [S1].

**Edge Cases and Pitfalls:**
*   **Transparency:** Transparent voxels are not supported by this method; transparent objects such as rivers or windows must be rendered as substitute meshes [S1].
*   **Ordering:** Care must be taken to ensure the voxel lighting pass does not overwrite depth information incorrectly, as it runs after the opaque pass but before the transparent pass [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_rendering_pipeline_integration(scene, camera, streaming_factor):
    # 1. Opaque Mesh Pass
    for mesh in scene.opaque_meshes:
        rasterize(mesh, camera)
        
    # 2. Inserted Voxel Passes
    active_chunks = []
    for chunk in scene.voxel_volume.chunks:
        if is_in_frustum(chunk.bounding_box, camera) and chunk.is_loaded(streaming_factor):
            active_chunks.append(chunk)
            
    for chunk in active_chunks:
        # Examine small surrounding area for shading/classification [S2]
        shading_result = compute_voxel_shading(chunk, camera)
        blend_voxel_lighting(shading_result, camera)
        
    # 3. Transparent Mesh Pass
    for mesh in scene.transparent_meshes:
        rasterize(mesh, camera)

def rasterize(mesh, camera):
    # Standard forward shading rasterization
    pass

def is_in_frustum(box, camera):
    # Standard frustum culling
    pass

def is_loaded(chunk, streaming_factor):
    # Determine if chunk is in active memory based on streaming factor
    pass

def compute_voxel_shading(chunk, camera):
    # Parallel shading and classification for a small surrounding area
    pass

def blend_voxel_lighting(result, camera):
    # Blend into color buffer respecting depth state
    pass
```

## Subtopics

### [Deferred VXGI Pipeline](19198-deferred-vxgi-pipeline.md)
The Deferred VXGI Pipeline is a deferred rendering implementation for Unity's Scriptable Render Pipeline (SRP) that integrates voxel-based global illumination (VXGI) lighting passes. It differs from forward rendering approaches by decoupling the geometry shading (G-buffer creation) from the lighting computation, allowing multiple lighting passes (emission, direct, indirect diffuse, indirect specular) to be executed against a pre-computed voxel volume. This method builds on [Forward Rendering Pipeline Integration](13975-basic-opaque-voxel-rendering-pipeline.md) by shifting the lighting calculation to a deferred stage, which is particularly beneficial for scenes with many dynamic lights or complex indirect illumination requirements.

## Operating characteristics
*   **Time Complexity:** Object-order methods offer good render times compared to image-order (backward mapping) techniques, which are slower due to pixel-by-pixel evaluation [S2]. Exact complexity depends on the number of active voxels/chunks [G].
*   **Memory Complexity:** Depends on the sparse voxel structure and the streaming factor [S1].
*   **Performance:** Increasing resolution increases frame time. In the San Miguel scene, frame time increases from 52.79 ms at 4K to 185.21 ms at 8K, 645.69 ms at 16K, and 2217.07 ms at 32K [S1]. Visual quality (SSIM) decreases as the streaming factor decreases (e.g., SSIM drops from 0.924 to 0.694 as the streaming factor decreases from 2.4 to 1.2 at 8K resolution) [S1].
*   **Strengths:** Good render time with average to good picture quality; seamless integration with mesh rendering [S1, S2].
*   **Limitations:** Does not support transparent voxels; limited to forward rendering constraints [S1].
*   **When to use:** When integrating voxel lighting into an existing forward rendering pipeline is required, and transparent voxels are not needed [S1].
*   **When not to use:** When complex indirect illumination with many dynamic lights is required (deferred is better) or when transparent voxel effects are necessary [S1].

## Background
Object-order rendering, also known as forward mapping, reverses the direction of image-order techniques by projecting data in a forward direction [S2]. This approach allows for parallel execution because only a small surrounding area around a voxel needs to be examined for shading and classification calculations [S2]. Applications of this method include shear-warp and splatting [S2]. The specific integration into forward rendering pipelines for VXGI is detailed in the Aokana framework [S1].

## Sources
[S1] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
[S2] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
