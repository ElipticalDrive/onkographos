# Voxelisation based model for global illumination

Also called: Unreal Technologies Voxel GI

## Overview
A global illumination technique presented by Unreal Technologies that utilizes a voxel-based scene representation to approximate light transport [S1]. It distinguishes itself by integrating voxelization directly into a deferred rendering pipeline, making it suitable for real-time applications in modern computer games [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D scene geometry [S1].
*   **Output:** Final image with global illumination effects [S1].

**Data Structures:**
*   **Voxel Grid:** A 3D array representing the scene volume instead of a polygon mesh [S1]. Exact resolution, bit-depth, and field layout are not given in the sources [S1].

**Steps:**
1.  **Voxelization:** Convert scene geometry into a 3D voxel grid [S1].
2.  **Deferred Rendering Pipeline:** Apply deferred rendering to the voxel data [S1].
3.  **GPU Tracing & GI Calculation:** Perform lighting calculations and global illumination tracing on the GPU to compute light contributions within the voxel structure [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_gi_pipeline(scene_geometry):
    # Step 1: Voxelize scene geometry into a 3D grid [S1]
    voxel_grid = {} # [G] 3D array mapping coordinates to material/light data
    for mesh in scene_geometry:
        for triangle in mesh.triangles:
            bbox = triangle.bounding_box()
            for x in range(bbox.min_x, bbox.max_x):
                for y in range(bbox.min_y, bbox.max_y):
                    for z in range(bbox.min_z, bbox.max_z):
                        if triangle.intersects_cell(x, y, z):
                            voxel_grid[(x, y, z)] = triangle.material
    # Step 2: Apply deferred rendering pipeline to voxel data [S1]
    g_buffers = {} # [G] Extract position, normal, albedo per voxel
    for coord, mat in voxel_grid.items():
        g_buffers[coord] = (coord, mat.normal, mat.albedo)
    # Step 3: Compute global illumination via GPU tracing [S1]
    # Sources do not specify the exact GI tracing algorithm.
    final_image = {} # [G] Aggregate lighting contributions per pixel
    for pixel in screen_pixels:
        ray = pixel.cast_ray()
        # Sources do not specify the exact GI tracing algorithm.
        final_image[pixel] = integrate_voxel_gi(ray, g_buffers)
    return final_image
```

**Parameters:**
*   Voxel resolution: Not given in the sources [S1].
*   Deferred rendering settings: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   Defining the term "voxel" varies across literature, requiring careful implementation of the voxelization step [S1].

## Subtopics

### [Voxel Model Rendering](22556-voxel-model-rendering.md)
A technique for representing participating media using a voxel grid, separating rendering into two stages: calculating radiance arriving at each voxel from light sources, and solving eye radiance using an illumination model. It sets itself apart from direct ray-tracing methods by discretizing the medium into a voxel structure, allowing efficient pre-calculation of light transport within the volume before final image synthesis.

## Operating characteristics
*   **Performance:** The method can give large performance improvements over CPU methods by utilizing GPU tracing [S1].
*   **Applicability:** The technology is described as ready for modern computer games [S1].
*   **Limitations:** Specific memory complexity, scaling behavior, and measured performance metrics are not given in the sources [S1].

## Background
The technique was presented by Unreal Technologies [S1]. It is part of the evolving field of voxel-based image synthesis, which is predicted to become common on average computer screens [S1]. The approach is situated within the broader context of modern lighting trends aiming for realistic scene illumination [S1]. Other papers also approach modern lighting using voxel-based technology [S1].

## Sources
[S1] Simplified voxel based visualization, https://ojs.uni-miskolc.hu/index.php/psaie/article/view/3824, fetched 2026-10-31
