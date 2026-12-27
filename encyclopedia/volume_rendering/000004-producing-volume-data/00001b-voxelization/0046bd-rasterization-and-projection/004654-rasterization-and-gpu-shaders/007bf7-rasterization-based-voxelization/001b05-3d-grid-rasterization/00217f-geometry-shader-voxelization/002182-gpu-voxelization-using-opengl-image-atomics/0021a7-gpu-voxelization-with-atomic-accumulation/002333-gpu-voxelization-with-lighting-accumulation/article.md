# GPU Voxelization with Lighting Accumulation

Also called: Light Injection & Opacity Voxelization, Voxelization and storing direct lighting

## Overview
GPU Voxelization with Lighting Accumulation converts scene triangle meshes into a 3D voxel grid to store direct lighting radiance and opacity for later indirect lighting calculations like cone tracing [S1, unofficial][S2, unofficial]. It differs from standard geometry voxelization by projecting primitives onto a 2D surface based on the axis with the largest face area and using hardware conservative rasterization to prevent cracks and gaps [S1, unofficial]. Unlike [GPU Voxelization with Atomic Accumulation](2559-gpu-voxelization-with-atomic-accumulation.md), which uses hardware atomics to resolve race conditions and compute moving averages, this method relies on fragment shader storage without explicit atomic operations [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene triangle meshes, light sources (spotlights, emissive materials), and a target 3D voxel grid [S1, unofficial][S2, unofficial].
*   **Outputs:** A sparse 3D texture where each voxel stores direct lighting radiance and opacity [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Voxel Grid:** Implemented as a sparse 3D texture using the `GL_ARB_sparse_texture` extension [S1, unofficial].
    *   **Layout:** RGBA format [S2, unofficial].
        *   Channels 0-2 (RGB): Encode the light radiance coming from the voxel [S2, unofficial].
        *   Channel 3 (A): Encodes voxel opacity (1.0 for opaque, 0.0 for empty) [S2, unofficial].
    *   **Memory Management:** Chunks of the texture can be enabled or disabled [S1, unofficial]. Enabled chunks consume memory even if they contain no voxels, while disabled chunks consume none [S1, unofficial]. Although only areas with voxels could be enabled, doing so is very slow because sparse 3D textures are not optimized for very small chunk allocations, so it is important not to enable too much of the texture [S1, unofficial].

**Parameters:**
*   **Voxel Type:**
    *   *Isotropic:* Standard voxels sharing data for all faces [S1, unofficial].
    *   *Anisotropic:* Voxels with different data for each face [S1, unofficial]. Increases memory usage sixfold compared to isotropic voxels but allows accurate illumination where light hits only one side of thin objects [S1, unofficial].
*   **Viewport Resolution:** Must exactly match the voxel grid scale so that fragment size matches voxel size [S1, unofficial].

**Steps:**

1.  **Vertex Transformation:**
    *   Use a vertex shader to transform vertex positions into the voxel grid coordinate system [S1, unofficial].
    *   Apply an orthographic projection matrix that captures the entire scene in visible clip-space [S1, unofficial].

2.  **Depth Testing Disable:**
    *   Disable all depth testing before rasterization [S1, unofficial]. This ensures that all primitives, even occluded ones, are processed in the fragment shader [S1, unofficial].

3.  **Geometry Shader Projection:**
    *   Use a geometry shader to project every primitive onto a 2D surface [S1, unofficial].
    *   Determine the axis with the largest face area (greatest "axis shadow") when looking through the camera perspective along one of the axes [S1, unofficial].
    *   Swizzle the X, Y, and Z components and substitute the depth to zero to project the primitive triangle on the 2D surface [S1, unofficial].
    *   This projection maximizes the area and prevents cracks between voxels [S1, unofficial].

4.  **Rasterization:**
    *   Rasterize the transformed primitives [S1, unofficial].
    *   Ensure the viewport resolution exactly matches the voxel grid scale [S1, unofficial].
    *   Enable hardware conservative rasterization via the `GL_CONSERVATIVE_RASTERIZATION_NV` extension [S1, unofficial]. This expands the outer edges of triangle primitives so a fragment is considered covered if any part of it is touched by a primitive, fixing gaps where rendered geometry does not fill voxel fragments fully [S1, unofficial].

5.  **Fragment Shader Processing:**
    *   For every surface, set all intersecting voxels to fully opaque [S2, unofficial].
    *   Calculate direct light information using the Lambertian model [S1, unofficial].
    *   For spotlights, calculate diffuse light using the Lambertian model, light falloff, and shadow maps [S2, unofficial].
    *   Add light emitted by emissive materials into the 3D texture [S2, unofficial].
    *   Store the computed RGBA value into the 3D texture using direct array assignment [S2, unofficial].
    *   Discard fragments (do not write to a conventional 2D render target) [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def distance_sq(a, b):
    return (a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2

def vertex_shader(position, model_matrix, voxel_grid_matrix):
    # Transform vertex positions into the voxel grid coordinate system
    # using an orthographic projection matrix that captures the entire scene
    return voxel_grid_matrix @ model_matrix @ position

def geometry_shader(triangle_vertices):
    # Calculate projected face areas for each axis projection
    v0, v1, v2 = triangle_vertices
    # Area on YZ plane (X-axis projection)
    area_x = abs((v1[1] - v0[1]) * (v2[2] - v0[2]) - (v2[1] - v0[1]) * (v1[2] - v0[2])) / 2.0
    # Area on XZ plane (Y-axis projection)
    area_y = abs((v1[0] - v0[0]) * (v2[2] - v0[2]) - (v2[0] - v0[0]) * (v1[2] - v0[2])) / 2.0
    # Area on XY plane (Z-axis projection)
    area_z = abs((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1])) / 2.0

    # Select axis with largest face area (greatest 'axis shadow')
    if area_x >= area_y and area_x >= area_z:
        axis = 0
    elif area_y >= area_x and area_y >= area_z:
        axis = 1
    else:
        axis = 2

    # Swizzle components and substitute depth to zero
    # Project primitive on 2D surface
    projected = []
    for v in triangle_vertices:
        if axis == 0:
            projected.append([v[1], v[2], 0.0, 1.0])
        elif axis == 1:
            projected.append([v[0], v[2], 0.0, 1.0])
        else:
            projected.append([v[0], v[1], 0.0, 1.0])
    return projected

def fragment_shader(fragment_coords, surface_normal, light_sources, voxel_grid_texture):
    # fragment_coords match voxel grid coordinates due to viewport resolution match
    light_radiance = [0.0, 0.0, 0.0]
    opacity = 1.0

    for light in light_sources:
        if light.type == 'spotlight':
            # Calculate diffuse light using Lambertian model
            diffuse = max(0.0, dot(surface_normal, light.direction)) * light.intensity
            # Include light falloff (inverse square)
            falloff = light.intensity / distance_sq(light.position, fragment_coords)
            # Shadow map lookup: standard depth comparison against light's view space depth [G]
            shadow = 1.0 if fragment_coords in light.shadow_map else 0.0
            light_radiance = [light_radiance[i] + diffuse * falloff * shadow for i in range(3)]
        elif light.type == 'emissive':
            # Add light emitted by emissive materials
            light_radiance = [light_radiance[i] + light.emission_color[i] for i in range(3)]

    output_color = light_radiance + [opacity]
    # Store RGBA value into 3D texture using direct array assignment
    voxel_grid_texture[fragment_coords] = output_color
    return output_color
```

## Subtopics

### [Point Light Voxel Injection](21109-point-light-voxel-injection.md)
Point Light Voxel Injection accumulates point light radiance into a 3D voxel grid by rendering scene geometry to a depth buffer, then dispatching a compute shader that reads voxel albedo/normal/radiance textures and the light's cube depth map to inject lighting data. It differs from standard geometry voxelization by leveraging cube map depth maps for occlusion-aware radiance injection relative to each point light.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Depends on the number of enabled chunks in the sparse 3D texture, where enabled chunks consume memory even if they contain no voxels, while disabled chunks consume none [S1, unofficial]. Anisotropic voxels increase memory usage sixfold compared to isotropic voxels [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:**
    *   Efficient memory usage via sparse textures [S1, unofficial].
    *   Accurate illumination for thin objects using anisotropic voxels [S1, unofficial].
    *   Prevents cracks and gaps through conservative rasterization and smart projection [S1, unofficial].
*   **Limitations:**
    *   Approximates only indirect diffuse lighting, not specular [S2, unofficial].
    *   Sparse textures are not optimized for very small chunks allocated, so enabling only areas with voxels might be slow [S1, unofficial].
    *   Requires specific OpenGL extensions (`GL_ARB_sparse_texture`, `GL_CONSERVATIVE_RASTERIZATION_NV`) [S1, unofficial].
*   **When to use:** When direct lighting needs to be precomputed and stored for later indirect lighting calculations (e.g., cone tracing), and memory efficiency is important [S1, unofficial].
*   **When not to use:** When specular lighting or directional light directionality within the voxel is required [S2, unofficial].

## Background
The technique is used to store direct lighting information for later indirect lighting calculations in real-time voxel cone tracing pipelines [S1, unofficial][S2, unofficial]. It builds on the concept of voxelizing scene geometry to store lighting information, as described in evaluations of voxel cone tracing for real-time applications [S1, unofficial]. The specific implementation details, including the use of sparse textures and conservative rasterization, are derived from NVIDIA Developer articles and practical implementations in projects like GIDemo [S1, unofficial][S2, unofficial].

## Sources
[S1] Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S2] Voxel Cone Tracing - GitHub, https://raw.githubusercontent.com/righier/gidemo/master/report.pdf, fetched 2026-10-27 (unofficial)
