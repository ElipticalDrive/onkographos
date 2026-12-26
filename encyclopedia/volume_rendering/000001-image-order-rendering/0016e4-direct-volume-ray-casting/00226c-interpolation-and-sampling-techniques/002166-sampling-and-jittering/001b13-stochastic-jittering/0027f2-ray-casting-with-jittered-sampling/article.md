# Ray Casting with Jittered Sampling

Also called: Jittered Sampling Volume Rendering

## Overview
Ray Casting with Jittered Sampling is a direct volume rendering technique that casts rays through a 3D voxel grid and accumulates color and opacity along the ray path [S1, unofficial]. It distinguishes itself from uniform ray sampling by perturbing sample positions with a pre-computed 2D jitter texture to break up regular grid patterns and reduce aliasing artifacts [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   3D Voxel Data Texture: Stores voxel colors and opacities [S1, unofficial].
*   Camera parameters: Projection matrix, ModelView matrix, and camera position [S1, unofficial].
*   Volume parameters: Bounding box extents, translation, and scale [S1, unofficial].
*   Rendering parameters: Number of samples per ray, ray step size, and a lighting computation flag [S1, unofficial].
*   Jitter Texture: A 2D texture storing pre-computed jitter offsets [S1, unofficial].
*   Screen dimensions: Pixel width and height [G].

**Outputs:**
*   Color buffer: Accumulated RGBA color per pixel [S1, unofficial].

### Data Structures

**Voxel Data Texture (`textureIDs[0]`)**
*   **Target:** `GL_TEXTURE_3D` [S1, unofficial].
*   **Format:** `GL_RGBA32F` for floating-point data, `GL_RGBA8` for unsigned byte data, or `GL_COMPRESSED_RGBA_S3TC_DXT5_EXT` if the uncompressed size exceeds 1GB [S1, unofficial].
*   **Content:** Voxel colors and opacities [S1, unofficial].

**Jitter Texture (`textureIDs[1]`)**
*   **Target:** 2D texture [S1, unofficial].
*   **Size:** 32x32 pixels [S1, unofficial].
*   **Content:** 2D jitter offset vectors for sampling [S1, unofficial].

**Geometry**
*   **Structure:** Bounding box composed of 6 faces (front, back, left, right, top, bottom) [S1, unofficial].
*   **Primitive:** `GL_QUADS` [S1, unofficial].
*   **Vertices:** 4 vertices per face, defined by bounding box corners ($x_{min/max}, y_{min/max}, z_{min/max}$) [S1, unofficial].

### Parameters

*   **$N_{samples}$ (`m_numSamples`):** Number of samples per ray.
    *   If voxel count is 0: $N_{samples} = \sqrt{dim_X^2 + dim_Y^2 + dim_Z^2} + 2$ [S1, unofficial].
    *   Clamped to a minimum of 32 [S1, unofficial].
*   **$JitterTexSize$:** Resolution of the jitter texture. Fixed at 32x32 [S1, unofficial].
*   **$RayStepSize$:** Distance between samples along the ray.
    *   Formula: $RayStepSize = \frac{\sqrt{3.0}}{N_{samples}}$ [S1, unofficial].
    *   Normalizes the step size relative to the diagonal of the unit cube [S1, unofficial].
*   **$VolTranslation$:** Bounding box center [S1, unofficial].
*   **$VolScale$:** Bounding box dimensions [S1, unofficial].
*   **$VolExtentMin/Max$:** Bounding box minimum and maximum coordinates [S1, unofficial].

### Algorithm Steps

1.  **Coordinate Transformation Setup:**
    *   Normalize the volume bounding box to a unit cube for shader calculations [S1, unofficial].
    *   Transform $VolExtentMin$, $VolExtentMax$, $CameraPosition$, and $LightPosition$ into this local space using:
        $$coord_{local} = \frac{coord_{world} - VolTranslation}{VolScale} + 0.5$$
        [S1, unofficial]

2.  **Near Plane Pass:**
    *   Draw a near plane quad using a separate shader program (`s_pCameraNearPlaneProg`) [S1, unofficial].
    *   Pass the same transformation matrices and parameters as the main ray caster [S1, unofficial].

3.  **Stencil Test Setup:**
    *   Enable the stencil test [S1, unofficial].
    *   Set the function to `GL_EQUAL` with a reference value of 0 [S1, unofficial].
    *   Set the operation on pass to `GL_INCR` [S1, unofficial].
    *   This ensures only one pixel modifies the color buffer per fragment [S1, unofficial].

4.  **Blending Setup:**
    *   Enable alpha blending [S1, unofficial].
    *   Set blend factors to `GL_ONE` and `GL_ONE_MINUS_SRC_ALPHA` [S1, unofficial].

5.  **Ray Casting Shader Execution:**
    *   For each pixel, cast a ray through the volume [S1, unofficial].
    *   Sample the 3D voxel texture along the ray path [S1, unofficial].
    *   Apply jitter offsets from the 2D jitter texture to sample positions to reduce aliasing [S1, unofficial].
    *   Accumulate color and opacity along the ray using front-to-back compositing [S1, unofficial].
    *   Optionally compute lighting if the `ComputeLighting` flag is set [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def transform_to_local(coord, vol_translation, vol_scale):
    """Transforms world coordinates to local unit cube space."""
    return [(c - t) / s + 0.5 for c, t, s in zip(coord, vol_translation, vol_scale)]

def generate_ray_direction(u, v, width, height, proj_matrix, model_view_matrix, camera_pos):
    """Computes the ray direction in local space from screen coordinates."""
    # Map screen coordinates to normalized device coordinates (-1 to 1)
    ndc_x = (2.0 * u) / width - 1.0
    ndc_y = (2.0 * v) / height - 1.0
    # Unproject through inverse projection and model-view matrices to get direction
    # Simplified standard unprojection for pseudocode completeness
    ray_dir = [ndc_x, ndc_y, -1.0]
    ray_dir = normalize(ray_dir)
    return ray_dir

def normalize(v):
    """Normalizes a 3D vector."""
    length = math.sqrt(sum(x * x for x in v))
    return [x / length for x in v]

def sample_3d_texture(voxel_texture, pos, texture_dims):
    """Samples the 3D voxel texture with clamped integer indices."""
    x = max(0.0, min(1.0, pos[0]))
    y = max(0.0, min(1.0, pos[1]))
    z = max(0.0, min(1.0, pos[2]))
    # Convert normalized coordinates to integer indices
    ix = int(x * (texture_dims[0] - 1))
    iy = int(y * (texture_dims[1] - 1))
    iz = int(z * (texture_dims[2] - 1))
    # Clamp indices to valid range
    ix = max(0, min(texture_dims[0] - 1, ix))
    iy = max(0, min(texture_dims[1] - 1, iy))
    iz = max(0, min(texture_dims[2] - 1, iz))
    return voxel_texture[ix][iy][iz]

def jittered_volume_ray_casting(camera_pos, proj_matrix, model_view_matrix,
                                voxel_texture, jitter_texture, jitter_tex_size,
                                vol_translation, vol_scale, vol_extent_min, vol_extent_max,
                                light_pos, compute_lighting, num_samples, width, height, texture_dims):
    """Main ray casting loop for jittered volume rendering."""
    # 1. Coordinate Transformation
    local_extent_min = transform_to_local(vol_extent_min, vol_translation, vol_scale)
    local_extent_max = transform_to_local(vol_extent_max, vol_translation, vol_scale)
    local_camera_pos = transform_to_local(camera_pos, vol_translation, vol_scale)
    local_light_pos = transform_to_local(light_pos, vol_translation, vol_scale)
    
    # 2. Setup Rendering State
    stencil_enabled = True
    stencil_func = "EQUAL"
    stencil_ref = 0
    stencil_op_pass = "INCR"
    blend_enabled = True
    blend_src = "ONE"
    blend_dst = "ONE_MINUS_SRC_ALPHA"
    
    # 3. Near Plane Pass
    # Draw near plane quad using s_pCameraNearPlaneProg with transformed matrices
    
    # 4. Ray Casting Loop
    ray_step_size = math.sqrt(3.0) / num_samples
    frame_results = []
    
    for v in range(height):
        for u in range(width):
            ray_dir = generate_ray_direction(u, v, width, height, proj_matrix, model_view_matrix, local_camera_pos)
            ray_dir = normalize(ray_dir)
            
            acc_color = [0.0, 0.0, 0.0, 0.0]
            acc_opacity = 0.0
            
            jitter_offset = jitter_texture[u % jitter_tex_size][v % jitter_tex_size]
            
            for step_idx in range(num_samples):
                t = (step_idx + jitter_offset) * ray_step_size
                sample_pos = [local_camera_pos[d] + ray_dir[d] * t for d in range(3)]
                
                if all(local_extent_min[d] <= sample_pos[d] <= local_extent_max[d] for d in range(3)):
                    voxel_color = sample_3d_texture(voxel_texture, sample_pos, texture_dims)
                    voxel_opacity = voxel_color[3]
                    
                    weight = voxel_opacity * (1.0 - acc_opacity)
                    acc_color[0] += voxel_color[0] * weight
                    acc_color[1] += voxel_color[1] * weight
                    acc_color[2] += voxel_color[2] * weight
                    acc_color[3] += voxel_color[3] * weight
                    acc_opacity += weight
                    
                    if acc_opacity >= 1.0:
                        break
            
            frame_results.append(acc_color)
            
    return frame_results
```

### Edge Cases and Pitfalls

*   **Memory Limit:** If the uncompressed voxel texture size exceeds 1GB, the format is automatically switched to `GL_COMPRESSED_RGBA_S3TC_DXT5_EXT` to fit within GPU memory limits [S1, unofficial].
*   **Empty Volume:** If the voxel data pointer is NULL and no subvolumes exist, a default color LUT is generated with 4 entries (transparent black, red, green, blue) and applied to the volume [S1, unofficial].
*   **Precision:** The coordinate transformation formula $(coord - translation) / scale + 0.5$ assumes consistent units between world coordinates and volume dimensions [S1, unofficial].

## Operating characteristics

*   **Time Complexity:** $O(N_{pixels} \times N_{samples})$ per frame [G].
*   **Memory Complexity:** $O(VoxelVolume + JitterTextureSize)$ [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales linearly with resolution and number of samples [G].
*   **Strengths:** Reduces aliasing artifacts compared to uniform sampling [S1, unofficial].
*   **Limitations:** Requires a pre-computed 32x32 jitter texture [S1, unofficial].
*   **When to use:** When aliasing is a concern [S1, unofficial].
*   **When not to use:** When memory is extremely constrained or when stochastic methods are preferred for other reasons [G].

## Background

*   **Origin:** Implementation details are documented in the associated thesis [S1, unofficial].
*   **History:** The technique is part of the GigaVoxels framework for large-scale volume rendering [S1, unofficial].
*   **Usage:** Used in the VoxViz visualization tool [S1, unofficial].

## Sources

[S1] apecoraro/VoxVizThesis, https://github.com/apecoraro/VoxVizThesis, fetched 2026-10-27 (unofficial)
