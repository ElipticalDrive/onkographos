# Direct Volume Ray Casting with Texture Atlas Voxel Access

Also called: 2D Texture Atlas Ray Casting, Voxelization via 2D Texture

## Overview
Direct Volume Ray Casting with Texture Atlas Voxel Access is a hardware-accelerated technique that renders 3D volumetric data by packing discrete slices into a 2D texture atlas and accessing them via bilinear interpolation in a fragment shader [S1]. It differs from standard direct volume ray casting by replacing 3D texture lookups with 2D texture lookups, allowing the use of standard 2D texture units and hardware filtering [S1]. It differs from [Discrete Ray Casting with Trilinear Reconstruction](21585-discrete-ray-casting-with-trilinear-reconstruction.md) by relying on pre-sliced 2D tiles and bilinear interpolation within those tiles, rather than reconstructing continuous values via trilinear interpolation across the full 3D volume space [S1].

## How it works
The method casts rays through a volume represented as a 2D texture atlas [S1]. The volume is sliced into `numberOfSlices` layers, packed into a 2D grid of `slicesOverX` by `slicesOverY` tiles, and accessed via bilinear interpolation in the fragment shader [S1].

### Inputs and Outputs
**Inputs:**
*   **Volume Data:** A 3D volume sliced into `numberOfSlices` layers, pre-processed into a 2D texture atlas [S1].
*   **Camera:** Inverse model-view matrix (`modelViewInv`) to compute ray origin and direction [S1].
*   **Parameters:**
    *   `numberOfSlices`: Total number of volume slices along the Z-axis. Value: 96 [S1].
    *   `slicesOverX`: Number of slices along the X-axis of the 2D texture atlas grid. Value: 10 [S1].
    *   `slicesOverY`: Number of slices along the Y-axis of the 2D texture atlas grid. Value: 10 [S1].
    *   `numSamples`: Number of ray marching steps per ray. Value: 256 [S1].
    *   `opacityFactor`: Global opacity multiplier for the volume [S1].
    *   `colorizeIntensity`: Boolean flag to enable heatmap coloring [S1].
    *   `intensityMin`, `intensityMax`: Bounds for intensity isolation mask [S1].
    *   `clipPlaneNormal`: Normal vector of the clipping plane [S1].
    *   `clipPlaneDepth`: Depth of the clipping plane [S1].
    *   `clip`: Boolean flag to enable clipping [S1].
*   **Texture:** The 2D texture atlas containing the sliced volume data [S1].

**Outputs:**
*   **Framebuffer:** RGBA8 color buffer, RED_INTEGER buffer, and Depth buffer. Width: 1280, Height: 720 [S1].

### Data Structures
*   **2D Texture Atlas:** A 2D texture where each tile represents a slice of the volume [S1]. The atlas dimensions are determined by `slicesOverX` and `slicesOverY` [S1]. The total number of tiles is `slicesOverX * slicesOverY` [S1]. Each tile contains $W \times H$ texels.
*   **Ray State:**
    *   `rayStart`: 3D vector, ray origin in texture space [S1].
    *   `rayStop`: 3D vector, ray exit point in texture space [S1].
    *   `dir`: 3D vector, normalized ray direction [S1].
    *   `pos`: 3D vector, current sample position [S1].
    *   `marchDist`: 3D vector, step vector for ray marching [S1].
    *   `travel`: float, remaining distance to march [S1].
    *   `stepSize`: float, distance between samples [S1].
*   **Accumulation Buffer:** `accum` (vec4), initialized to $(0, 0, 0, 0)$ [S1].

### Numbered Steps

1.  **Ray Definition:** Calculate ray origin and direction from the inverse model-view matrix [S1]. The ray origin is `modelViewInv[3].xyz`. The direction is normalized `vertex_pos - modelViewInv[3].xyz`, where `vertex_pos` is the vertex position of the cube mesh covering the view frustum [S1].
2.  **Ray-Volume Intersection:** Intersect the ray with the axis-aligned bounding box (AABB) of the volume, defined as $[-1, 1]^3$ [S1]. Find the entry parameter `tnear` and exit parameter `tfar` [S1]. If `tnear < 0`, set `tnear = 0` to handle cases where the camera is inside the volume [S1].
3.  **Coordinate Transformation:** Transform the ray start and stop points from world space $[-1, 1]$ to texture space $[0, 1]$ by adding 1 and multiplying by 0.5 [S1].
4.  **Step Size Calculation:** Calculate the step size as `maxDist / numSamples`, where `maxDist` is the diagonal of the unit cube, $\sqrt{2}$ [S1].
5.  **Clipping (Optional):** If clipping is enabled, calculate the intersection distance `dis` with the clipping plane [S1]. Adjust `rayStart` or `rayStop` based on the front/back face orientation and `dis` bounds [S1]. Recalculate `marchDist`, `travel`, and `pos` [S1]. Handle the edge case where `dis == 0` to avoid division by zero [S1].
6.  **Initialization:** Initialize the accumulation buffer `accum` to zero [S1]. Calculate the initial `travel` distance and `marchDist` vector [S1].
7.  **Ray Marching Loop:** Loop `numSamples` times or until `travel <= 0` [S1]. In each iteration:
    a.  **Voxel Access:** Sample the voxel value at the current position `pos` using `getVoxel(tex, pos)` [S1]. This function maps the 3D volume coordinates to 2D texture coordinates based on the slice index and grid position [S1].
    b.  **Color Computation:** If `colorizeIntensity` is true, apply a heatmap transfer function `Heatmap(tf_pos, 0., 1.)` to the sampled value `tf_pos` [S1]. Otherwise, use `tf_pos` directly as the RGB color [S1].
    c.  **Alpha Masking:** Compute an alpha mask for intensity isolation using `smoothstep` with `intensityMin` and `intensityMax` [S1]. The formula is:
        $$
        \text{value.a} = \left( \text{smoothstep}(\text{intensityMax}, \frac{\text{intensityMax}+\text{intensityMin}}{2}, \text{tf\_pos}) \times \text{smoothstep}(\text{intensityMin}, \frac{\text{intensityMax}+\text{intensityMin}}{2}, \text{tf\_pos}) \right)^{0.25}
        $$
        [S1].
    d.  **Sample Alpha:** Compute the sample alpha:
        $$
        \text{vsample.a} = \text{value.a} \cdot \text{opacityFactor} \cdot \frac{1}{\text{numSamples}} \cdot \text{fade}
        $$
        where $\text{fade} = \text{clamp}\left(\frac{\text{distance}(\text{pos}, \text{rayStop})}{\text{stepSize}}, 0., 1.\right)$ [S1].
    e.  **Sample Color:** Compute the sample color:
        $$
        \text{vsample.rgb} = \text{value.rgb} \cdot \text{vsample.a} \cdot \text{lightFactor}
        $$
        where `lightFactor` is typically 1.5 [S1].
    f.  **Compositing:** Accumulate color and alpha using front-to-back blending:
        $$
        \text{accum.rgb} \leftarrow \text{accum.rgb} + (1. - \text{accum.a}) \cdot \text{vsample.rgb}
        $$
        $$
        \text{accum.a} \leftarrow \text{accum.a} + \text{vsample.a}
        $$
        Break the loop if `accum.a >= 1.` [S1].
8.  **Output:** Write `accum.rgb` and `accum.a` to the framebuffer [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fract(x):
    return x - math.floor(x)

def mix(a, b, t):
    return a + t * (b - a)

def clamp(x, min_val, max_val):
    return max(min_val, min(max_val, x))

def smoothstep(edge0, edge1, x):
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def normalize(v):
    length = math.sqrt(dot(v, v))
    return (v[0]/length, v[1]/length, v[2]/length)

def distance(v1, v2):
    dx, dy, dz = v1[0]-v2[0], v1[1]-v2[1], v1[2]-v2[2]
    return math.sqrt(dx*dx + dy*dy + dz*dz)

def texture2D(tex, uv, lod):
    # Standard bilinear texture sampling operation
    return tex.sample(uv, lod)

def apply_heatmap(value, min_val, max_val):
    t = clamp((value - min_val) / (max_val - min_val), 0.0, 1.0)
    return (t, t * 0.5, 1.0 - t)

def render_volume_atlas(tex, model_view_inv, vertex_pos, num_samples, opacity_factor, colorize_intensity, intensity_min, intensity_max, clip_plane_normal, clip_plane_depth, clip_enabled):
    # Step 1: Ray Definition
    ray_origin = (model_view_inv[3][0], model_view_inv[3][1], model_view_inv[3][2])
    ray_direction = normalize((vertex_pos[0]-ray_origin[0], vertex_pos[1]-ray_origin[1], vertex_pos[2]-ray_origin[2]))
    
    # Step 2: Ray-Volume Intersection with AABB [-1, 1]^3
    tfar = math.sqrt(2.0) # Diagonal of unit cube
    
    # Step 3: Coordinate Transformation
    ray_start = ((ray_origin[0]+1.0)*0.5, (ray_origin[1]+1.0)*0.5, (ray_origin[2]+1.0)*0.5)
    ray_stop = ((ray_origin[0]+ray_direction[0]*tfar+1.0)*0.5, (ray_origin[1]+ray_direction[1]*tfar+1.0)*0.5, (ray_origin[2]+ray_direction[2]*tfar+1.0)*0.5)
    
    # Step 4: Step Size Calculation
    step_size = tfar / num_samples
    
    # Step 5: Clipping (Optional)
    travel = tfar
    if clip_enabled:
        denominator = dot(ray_direction, clip_plane_normal)
        if abs(denominator) > 1e-6:
            dis = -(dot(ray_start, clip_plane_normal) + clip_plane_depth) / denominator
            if dis > 0.0 and dis < tfar:
                ray_stop = (ray_start[0]+ray_direction[0]*dis, ray_start[1]+ray_direction[1]*dis, ray_start[2]+ray_direction[2]*dis)
                tfar = dis
                step_size = tfar / num_samples
                travel = tfar
    else:
        travel = tfar
        
    march_dist = (ray_direction[0]*step_size, ray_direction[1]*step_size, ray_direction[2]*step_size)
    pos = ray_start
    accum = (0.0, 0.0, 0.0, 0.0)
    
    # Step 7: Ray Marching Loop
    for i in range(num_samples):
        if travel <= 0.0:
            break
            
        # a. Voxel Access
        tf_pos = get_voxel_atlas(tex, pos, num_slices=96, slices_over_x=10, slices_over_y=10)
        
        # b. Color Computation
        if colorize_intensity:
            value_rgb = apply_heatmap(tf_pos, 0.0, 1.0)
        else:
            value_rgb = (tf_pos, tf_pos, tf_pos)
            
        # c. Alpha Masking
        mid_intensity = (intensity_max + intensity_min) / 2.0
        smooth1 = smoothstep(intensity_max, mid_intensity, tf_pos)
        smooth2 = smoothstep(intensity_min, mid_intensity, tf_pos)
        value_a = pow(smooth1 * smooth2, 0.25)
        
        # d. Sample Alpha
        fade = clamp(distance(pos, ray_stop) / step_size, 0.0, 1.0)
        vsample_a = value_a * opacity_factor * (1.0 / float(num_samples)) * fade
        
        # e. Sample Color
        light_factor = 1.5
        vsample_rgb = (value_rgb[0]*vsample_a*light_factor, value_rgb[1]*vsample_a*light_factor, value_rgb[2]*vsample_a*light_factor)
        
        # f. Compositing
        accum = (accum[0] + (1.0 - accum[3]) * vsample_rgb[0], 
                 accum[1] + (1.0 - accum[3]) * vsample_rgb[1], 
                 accum[2] + (1.0 - accum[3]) * vsample_rgb[2], 
                 accum[3] + vsample_a)
        
        if accum[3] >= 1.0:
            break
            
        # Update position
        pos = (pos[0]+march_dist[0], pos[1]+march_dist[1], pos[2]+march_dist[2])
        travel -= step_size
        
    return accum

def get_voxel_atlas(tex, pos, num_slices, slices_over_x, slices_over_y):
    # Invert X coordinate as per source
    volpos_x = 1.0 - pos[0]
    volpos_y = pos[1]
    volpos_z = pos[2]
    
    # Calculate slice index
    s1 = math.floor(volpos_z * num_slices)
    
    # Calculate texture coordinates for the two adjacent slices
    dx1 = fract(s1 / -slices_over_x)
    texpos1_x = dx1 + volpos_x / -slices_over_x
    texpos1_y = math.floor(s1 / slices_over_y) / slices_over_y + volpos_y / slices_over_y
    
    # Calculate texture coordinates for the next slice
    s2 = s1 + 1
    dx2 = fract(s2 / -slices_over_x)
    texpos2_x = dx2 + volpos_x / -slices_over_x
    texpos2_y = math.floor(s2 / slices_over_y) / slices_over_y + volpos_y / slices_over_y
    
    # Sample the two slices
    value1 = texture2D(tex, (texpos1_x, texpos1_y), 0)[0]
    value2 = texture2D(tex, (texpos2_x, texpos2_y), 0)[0]
    
    # Interpolate between the two slices
    t = volpos_z * num_slices - s1
    tf_pos = mix(value1, value2, t)
    
    return tf_pos
```

### Edge Cases and Pitfalls
*   **Clipping Plane Division by Zero:** The intersection distance `dis` calculation involves division by the dot product of the ray direction and the clipping plane normal [S1]. The code checks `if (dis != 0.)` before calculating the adjusted distance [S1].
*   **Camera Inside Volume:** The ray start time `tnear` can be negative if the camera is inside the AABB [S1]. The code clamps `tnear` to 0 to prevent negative march distances [S1].
*   **Voxel Coordinate Inversion:** The voxel coordinate X is inverted in `getVoxel` via `volpos.x = 1.-volpos.x` before texture lookup [S1].
*   **Precision:** The use of `fract` and `floor` operations for texture coordinate calculation can introduce precision errors, especially for large volumes [G].

## Subtopics

### [Discrete Ray Casting with Trilinear Reconstruction](21585-discrete-ray-casting-with-trilinear-reconstruction.md)
Discrete Ray Casting with Trilinear Reconstruction is a direct volume rendering technique that samples volumetric data using discrete ray casting steps and reconstructs scalar values via trilinear interpolation. It differs from its parent, Direct Volume Ray Casting with Texture Atlas Voxel Access, by employing trilinear reconstruction within the ray casting loop rather than relying solely on bilinear interpolation of pre-sliced texture tiles for access. This method allows for continuous sampling along the ray path through the volume, improving visual quality over nearest-neighbor or purely 2D-interpolated approaches while maintaining the hardware-accelerated texture access patterns of the atlas-based parent.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G] Linear in samples and pixels.
*   **Memory Complexity:** Not given in the sources. [G] Similar to a 2D texture of size $(W \cdot \text{slicesOverX}) \times (H \cdot \text{slicesOverY})$.
*   **Measured Performance:** Hardware-accelerated in the fragment shader. Framebuffer resolution: 1280x720. Samples per ray: 256 [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Hardware-accelerated, efficient memory access patterns, compatible with standard 2D texture units. [G]
*   **Limitations:** Limited to discrete slices, potential artifacts at slice boundaries if not interpolated correctly, less flexible than 3D texture lookups for arbitrary sampling positions. [G]
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The method is implemented in the `EditorLayer` class of the MobiusEngine [S1]. The specific implementation details, including the clipping plane handling and intensity isolation mask, are derived from the `EditorLayer` source code [S1].

## Sources
[S1] graphXDoses/VolumeInspector, https://github.com/graphXDoses/VolumeInspector, fetched 2026-10-28
