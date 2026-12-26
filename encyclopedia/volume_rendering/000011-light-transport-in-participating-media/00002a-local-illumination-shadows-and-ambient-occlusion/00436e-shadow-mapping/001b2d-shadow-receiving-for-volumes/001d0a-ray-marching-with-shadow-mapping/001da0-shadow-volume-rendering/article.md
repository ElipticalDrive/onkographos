# Shadow Volume Rendering

Also called: Lighting Shadow Volume, Precomputed Shadow Map for Volumes, Shadow Volume Computation, Volumetric Shadow Maps

## Overview
Shadow Volume Rendering computes lighting shadows for volume rendering by casting rays from each voxel toward the light source and accumulating opacity along the path to determine shadow intensity [S1, unofficial]. It precomputes a shadow volume storing the amount of light arriving at each sample after attenuation by intervening material [S3]. During rendering, interpolated values from this shadow volume are multiplied by colors from the transfer function [S3]. It differs from [Ray Marching with Shadow Mapping](1415-ray-marching-with-shadow-mapping.md) by precomputing shadow data in a 3D volume rather than using an opacity shadow map, and from [Volume Shadow Calculation via Light Strength Buffer](1914-volume-shadow-calculation-via-light-strength-buffer.md) which accumulates attenuation in a screen-space buffer [S3].

## How it works
The method precomputes a shadow volume using a compute shader [S1, unofficial] and samples it during the final volume rendering pass [S3].

### Inputs and Outputs
**Inputs:**
*   `_VolumeTexture`: `Texture3D` containing the density field of the participating medium [S1, unofficial].
*   `_TFTex`: `Texture2D` containing the 1D transfer function (TF), mapping density to color/alpha [S1, unofficial].
*   `_LightDirection`: `float3` defining the direction of the light source [S1, unofficial].
*   `_Dimension`: `int3` specifying the dimensions of the input density grid [S1, unofficial].
*   `_MinVal`, `_MaxVal`: `float` thresholds for density culling [S1, unofficial].
*   `_TextureSize`: `float3` resolution of the input volume texture [S1, unofficial].
*   `_DispatchOffsets`: `uint3` dispatch offset for compute shader launch [S1, unofficial].
*   `numSteps`: Integer, fixed at 32 in the reference implementation [S1, unofficial].
*   `stepSize`: Float, calculated as $0.25 / \text{numSteps}$ (typically $0.0078125$) [S1, unofficial].

**Outputs:**
*   `_ShadowVolume`: `RWTexture3D<float>` storing the accumulated shadow intensity (alpha) for each voxel [S1, unofficial].

### Data Structures
*   **Shadow Payload**: In optimized implementations, a payload structure may contain `alpha` (accumulated transmittance) and random number generator state (`rng`) for jittering [S2, unofficial].
*   **Shadow Volume Layout**: A 3D texture where each texel stores a single float value representing the accumulated opacity from that voxel to the light [S1, unofficial].

### Algorithm Steps

#### Phase 1: Shadow Volume Precomputation
1.  **Dispatch**: Launch a compute shader with one thread per voxel in the `_Dimension` grid [S1, unofficial].
2.  **Ray Initialization**: For thread ID $(i, j, k)$:
    *   Calculate normalized position:
        $$ \text{rayOrigin} = \left( \frac{i}{\text{_Dimension}.x}, \frac{j}{\text{_Dimension}.y}, \frac{k}{\text{_Dimension}.z} \right) $$
    *   Set ray direction: $\text{rayDir} = \text{_LightDirection}$ [S1, unofficial].
3.  **Accumulator Initialization**: Initialize shadow color accumulator:
    $$ \text{col} = (0.0, 0.0, 0.0, 0.0) $$ [S1, unofficial].
4.  **Ray Marching Loop**: Iterate $iStep$ from $1$ to $\text{numSteps} - 1$ (exclusive of 0, inclusive of 31 in the reference):
    *   **Position Calculation**:
        $$ \text{currPos} = \text{rayOrigin} + \text{rayDir} \times \text{stepSize} \times iStep $$ [S1, unofficial].
    *   **Boundary Check**: If any component of $\text{currPos}$ is $< 0.0$ or $> 1.0$, break the loop [S1, unofficial].
    *   **Density Sampling**:
        $$ \text{density} = \text{interpolateTricubicFast}(\text{_VolumeTexture}, \text{sampler}, \text{currPos}, \text{_TextureSize}) $$ [S1, unofficial].
    *   **Culling**:
        *   If $\text{density} < \text{_MinVal}$ or $\text{density} > \text{_MaxVal}$, continue to next step [S1, unofficial].
        *   If the voxel is a cutout (e.g., empty space defined by a mask), continue to next step [S1, unofficial].
    *   **Transfer Function Evaluation**:
        $$ \text{src} = \text{_TFTex}.SampleLevel(\text{sampler}, (\text{density}, 0.0), 0) $$ [S1, unofficial].
    *   **Alpha Check**: If $\text{src}.a == 0.0$, continue to next step [S1, unofficial].
    *   **Color Modulation**:
        $$ \text{src}.rgb \leftarrow \text{src}.rgb \times \text{src}.a $$ [S1, unofficial].
    *   **Front-to-Back Accumulation**:
        $$ \text{col} = (1.0 - \text{col}.a) \times \text{src} + \text{col} $$ [S1, unofficial].
5.  **Store Result**: Write $\text{col}.a$ to `_ShadowVolume[rayOrigin]` [S1, unofficial].

#### Phase 2: Rendering (Sampling)
1.  **Ray Marching**: During the standard volume rendering ray march (see [Ray Marching with Shadow Mapping](1415-ray-marching-with-shadow-mapping.md)), for each sample point $P$ along the view ray:
2.  **Shadow Lookup**: Sample the `_ShadowVolume` at $P$ to retrieve the precomputed shadow intensity [S3].
3.  **Illumination**: Multiply the transfer function color evaluated at the sample density by the sampled shadow intensity [S3].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_3d_texture(tex, pos, dim):
    # Standard 3D texture sampling with safe boundary clamping [G]
    ix = max(0, min(dim[0] - 1, int(pos[0] * (dim[0] - 1))))
    iy = max(0, min(dim[1] - 1, int(pos[1] * (dim[1] - 1))))
    iz = max(0, min(dim[2] - 1, int(pos[2] * (dim[2] - 1))))
    return tex[ix][iy][iz]

def sample_tf(tex, density):
    # Samples 1D transfer function at density [G]
    return (density, density, density, 1.0)

def compute_shadow_volume(thread_id, volume_tex, tf_tex, light_dir, dimension, min_val, max_val, num_steps=32):
    ray_origin = (thread_id[0] / float(dimension[0]), thread_id[1] / float(dimension[1]), thread_id[2] / float(dimension[2]))
    col = (0.0, 0.0, 0.0, 0.0)
    step_size = 0.25 / num_steps
    for i_step in range(1, num_steps):
        curr_pos = (ray_origin[0] + light_dir[0] * step_size * i_step,
                    ray_origin[1] + light_dir[1] * step_size * i_step,
                    ray_origin[2] + light_dir[2] * step_size * i_step)
        if curr_pos[0] < 0.0 or curr_pos[0] > 1.0 or curr_pos[1] < 0.0 or curr_pos[1] > 1.0 or curr_pos[2] < 0.0 or curr_pos[2] > 1.0:
            break
        density = sample_3d_texture(volume_tex, curr_pos, dimension)
        if density < min_val or density > max_val:
            continue
        src = sample_tf(tf_tex, density)
        if src[3] == 0.0:
            continue
        src_rgb = (src[0] * src[3], src[1] * src[3], src[2] * src[3])
        col = ((1.0 - col[3]) * src_rgb[0] + col[0],
               (1.0 - col[3]) * src_rgb[1] + col[1],
               (1.0 - col[3]) * src_rgb[2] + col[2],
               (1.0 - col[3]) * src[3] + col[3])
    return col[3]

def generate_shadow_volume(volume_tex, tf_tex, light_dir, dimension, min_val, max_val):
    shadow_vol = [[0.0] * dimension[2] for _ in range(dimension[1])]
    for x in range(dimension[0]):
        for y in range(dimension[1]):
            for z in range(dimension[2]):
                idx = x * dimension[1] * dimension[2] + y * dimension[2] + z
                shadow_vol[y][z] = compute_shadow_volume((x, y, z), volume_tex, tf_tex, light_dir, dimension, min_val, max_val)
    return shadow_vol

def render_volume_with_shadow(view_ray_origin, view_ray_dir, shadow_vol, light_dir, volume_tex, tf_tex, dimension, num_steps=32):
    accumulated_color = (0.0, 0.0, 0.0, 0.0)
    accumulated_alpha = 0.0
    step_size = 1.0 / num_steps
    for i in range(num_steps):
        pos = (view_ray_origin[0] + view_ray_dir[0] * step_size * i,
               view_ray_origin[1] + view_ray_dir[1] * step_size * i,
               view_ray_origin[2] + view_ray_dir[2] * step_size * i)
        density = sample_3d_texture(volume_tex, pos, dimension)
        src = sample_tf(tf_tex, density)
        if src[3] == 0.0:
            continue
        ix = max(0, min(dimension[0] - 1, int(pos[0] * (dimension[0] - 1))))
        iy = max(0, min(dimension[1] - 1, int(pos[1] * (dimension[1] - 1))))
        iz = max(0, min(dimension[2] - 1, int(pos[2] * (dimension[2] - 1))))
        idx = ix * dimension[1] * dimension[2] + iy * dimension[2] + iz
        shadow_intensity = shadow_vol[iy][iz]
        transmittance = 1.0 - shadow_intensity
        light_contribution = (src[0] * transmittance, src[1] * transmittance, src[2] * transmittance, 0.0)
        weight = src[3] * (1.0 - accumulated_alpha)
        accumulated_color = (accumulated_color[0] + light_contribution[0] * weight,
                             accumulated_color[1] + light_contribution[1] * weight,
                             accumulated_color[2] + light_contribution[2] * weight,
                             accumulated_color[3])
        accumulated_alpha += weight
        if accumulated_alpha >= 1.0:
            break
    return accumulated_color
```

### Parameters and Edge Cases
*   **numSteps**: Fixed at 32 in the reference implementation [S1, unofficial].
*   **stepSize**: Fixed at $0.0078125$ ($0.25/32$) [S1, unofficial].
*   **Pitfall - Self-Shadowing**: The loop starts at $iStep=1$, skipping the starting position ($iStep=0$). This prevents the voxel from casting a shadow on its own center, but may cause slight inaccuracies at the immediate vicinity of the sample point [S1, unofficial].
*   **Pitfall - Boundary Assumptions**: The fixed step size assumes the volume is normalized to $[0,1]^3$ and the light ray travels a maximum distance of 0.25 units. For large volumes or non-unit scales, `_LightDirection` must be scaled or the step size recalculated, otherwise shadows will be incorrect [S1, unofficial].
*   **Pitfall - Artifacts**: Precomputed shadow volumes can result in blurry shadows and dark images due to interpolation and fixed resolution [S3].

## Subtopics

### [Shadow Volume Representation (SVR)](4603-shadow-volume-representation-svr.md)
SVR is a sparse data structure that stores global opacity ($\alpha_g$) along rays from volume points to a light source, enabling efficient estimation of direct light contribution in participating media. It distinguishes itself from full-resolution ray integration by decoupling the storage resolution from the integration resolution, allowing interactive adjustment of the shadow map density while maintaining high-quality visibility estimates. Choose SVR when memory bandwidth is a bottleneck and the volume has large empty regions. See [Shadow Volume Representation (SVR)](4603-shadow-volume-representation-svr.md).

### Transmittance Function Mapping
TFM approximates the transmittance function using orthogonal basis functions (e.g., Fourier series) to calculate self-shadowing more efficiently than ray marching [S4, unofficial]. It generates a shadow map (e.g., 512x512x3 R11G11B10) storing Fourier coefficients (e.g., first 9) [S4, unofficial]. During rendering, coefficients are combined linearly with basis functions to reconstruct optical depth [S4, unofficial]. TFM efficiency is roughly equivalent to Ray Marching with 1-2 steps but provides more accurate results than 2-step RM, though it may produce banding artifacts [S4, unofficial]. Choose TFM for cloud rendering where high-frequency detail is less critical than performance [S4, unofficial].

### Cloud Shadow Map Directional Consistency Fix
This variant fixes incorrect cloud shadows for non-parallel lights [S5, unofficial]. In standard implementations, every consumer looks up the shadow map in the light's own basis, causing a second non-parallel sun to read the first one's optical depths as a displaced, wrongly oriented shadow [S5, unofficial]. The fix ensures the cloud shadow map is traced along the view's first directional light, but consumers look it up in that light's own basis [S5, unofficial]. For non-parallel lights, the cloud layer is marched toward the light using `cloud_far_transmittance` in atmosphere passes, while meshes remain unshadowed by clouds for those lights [S5, unofficial]. Choose this when rendering scenes with multiple directional lights (e.g., sun and moon) interacting with volumetric clouds [S5, unofficial].

## Operating characteristics
*   **Time Complexity**: Precomputation is $O(V \times S)$ where $V$ is the number of voxels in the shadow volume and $S$ is the number of steps (typically 32) [S1, unofficial]. Rendering complexity is not specified in the sources [G].
*   **Memory Complexity**: $O(V)$ where $V$ is the resolution of the shadow volume texture [S1, unofficial][S3].
*   **Performance**: The reference implementation uses a fixed 32-step march for precomputation [S1, unofficial]. TFM is noted to be as efficient as 1-2 step ray marching [S4, unofficial].
*   **Strengths**: Decouples shadow calculation from view, allowing for efficient rendering of complex scenes with many view rays [S1, unofficial].
*   **Limitations**: High memory usage for high-resolution volumes [S3]. Blurry shadows due to interpolation and fixed resolution [S3]. Artifacts from fixed step sizes and boundary assumptions [S1, unofficial]. Banding artifacts in TFM [S4, unofficial].
*   **When to Use**: When the volume is static or changes slowly, and memory is available [S3].
*   **When Not to Use**: For dynamic volumes with rapid changes, or memory-constrained environments [S3].

## Background
The concept of precomputing shadow volumes for volume rendering was introduced to address the unrealistic assumption that light arrives at a sample without interacting with the rest of the volume [S3]. Early work by Kniss et al. (2003) proposed using pixel buffers to accumulate light attenuation [S3]. The specific technique of storing shadow volumes in 3D textures for direct sampling was detailed in later implementations, such as those found in Unity volume rendering projects [S1, unofficial]. Transmittance Function Mapping was explored in the context of volumetric cloud rendering in games, notably in Final Fantasy [S4, unofficial]. The directional consistency fix for cloud shadows was developed in the context of Nubis-based volumetric clouds in game engines [S5, unofficial].

## Sources
[S1] GitHub - mlavik1/UnityVolumeRendering: Volume rendering, implemented in ..., https://github.com/mlavik1/UnityVolumeRendering, fetched 2026-10-28 (unofficial)
[S2] GitHub - VIDILabs/open-volume-renderer: Open source modular multi ..., https://github.com/VIDILabs/open-volume-renderer, fetched 2026-10-29 (unofficial)
[S3] GPU Gems ch39, Volume rendering techniques, https://developer.nvidia.com/sites/all/modules/custom/gpugems/books/GPUGems/gpugems_ch39.html, fetched 2026-10-29
[S4] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
[S5] WIP: Nubis-based volumetric clouds, https://github.com/mate-h/bevy/pull/26, fetched 2026-10-27 (unofficial)
