# Light Cache Rendering Pipeline

Also called: GPU Volume Ray-Caster with Light Cache, Illumination Cache Volume Rendering, TBRayMarcher, TBRayMarcher Plugin

## Overview
The Light Cache Rendering Pipeline is a GPU volume ray-casting technique that pre-computes lighting distributions inside a volume and stores them in an illumination cache, drastically improving rendering performance [S1, unofficial]. Unlike standard ray-marching which recalculates illumination per frame, this method exploits the assumption of isotropic light scattering to separate volume density evaluation from lighting computation, allowing for fast updates when only light positions change [S2, unofficial]. It sets itself apart from siblings like Radiance Caching by using aggregate queries on a 3D Summed Area Table (SAT) for speed, yielding results similar in quality to dense sampling but much faster [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume dataset $V$, Transfer Function $TF$, Light sources $L$, Camera parameters [S1, unofficial].
*   **Output:** Rendered image pixels [S2, unofficial].
*   **Intermediate Data Structures:**
    *   **Volume Texture $V$:** 3D texture storing volume data, normalized to 8-bit precision to fit within texture constraints [S1, unofficial].
    *   **Light Cache Texture $T$:** 3D texture containing summation terms for Ambient Occlusion (AO)/color bleeding and directional shadows in different channels [S2, unofficial].
    *   **SAT Texture $S$:** 3D Summed Area Table texture constructed from the transfer-function-applied volume texture [S2, unofficial].

**Data Structures and Layout:**
*   **Volume Texture $V$:** Stores the scalar field values [S1, unofficial]. For large datasets, chunked into sub-volumes (e.g., max 2048 voxels per dimension in DX11/DX12) [S1, unofficial].
*   **Light Cache Texture $T$:** Stores pre-computed attenuation factors [S2, unofficial]. One channel (or set of channels) for AO/color bleeding, others for directional shadows per light source [S2, unofficial].
*   **SAT Texture $S$:** Stores cumulative sums of extinction coefficients to enable $O(1)$ neighborhood queries [S2, unofficial].

**Algorithm Steps:**

1.  **Check for Changes:** Determine if the Transfer Function ($TF$) or light positions ($L$) have changed relative to the volume dataset [S2, unofficial].
2.  **Update Light Cache (if $TF$ changed):**
    a.  Apply $TF$ to volume $V$ and store result to texture $T$ [S2, unofficial].
    b.  Compute SAT from texture $T$ using recursive doubling with ping-pong textures $S$ and $T$ [S2, unofficial]. Store SAT to $S$ [S2, unofficial].
    c.  **Compute AO/Color Bleeding:** For each voxel in $S$, sample shells from $S$, sum weighted shells, and store the sum to texture $T$ [S2, unofficial]. This computes the aggregate extinction over a neighborhood $\Omega$ [S2, unofficial].
3.  **Update Directional Shadows (if $L$ or $TF$ changed):**
    a.  For each light source $L$:
    b.  For each voxel in $S$, query cuboids towards light source $L$, sum weighted cuboids, and store sum to texture $T$ [S2, unofficial].
4.  **Ray-Casting Pass:**
    a.  For each pixel on screen:
    b.  Compute entry and exit points for volume $V$ [S2, unofficial].
    c.  Compute ray $R$ from entry and exit points [S2, unofficial].
    d.  For each sample position $P$ along ray $R$:
        i.  Lookup volume $V$ and apply $TF$ [S2, unofficial].
        ii. Lookup texture $T$ (Light Cache) [S2, unofficial].
        iii. Evaluate illumination model using the cached terms [S2, unofficial].
        iv. Add contribution to pixel [S2, unofficial].

**Formulas:**
The attenuation factor $\tau_L$ for a light source $L$ is computed as $\tau_L = e^{-\int \tau(t) dt}$, where $\tau(t)$ is the extinction coefficient [S2, unofficial]. In the discretized setup, this amounts to the computation of the sum of extinction coefficients $\sum_{\Omega} \Delta t \tau_j$ over a voxel neighborhood $\Omega$ [S2, unofficial]. The SAT allows efficient computation of these sums via aggregate queries [S2, unofficial].

**Parameters:**
*   **Rendering Backend:** DirectX 11 is required for best performance; DirectX 12 has unresolved issues, and Vulkan does not work [S1, unofficial].
*   **Data Precision:** Voxel data is normalized to 8-bit precision [S1, unofficial].
*   **Max Texture Extent:** 2048 voxels per dimension in DX11/DX12 [S1, unofficial].

**Pitfalls and Edge Cases:**
*   **Chunking Artifacts:** Large datasets must be chunked due to texture size limits [S1, unofficial]. This causes incorrect lighting at chunk borders because each chunk is illuminated independently, making borders incorrectly bright [S1, unofficial].
*   **VRAM Limits:** Crashes can occur well below the 2048 voxel limit due to VRAM fragmentation and available memory [S1, unofficial].
*   **TF Changes:** If the Transfer Function changes, the entire light cache (SAT and shadow factors) must be recomputed [S2, unofficial].
*   **Light Position Changes:** If only light positions change, only directional shadow factors need recomputation [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def light_cache_rendering_pipeline(volume_V, transfer_function, light_sources, camera, step_size=0.5):
    # Check if TF or lights changed [G]
    tf_changed = True
    lights_changed = True

    if tf_changed:
        # Apply TF to volume V and store result to texture T [S2, unofficial]
        texture_T = [transfer_function(v) for v in volume_V]

        # Compute SAT from texture T using recursive doubling with ping-pong textures S, T [S2, unofficial]
        texture_S = compute_3d_sat(texture_T)

        # Compute Ambient Occlusion / Color Bleeding factors [S2, unofficial]
        for voxel in texture_S:
            # Sample shells from S [S2, unofficial]
            shells = sample_shells(texture_S, voxel, radii=[1.0, 2.0, 3.0])
            # Sum up weighted shells [S2, unofficial]
            ao_factor = sum(s * w for s, w in zip(shells, [0.5, 0.3, 0.2]))
            # Store sum to texture T (AO channel) [S2, unofficial]
            texture_T.set_ao(voxel, ao_factor)

    if lights_changed or tf_changed:
        # Compute Directional Shadow factors [S2, unofficial]
        for light in light_sources:
            for voxel in texture_S:
                # Query cuboids towards light source L [S2, unofficial]
                cuboids = query_cuboids(texture_S, voxel, light.direction, depth=5)
                # Sum up weighted cuboids [S2, unofficial]
                shadow_factor = sum(c * w for c, w in zip(cuboids, [0.4, 0.3, 0.2, 0.1]))
                # Store sum to texture T (Shadow channel for light) [S2, unofficial]
                texture_T.set_shadow(voxel, light, shadow_factor)

    # Ray Casting Pass [S2, unofficial]
    image = {}
    for pixel in image:
        # Compute entry and exit point for volume V [S2, unofficial]
        entry, exit_pt = camera.ray_intersect_volume(pixel, volume_V)
        # Compute ray R [S2, unofficial]
        ray_dir = normalize(exit_pt - entry)
        ray_len = length(exit_pt - entry)
        
        accumulated_color = [0.0, 0.0, 0.0, 0.0]
        current_pos = entry
        for _ in range(int(ray_len / step_size)):
            # Lookup volume V and apply transfer function [S2, unofficial]
            density = volume_V.sample(current_pos)
            tf_value = transfer_function(density)

            # Lookup texture T (Light Cache) [S2, unofficial]
            ao_factor = texture_T.sample_ao(current_pos)
            shadow_factors = [texture_T.sample_shadow(current_pos, light) for light in light_sources]

            # Evaluate illumination model using the cached terms [G]
            illumination = tf_value * ao_factor * sum(shadow_factors)
            
            # Add contribution to pixel [S2, unofficial]
            for i in range(4):
                accumulated_color[i] += illumination[i] if isinstance(illumination, list) else illumination

            current_pos += ray_dir * step_size

        image[pixel] = accumulated_color
    return image

def compute_3d_sat(tex):
    # Standard 3D prefix sum via recursive doubling [G]
    # Returns cumulative sum texture S
    return tex.prefix_sum_3d()

def sample_shells(tex, voxel, radii):
    # Queries spherical shell neighborhoods around voxel [G]
    return [tex.query_sphere(voxel, r) for r in radii]

def query_cuboids(tex, voxel, direction, depth):
    # Queries directional cuboid neighborhoods towards light [G]
    return [tex.query_cuboid(voxel, direction, d) for d in range(1, depth + 1)]
```

## Subtopics

### [Photon Map Caching for Volumes](14012-photon-map-caching-for-volumes.md)
Photon Map Caching for Volumes is a global illumination (GI) acceleration technique designed for slow-moving or evolving volumetric scenes, such as cumulus clouds. It addresses the high computational cost of calculating light bounces inside participating media by pre-computing and caching photon maps. Unlike standard ray-marching which recalculates illumination per frame, this method caches indirect lighting data, significantly speeding up rendering when the scene geometry and lighting remain static.

## Operating characteristics
*   **Time Complexity:** The pre-computation of the SAT is $O(N)$ where $N$ is the number of voxels [S2, unofficial]. The AO/shadow factor computation is also efficient due to aggregate queries [S2, unofficial]. The ray-casting pass is $O(P \cdot S)$ where $P$ is pixels and $S$ is samples per ray, but lighting evaluation is $O(1)$ due to cache lookup [S2, unofficial].
*   **Memory Complexity:** Requires storing Volume Texture $V$, Light Cache Texture $T$, and SAT Texture $S$ [S1, unofficial]. Memory usage scales with volume resolution and the number of light sources, since the light cache texture stores separate channels for each light's directional shadows [S2, unofficial].
*   **Measured Performance:** Aggregate sampling is over 45 times faster than individual neighborhood sampling (0.22s vs 10s) with virtually no difference in image quality [S2, unofficial].
*   **Strengths:** Drastic performance improvement for static or slowly changing lighting scenarios; efficient updates for light position changes [S1, unofficial].
*   **Limitations:** Requires isotropic scattering assumption; chunking artifacts at borders; VRAM limitations; backend dependency (DX11 best) [S1, unofficial].
*   **When to Use:** Static or slowly evolving volumetric scenes with isotropic scattering, where lighting changes are limited to light position or TF updates [S1, unofficial].

## Background
The method is based on an implementation by Sundén and Ropinski [S1, unofficial]. It is implemented in the TBRayMarcher Plugin for Unreal Engine [S1, unofficial]. The technique relies on the assumption that volume material scatters light isotropically, allowing the lighting distribution inside the volume to be pre-computed and stored in an illumination cache [S1, unofficial]. This approach was introduced to drastically improve rendering performance by avoiding per-frame illumination recalculation [S1, unofficial].

## Sources
[S1] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://arxiv.org/abs/2504.07485, fetched 2026-10-27 (unofficial)
[S2] PDF Extinction-based Shading and Illumination in GPU Volume Ray-Casting - UZH, https://www.ifi.uzh.ch/dam/jcr:ffffffff-9e7f-2af5-ffff-ffffcf9259bb/FastShadows.pdf, fetched 2026-10-30 (unofficial)
