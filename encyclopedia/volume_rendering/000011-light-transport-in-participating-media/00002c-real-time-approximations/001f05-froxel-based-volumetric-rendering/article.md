# Froxel-based Volumetric Rendering

Also called: Froxel Rendering, Froxel-based volumetric fog and light shafts, Godot Volumetric Rendering Pipeline, Wronski/Frostbite-style frustum-aligned volumetric fog, froxels

## Overview
Froxel-based Volumetric Rendering is a real-time approximation for light transport in participating media that amortizes ray-queried occlusion lighting work by dividing the camera view frustum into a 3D grid of voxels ("froxels") [S2, unofficial]. It solves the high computational cost of per-pixel ray marching by collapsing per-pixel fog cost to a fixed march in an integrate pass, delivering spatial-accumulation savings [S2, unofficial]. Unlike [Voxel Cone Tracing](4558-voxel-cone-tracing.md) which relies on cone tracing for indirect lighting, or [Precomputed Radiance Transfer](13182-precomputed-radiance-transfer.md) which uses static data, this method computes dynamic in-scattered radiance and shadows per froxel, often combined with [Froxel TAA Reprojection](1920-froxel-taa-reprojection.md) to stabilize temporal noise [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera frustum parameters (near/far planes), tile size, depth slice count, fog density parameters, phase function parameters, albedo, noise parameters, and scene geometry (via TLAS for ray queries) [S2, unofficial].
*   **Outputs:** A 3D texture containing integrated volumetric radiance and density, which is sampled during the final composite pass to blend fog with the scene [S1, unofficial].

**Data Structures:**
*   **Froxel Grid:** A frustum-aligned 3D grid where the XY dimensions correspond to a screen tile footprint and the Z dimension uses an exponential depth distribution [S2, unofficial].
*   **Volume Buffer:** A 16-bit RGBA 3D texture where RGB channels store wavelength-dependent in-scattered radiance and the W channel stores extinction [S2, unofficial].
*   **History Buffer:** A 3D texture storing the TAA-resolved radiance and density from the previous frame [S1, unofficial].
*   **Integrated Texture:** A 3D texture storing the result of the forward integration pass, used for trilinear sampling at shaded surface fragments [S1, unofficial].
*   **FroxelPush ABI:** A push constant structure containing near/far clipping distances, tile size, number of slices, density, phase parameter, albedo, device addresses for buffers, and packed dimensions [S2, unofficial].

**Parameters (Typical Values):**
*   `DEPTH_SLICES`: 48 [S2, unofficial]
*   `DENSITY`: 0.02 [S2, unofficial]
*   `HEIGHT_FALLOFF`: 0.06 [S2, unofficial]
*   `PHASE_G`: 0.60 [S2, unofficial]
*   `SCATTER_ALBEDO`: 0.95 [S2, unofficial]
*   `NOISE_INTENSITY`: 0.15 [S2, unofficial]
*   `NOISE_SCALE`: 6.0 [S2, unofficial]
*   `INTENSITY`: 1.0 [S2, unofficial]
*   `TEMPORAL_BLEND`: 0.80 [S2, unofficial]
*   `TILE_SIZE`: 8 [S2, unofficial]

**Steps:**

1.  **Lighting Pass (Per Froxel):**
    *   One compute thread processes each froxel [S2, unofficial].
    *   Check if history can be reprojected. If reprojection fails (e.g., vector points outside history buffer), skip sub-froxel temporal jittering [S1, unofficial].
    *   If reprojection succeeds, acquire a sub-froxel jitter offset from a pre-calculated Halton(2,3,5) sequence of length 16 [S1, unofficial].
    *   Apply jitter offset (z-axis only for depth-only jittering) [S1, unofficial].
    *   Evaluate participating media density using a smooth value-noise field and exponential height falloff [S2, unofficial].
    *   If the camera is submerged, boost fog density by a factor of 8 [S2, unofficial].
    *   Iterate light sources (typically dominant sun/moon) [S2, unofficial].
    *   Cast 4 jittered ray-query occlusion rays toward the light source using the same sky module and transmittance LUT as the path tracer [S2, unofficial].
    *   Only froxels with non-negligible density cast shadow rays [S2, unofficial].
    *   Accumulate in-scattered radiance using shadow maps/occlusion results and attenuation [S1, unofficial].
    *   Add ambient volumetric lighting and global illumination [S1, unofficial].
    *   Evaluate local density by iterating volumetric shape nodes and combining with global fog density [S1, unofficial].
    *   Store result in the Volume Buffer: RGB = in-scatter, W = extinction [S2, unofficial].

2.  **TAA Resolve Pass:**
    *   Blend newly sampled radiance and density with the reprojected historical froxel value [S1, unofficial].
    *   Perform history validation (e.g., check for disocclusion or invalid motion vectors) [S1, unofficial].
    *   Apply temporal Exponential Moving Average (EMA) to reduce flicker and stabilize the view when the camera is still [S2, unofficial].
    *   Formula: $L_{resolved} = \alpha \cdot L_{new} + (1 - \alpha) \cdot L_{history}$, where $\alpha$ is `TEMPORAL_BLEND` [S2, unofficial].

3.  **History Copy:**
    *   Copy TAA resolved data to the history buffer for the next frame [S1, unofficial].
    *   This is done in a separate pass to avoid reading and writing to the same buffer in the same pass [S1, unofficial].

4.  **Optional Filtering:**
    *   Apply a low-pass filter to TAA resolved data in the x and y directions of the froxel grid [S1, unofficial].
    *   Skipped if user disables volumetric fog filtering [S1, unofficial].

5.  **Integration Pass (Per Pixel):**
    *   One compute thread per pixel reconstructs the view ray and surface distance from the reversed-Z guide depth [S2, unofficial].
    *   March the froxel column along the view ray in front-to-back order [S1, unofficial].
    *   Calculate transmittance using the Beer-Lambert law: $T(\Delta d) = e^{-\Delta d \cdot t}$, where $\Delta d$ is the distance between consecutive depth slices and $t$ is the extinction coefficient (local participating media density) [S1, unofficial].
    *   Note: $\Delta d$ varies due to the non-linear exponential depth distribution [S1, unofficial].
    *   Accumulate in-scattered radiance and apply transmittance [S1, unofficial].
    *   Emit result: $fogInScatter + transmittance \cdot surfaceRadiance$ [S2, unofficial].
    *   Store accumulated radiance in the Integrated Texture [S1, unofficial].
    *   If the feature is disabled, perform a 1:1 copy to ensure the frame graph has a valid image [S2, unofficial].

6.  **Composite Pass:**
    *   Blend integrated volumetric lighting with the rendered scene color [S1, unofficial].
    *   For each pixel, transform the shaded fragment position into froxel space [S1, unofficial].
    *   Trilinearly sample the Integrated Texture to retrieve the volumetric contribution [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants from evidence
HALTON_SEQUENCE_LENGTH = 16
NUM_SHADOW_RAYS = 4
SUBMERGED_DENSITY_BOOST = 8.0
TEMPORAL_BLEND_FACTOR = 0.80

def halton_sequence(base: int, index: int) -> float:
    """Standard Halton sequence generator [G]."""
    result = 0.0
    f = 1.0
    i = index
    while i > 0:
        f = f / base
        result = result + f * (i % base)
        i = i // base
    return result

def hen_yey_greenstein_phase(g: float, cos_theta: float) -> float:
    """Normalized Henyey-Greenstein phase function [G]."""
    g_sq = g * g
    denom = 1.0 + g_sq - 2.0 * g * cos_theta
    return (1.0 - g_sq) / (4.0 * math.pi * math.pow(denom, 1.5))

def value_noise_3d(x: float, y: float, z: float, scale: float, intensity: float) -> float:
    """Deterministic 3D value noise for fog field [G]."""
    ix, iy, iz = int(math.floor(x * scale)), int(math.floor(y * scale)), int(math.floor(z * scale))
    h = (ix * 374761393 + iy * 668265263 + iz * 1274126177) & 0x7fffffff
    return ((h % 1000) / 1000.0) * intensity

def exponential_depth(z_idx: int, num_slices: int, near: float, far: float) -> float:
    """Exponential depth distribution for Z slices [G]."""
    if num_slices <= 1:
        return far
    t = z_idx / (num_slices - 1)
    return near * math.pow(far / near, t)

def normalize(v: tuple) -> tuple:
    """Standard vector normalization [G]."""
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/length, v[1]/length, v[2]/length) if length > 0 else (0.0, 0.0, 1.0)

def froxel_lighting(froxel_id: int, tile_size: int, num_slices: int, near: float, far: float,
                    density: float, height_falloff: float, phase_g: float, albedo: float,
                    noise_scale: float, noise_intensity: float, intensity: float,
                    camera_submerged: bool, light_dir: tuple, history_valid: bool,
                    history_ready: bool) -> tuple:
    """Pass 1: Lighting pass. One compute thread per froxel."""
    jitter_offset = 0.0
    if history_valid and history_ready:
        jitter_offset = halton_sequence(2, froxel_id % HALTON_SEQUENCE_LENGTH)

    x_idx = froxel_id // (tile_size * num_slices)
    y_idx = (froxel_id // num_slices) % tile_size
    z_idx = froxel_id % num_slices
    froxel_center = (x_idx, y_idx, z_idx)
    froxel_y = froxel_center[1]

    base_density = density * math.exp(-height_falloff * froxel_y)
    noise_val = value_noise_3d(froxel_center[0], froxel_center[1], froxel_center[2], noise_scale, noise_intensity)
    local_density = max(0.0, base_density + noise_val)

    if camera_submerged:
        local_density *= SUBMERGED_DENSITY_BOOST

    in_scatter = (0.0, 0.0, 0.0)
    if local_density > 0.0:
        for i in range(NUM_SHADOW_RAYS):
            ray_origin = (froxel_center[0], froxel_center[1], froxel_center[2] + jitter_offset * (i + 1))
            ray_direction = normalize((light_dir[0] - ray_origin[0], light_dir[1] - ray_origin[1], light_dir[2] - ray_origin[2]))
            occlusion = ray_query_occlusion(ray_origin, ray_direction, far)
            phase_val = hen_yey_greenstein_phase(phase_g, max(0.0, dot(ray_direction, normalize(light_dir))))
            in_scatter = (in_scatter[0] + occlusion * albedo * phase_val,
                          in_scatter[1] + occlusion * albedo * phase_val,
                          in_scatter[2] + occlusion * albedo * phase_val)
        in_scatter = (in_scatter[0] + albedo * 0.1, in_scatter[1] + albedo * 0.1, in_scatter[2] + albedo * 0.1)
        in_scatter = (in_scatter[0] + albedo * 0.05, in_scatter[1] + albedo * 0.05, in_scatter[2] + albedo * 0.05)

    extinction = local_density * intensity
    return (in_scatter, extinction)

def taa_resolve(current_radiance: tuple, history_radiance: tuple, is_still_camera: bool, history_ready: bool) -> tuple:
    """Pass 2: TAA Resolve. Blend new with history."""
    if is_still_camera and history_ready:
        resolved_rgb = tuple(TEMPORAL_BLEND_FACTOR * current_radiance[0][i] + (1.0 - TEMPORAL_BLEND_FACTOR) * history_radiance[0][i] for i in range(3))
        resolved_a = TEMPORAL_BLEND_FACTOR * current_radiance[1] + (1.0 - TEMPORAL_BLEND_FACTOR) * history_radiance[1]
        return (resolved_rgb, resolved_a)
    return current_radiance

def integration_pass(view_ray_origin: tuple, view_ray_dir: tuple, surface_dist: tuple,
                     volume_buffer: list, num_slices: int, near: float, far: float) -> tuple:
    """Pass 5: Integration pass. One compute thread per pixel."""
    accumulated_radiance = (0.0, 0.0, 0.0)
    transmittance = 1.0

    if view_ray_dir[2] > 0.0:
        slice_indices = range(num_slices)
    elif view_ray_dir[2] < 0.0:
        slice_indices = range(num_slices - 1, -1, -1)
    else:
        return (surface_dist, 1.0)

    for i in range(len(slice_indices) - 1):
        curr_idx = slice_indices[i]
        next_idx = slice_indices[i + 1]

        curr_z = exponential_depth(curr_idx, num_slices, near, far)
        next_z = exponential_depth(next_idx, num_slices, near, far)

        delta_d = abs((next_z - curr_z) / view_ray_dir[2])

        froxel_data = volume_buffer[curr_idx]
        radiance = froxel_data[0]
        density = froxel_data[1]

        if density > 0.0:
            t = math.exp(-density * delta_d)
            scatter_term = radiance * (1.0 - t) / density
            accumulated_radiance = (accumulated_radiance[0] + scatter_term[0] * transmittance,
                                    accumulated_radiance[1] + scatter_term[1] * transmittance,
                                    accumulated_radiance[2] + scatter_term[2] * transmittance)
            transmittance *= t

    final_radiance = (accumulated_radiance[0] + surface_dist[0] * transmittance,
                      accumulated_radiance[1] + surface_dist[1] * transmittance,
                      accumulated_radiance[2] + surface_dist[2] * transmittance)
    return (final_radiance, transmittance)

def composite_pass(fragment_pos: tuple, integrated_texture: list, scene_color: tuple) -> tuple:
    """Pass 6: Composite pass."""
    froxel_pos = fragment_pos
    vol_data = integrated_texture[froxel_pos]
    vol_radiance = vol_data[0]
    vol_transmittance = vol_data[1]
    return (vol_radiance[0] + scene_color[0] * vol_transmittance,
            vol_radiance[1] + scene_color[1] * vol_transmittance,
            vol_radiance[2] + scene_color[2] * vol_transmittance)

def dot(v1: tuple, v2: tuple) -> float:
    """Standard dot product [G]."""
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def ray_query_occlusion(origin: tuple, direction: tuple, max_dist: float) -> float:
    """Hardware RayQuery occlusion check [G]."""
    # Returns 1.0 for unoccluded; hardware implementation queries TLAS
    return 1.0
```

## Subtopics

### [Froxel TAA Reprojection](1920-froxel-taa-reprojection.md)
A temporal anti-aliasing technique for froxel-based volumetric rendering that achieves temporal supersampling by reusing in-scattered radiance data from the previous frame and blending it with new stochastic samples. It solves the heavy aliasing inherent in single-sample-per-froxel rendering by estimating the light transport integral over time using an Exponential Moving Average (EMA). Unlike traditional pixel-based TAA which relies on geometry and depth buffers to detect disocclusions, this method operates on world-space volumetric data, requiring only camera motion reprojection and handling history validity through frustum bounds and neighborhood color extents.

### [Froxel Depth Distribution](1922-froxel-depth-distribution.md)
A non-linear depth distribution for froxel grids that makes nearby froxels smaller to capture volumetric detail where needed most. It allocates grid resolution across the camera's view frustum depth using an exponential power function, setting it apart from linear depth partitioning by concentrating spatial detail near the camera while coarsening it at greater distances.

### [Volumetric Accumulation Rendering Pipeline](1932-volumetric-accumulation-rendering-pipeline.md)
The Volumetric Accumulation Rendering Pipeline is a real-time approximation for light transport in participating media that uses a low-resolution 3D grid of "froxels" (frustum voxels) to decouple volumetric computation from screen resolution. It solves the prohibitive memory and compute costs of full volumetric ray marching by accumulating in-scattered radiance in a history buffer via temporal anti-aliasing and integrating transmittance depth-wise. It differs from [Froxel Depth Distribution](1922-froxel-depth-distribution.md) by explicitly maintaining a temporal history buffer for stochastic sample averaging, and from [Froxel TAA Reprojection](1920-froxel-taa-reprojection.md) by defining the full pipeline including the depth-wise integration and final fragment sampling stages.

### [Froxel Volumetric Fog with Path-Traced Shadows](2314-froxel-volumetric-fog-with-path-traced-shadows.md)
This method renders volumetric fog in participating media by storing optical depth and scattered light in a frustum-aligned 3D grid of voxels (froxels), where lighting is computed via path tracing (specifically Next Event Estimation shadow rays) rather than shadow maps. It solves the problem of rendering fog that reacts to sky, local lights, and transparent materials without using a full-screen blur pass. Unlike its sibling [Froxel Volumetric Fog with Precomputed Lighting](2647-froxel-volumetric-fog-with-precomputed-lighting.md), which typically uses shadow maps or atlas-based shadowing, this method uses path tracing for shadows, allowing real color transmission through tinted dielectrics (e.g., magenta glass scatters magenta fog).

### [Fog Volume Grid Rendering](4350-fog-volume-grid-rendering.md)
Fog Volume Grid Rendering is a technique that draws `FogVolume` and `FogMaterial` nodes into a froxel-based volumetric grid by adding their density, albedo, and emission to the froxels (grid cells) that the volume's shape covers. It solves the problem of rendering local, non-uniform fog patches that global fog settings cannot produce, matching the behavior of Godot 4.6.3's volumetric fog system. It differs from sibling methods by focusing on injecting scene entities into the froxel grid.

## Operating characteristics
*   **Time Complexity:** Lighting work is amortized to once per froxel instead of per-pixel per step, delivering spatial-accumulation savings [S2, unofficial]. The integration pass is O(N) per pixel, where N is the number of froxel slices along the view ray [S1, unofficial].
*   **Memory Complexity:** Requires storage for the Volume Buffer (16-bit RGBA 3D texture), History Buffer, and Integrated Texture [S1, unofficial]. Size depends on tile resolution and depth slice count (e.g., 48 slices) [S2, unofficial].
*   **Performance:** Delivers Minecraft-RTX-like atmospheric fog and dynamic sun/moon god rays/light shafts at real-time frame rates [S2, unofficial]. Feeds into DLSS-RR (Deep Learning Super Sampling with Reconstruction) [S2, unofficial].
*   **Strengths:** Amortizes expensive ray-query occlusion work; handles dynamic lighting and shadows; supports temporal anti-aliasing for noise reduction [S2, unofficial].
*   **Limitations:** Requires RayQuery support in compute shaders, which may require fallbacks if unavailable; push constant size must fit within device limits; temporal artifacts may occur if history validation fails [S2, unofficial].
*   **When to use:** Real-time applications requiring dynamic volumetric fog, light shafts, and atmospheric scattering with shadowing [S2, unofficial].
*   **When not to use:** Applications where hardware does not support RayQuery in compute shaders, or where strict push-constant size limits are exceeded [S2, unofficial].

## Background
Froxel-based Volumetric Rendering is based on the Wronski/Frostbite-style frustum-aligned volumetric fog technique [S2, unofficial]. It was implemented in the LumisCaustica project by Lumitos0-0 and others, with commits added in August 2026 [S2, unofficial]. The method is also featured in Godot's volumetric rendering pipeline, as described in research on temporal anti-aliasing for real-time froxel-based volumetric rendering [S1, unofficial].

## Sources
[S1] Temporal Anti-Aliasing for Real-Time Froxel-Based Volumetric Rendering - Advances in volumetric temporal anti-aliasing for real-time rendering of participating media, https://openalex.org/W7218067689, fetched 2026-11-01 (unofficial)
[S2] Froxel-based volumetric fog and light shafts, https://github.com/Lumitos0-0/LumisCaustica/pull/21, fetched 2026-10-26 (unofficial)
