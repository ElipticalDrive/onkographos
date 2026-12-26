# Single-pass Raycasting

Also called: Direct Volume Rendering via Raycasting, Single Pass GPU Ray Casting, Single execution ray casting, Single-pass rendering

## Overview
Single-pass raycasting is a direct volume rendering technique that generates one ray per pixel, samples a 3D texture along the ray, and composites the results in a single GPU rendering pass to produce a 2D image [S2, unofficial]. It distinguishes itself from multi-pass approaches by avoiding temporary framebuffers for intermediate ray results, thereby addressing the low efficiency of multi-pass pipelines on modern graphics hardware [S4].

## How it works

### Inputs and Outputs
**Inputs:**
*   **Volume Data:** A 3D grid of scalar values loaded from a `Uint16Array` where the first three elements are dimensions ($W, H, D$) and the remaining elements are voxel values normalized by dividing by 4095.0 [S2, unofficial]. The data is stored in a `THREE.Data3DTexture` with format `THREE.RedFormat`, type `THREE.FloatType`, and linear filtering [S2, unofficial].
*   **Camera:** Eye position and projection parameters [S2, unofficial].
*   **Lighting:** Light position (often fixed at the camera position in basic implementations) and color [S5].
*   **Parameters:** Uniforms controlling rendering mode, thresholds, step size, and transfer functions [S2, unofficial][S5].

**Outputs:**
*   **2D Image:** A color buffer where each pixel contains the accumulated color and opacity from the ray traversal [S2, unofficial].

### Data Structures
The implementation relies on the following structures and uniforms:

1.  **Volume Texture (`sampler3D volume_data`):**
    *   Dimensions: $W \times H \times D$.
    *   Coordinate space: Unit cube $[0,1]^3$ [S2, unofficial].
2.  **Transfer Function Textures (`sampler2D`):**
    *   Lookup tables for color and opacity based on density and gradient magnitude [S5].
    *   Resolution controlled by `TransferSize` [S5].
3.  **Ray Entry/Exit Textures (FBOs):**
    *   Textures storing ray entry and exit positions for each fragment [S5].
    *   Resolution controlled by `FBOSize` [S5].
4.  **Uniforms:**
    *   `volume_size`: `vec3` containing the dimensions of the volume [S2, unofficial].
    *   `render_mode`: `int` (0 for First Hit, 1 for MIP) [S2, unofficial].
    *   `u_renderthreshold`: `float` iso-value threshold for First Hit mode [S2, unofficial].
    *   `StepSize`: `float` spatial distance between samples [S5].
    *   `MaxSamples`: `int` limit on samples per ray [S5].
    *   `Minclip`: `float` threshold to discard low-density samples [S5].
    *   `Apply Noise`: `bool` toggle for stochastic ray shifting [S5].
    *   `GradDelta`: `vec3` offsets for gradient computation [S5].
    *   `Threshold (Shadows)`: `float` occlusion threshold for shadow rays [S5].
    *   `Quality (Shadows)`: `int` (0-100) controlling shadow ray sample count [S5].

### Numbered Steps

1.  **Initialization and Coordinate Transformation:**
    *   Transform the camera eye position into the volume's unit cube space [S2, unofficial]. The transformed eye position is calculated as:
        $$ \text{transformed\_eye} = \frac{\text{cameraPosition}}{\text{volume\_size}} + (0.5, 0.5, 0.5) $$
        [S2, unofficial]
    *   For each fragment (pixel), calculate the ray direction in unit cube space [S2, unofficial]. The fragment position is normalized to $[0,1]$ [G]. The direction is:
        $$ \vec{vray\_dir} = \frac{\text{position}}{\text{volume\_size}} + (0.5, 0.5, 0.5) - \text{transformed\_eye} $$
        [S2, unofficial]
    *   *Note:* In some implementations, ray entry and exit positions are pre-rendered to textures (FBOs) and looked up in the fragment shader to compute directions [S5].

2.  **Ray-Box Intersection:**
    *   Calculate the intersection of the view ray with the unit cube bounds $[0,1]^3$ [S2, unofficial].
    *   If the ray does not intersect the cube ($t_{hit.x} > t_{hit.y}$), discard the fragment [S2, unofficial].
    *   Set the starting parameter $t = \max(t_{hit.x}, 0.0)$ [S2, unofficial].

3.  **Step Size Calculation:**
    *   Compute the step size $dt$ to ensure consistent sampling relative to the grid:
        $$ dt = \min \left( \frac{1}{W |v_x|}, \frac{1}{H |v_y|}, \frac{1}{D |v_z|} \right) $$
        where $\vec{v} = (v_x, v_y, v_z)$ is the ray direction and $W,H,D$ are volume dimensions [S2, unofficial].

4.  **Ray Marching Loop:**
    *   Initialize accumulation variables: `alpha = 0.0`, `color = (0,0,0)` [G].
    *   Initialize previous sample point `pointN0` and value `valueN0` at the start position [S2, unofficial].
    *   Iterate while $t < t_{hit.y}$ and sample count $< MaxSamples$:
        a.  **Stochastic Shifting:** If `Apply Noise` is true, perturb the ray position slightly to reduce banding artifacts [S5].
        b.  **Advance Ray:** Calculate next position `pointN1 = pointN0 + ray_dir * dt` [S2, unofficial].
        c.  **Sample Volume:** Read value `valueN1 = sample_volume(pointN1)` [S2, unofficial].
        d.  **Minclip Check:** If `valueN1 < Minclip`, continue to next sample (discard) [S5].
        e.  **Mode-Specific Processing:**
            *   **First Hit Mode (`render_mode == 0`):**
                *   If `valueN1 > u_renderthreshold`:
                    *   Interpolate to find the exact surface position $t_{surf}$ where the value equals the threshold:
                        $$ t_{surf} = t - dt \cdot \frac{valueN1 - u\_renderthreshold}{valueN1 - valueN0} $$
                        [S2, unofficial]
                    *   Calculate the surface normal using central differences (gradient) at the surface point [G]. Gradient computation uses offsets defined by `GradDelta` [S5].
                    *   Compute lighting (diffuse/specular) using the normal and light direction [S5].
                    *   Apply transfer function to map density to color [S5].
                    *   Set final pixel color to the lit surface color and break the loop [S2, unofficial].
                *   Else: Update `valueN0 = valueN1`, `pointN0 = pointN1`, $t += dt$.
            *   **MIP Mode (`render_mode == 1`):**
                *   Track the maximum value encountered along the ray [S2, unofficial].
                *   Update `max_val = max(max_val, valueN1)` [S2, unofficial].
                *   Continue to next sample.
                *   After loop, apply transfer function to `max_val` to determine color [S2, unofficial].
        f.  **Shadow Rays (Optional):**
            *   For each sample, cast a shadow ray towards the light source [S5].
            *   Sample along the shadow ray until a density value exceeds `Threshold (Shadows)` [S5].
            *   Number of samples controlled by `Quality (Shadows)` [S5].
            *   Modulate lighting based on occlusion [S5].

5.  **Transfer Function Application:**
    *   Map the final scalar value (surface value for First Hit, max value for MIP) to color and opacity using the transfer function lookup tables [S5].
    *   The transfer function allows arbitrary modulation of density and gradient magnitude lookups [S5].
    *   Default color mapping may use the Viridis colormap [S2, unofficial].

6.  **Compositing:**
    *   In First Hit mode, the result is the color of the first surface hit [S2, unofficial].
    *   In MIP mode, the result is the color corresponding to the maximum intensity [S2, unofficial].
    *   Standard front-to-back alpha compositing is not explicitly detailed for the final pixel in the provided code snippets for First Hit/MIP modes, as they are "single hit" or "max" projections rather than volumetric integration [S2, unofficial]. The provided code for First Hit breaks on hit, and MIP takes the max, implying no alpha blending accumulation in the loop for these specific modes [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def single_pass_raycasting(camera_position, volume_size, position, render_mode, u_renderthreshold, minclip, apply_noise, grad_delta, light_position, shininess, light_color, ambient, sample_volume, apply_transfer_function, intersect_box, MaxSamples):
    # 1. Transform eye to unit cube space
    transformed_eye = camera_position / volume_size + vec3(0.5, 0.5, 0.5)

    # 2. Calculate ray direction in unit cube space
    ray_dir = (position / volume_size) + vec3(0.5, 0.5, 0.5) - transformed_eye

    # 3. Intersect ray with unit cube [0,1]^3
    t_hit = intersect_box(transformed_eye, ray_dir)
    if t_hit[0] > t_hit[1]:
        return vec4(0.0, 0.0, 0.0, 1.0)  # Discard

    t_start = max(t_hit[0], 0.0)

    # 4. Calculate step size (handle zero direction components)
    safe_dir = vec3(max(1e-6, abs(ray_dir.x)), max(1e-6, abs(ray_dir.y)), max(1e-6, abs(ray_dir.z)))
    dt_vec = vec3(1.0) / (volume_size * safe_dir)
    dt = min(dt_vec.x, min(dt_vec.y, dt_vec.z))

    # 5. Initialize variables
    alpha = 0.0
    color = vec3(0.0)
    pointN0 = transformed_eye + t_start * ray_dir
    valueN0 = sample_volume(pointN0)
    max_val = float('-inf')
    sample_count = 0

    # 6. Ray Marching Loop
    t = t_start
    while t < t_hit[1] and sample_count < MaxSamples:
        # Stochastic shifting if enabled
        if apply_noise:
            pointN1 = pointN0 + ray_dir * dt + vec3(random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5))
        else:
            pointN1 = pointN0 + ray_dir * dt

        valueN1 = sample_volume(pointN1)

        # Minclip check
        if valueN1 < minclip:
            pointN0 = pointN1
            valueN0 = valueN1
            t += dt
            sample_count += 1
            continue

        if render_mode == 0:  # First Hit
            if valueN1 > u_renderthreshold:
                # Interpolate surface position
                linear_interpolation = (u_renderthreshold - valueN0) / (valueN1 - valueN0)
                t_surf = t - dt * linear_interpolation
                surface_pos = pointN0 + ray_dir * (t - t_surf)

                # Calculate gradient for normal [G]
                grad = (sample_volume(surface_pos + grad_delta) - sample_volume(surface_pos - grad_delta)) / (2.0 * grad_delta)
                normal = normalize(grad)

                # Lighting (single scattering model)
                light_dir = normalize(light_position - surface_pos)
                diffuse = max(dot(normal, light_dir), 0.0)
                specular = pow(max(dot(reflect(-light_dir, normal), -ray_dir), 0.0), shininess)

                # Transfer function [G]
                tf_color = apply_transfer_function(valueN1)
                color = tf_color * (ambient + diffuse * light_color + specular * light_color)
                break  # Exit loop on first hit
            else:
                pointN0 = pointN1
                valueN0 = valueN1
        elif render_mode == 1:  # MIP
            if valueN1 > max_val:
                max_val = valueN1
            pointN0 = pointN1
            valueN0 = valueN1

        t += dt
        sample_count += 1

    # 7. Final Output
    if render_mode == 1:
        color = apply_transfer_function(max_val)

    return vec4(color, 1.0)
```

### Parameters
*   **StepSize:** Controls spatial distance between samples. Higher values reduce quality but increase speed [S5].
*   **MaxSamples:** Limits the total number of samples per ray to prevent infinite loops or excessive computation [S5].
*   **u_renderthreshold:** Iso-value threshold for First Hit rendering. Only values above this trigger surface detection [S2, unofficial].
*   **Minclip:** Threshold below which samples are discarded (treated as empty) [S5].
*   **FBOSize:** Resolution of textures storing ray entry/exit positions [S5].
*   **TransferSize:** Resolution of transfer function lookup textures [S5].
*   **Apply Noise:** Boolean to enable stochastic ray shifting, reducing banding artifacts [S5].
*   **GradDelta:** Offsets for finite difference gradient calculation [S5].
*   **Threshold (Shadows):** Density value for shadow ray occlusion [S5].
*   **Quality (Shadows):** Number of samples for shadow ray traversal (0-100) [S5].

### Edge Cases and Pitfalls
*   **Data Loading:** Volume data is often stored in a `Uint16Array` with the first 3 elements as dimensions [S2, unofficial]. The voxel values must be normalized by dividing by 4095.0 to fit in the $[0,1]$ range expected by the texture [S2, unofficial].
*   **Precision:** The reference implementation uses `highp float` precision in shaders [S2, unofficial].
*   **Banding Artifacts:** Regular sampling can cause banding [S5]. Stochastic ray shifting (`Apply Noise`) is used to mitigate this [S5].
*   **Memory Limits:** Single-pass approaches require the entire working set to fit into the cache [S1]. Large volumes may exceed GPU texture memory [S3, unofficial]. Hierarchical grid representations or out-of-core techniques are needed for very large datasets [S3, unofficial].

## Operating characteristics

*   **Time Complexity:** $O(P \cdot S)$, where $P$ is the number of pixels and $S$ is the number of samples per ray [G]. Shadow rays add a factor of $S_{shadow}$ per sample [S5].
*   **Memory Complexity:** $O(V)$ for the volume texture, where $V$ is the number of voxels [G]. Additional memory is used for FBOs and transfer function lookup tables [S5].
*   **Performance:** Single-pass solutions are more efficient than multi-pass approaches on modern GPUs because they avoid the overhead of rendering to and reading from temporary framebuffers [S4].
*   **Strengths:** High flexibility (custom shaders), real-time potential on capable hardware, accurate lighting and transfer functions [S2, unofficial][S5].
*   **Limitations:** Performance degrades with high resolution, large volumes, or complex lighting (shadow rays). Memory bound for very large volumes [S3, unofficial].
*   **When to use:** Real-time visualization of moderate-sized volumes, interactive exploration, spectral DVR [S2, unofficial][S4].

## Background

*   **Origin:** The concept of single-pass GPU raycasting was developed to address the inefficiencies of multi-pass rendering pipelines on graphics hardware [S4].
*   **Key Contributors:** Stegmaier and colleagues extended the framework to spectral DVR using Kubelka–Munk theory [S4]. Hadwiger et al. used single-pass raycasting for implicit isosurfaces on rectilinear grids [S4]. Roettger et al. built a real-time raycaster with adaptive pre-integrated voxel classification [S4].
*   **History:** Early GPU-based solutions relied on multiple rendering passes [S4]. Single-pass techniques emerged to improve efficiency and flexibility [S4].
*   **Usage:** Used in VStudio as the primary direct volume rendering method [S5]. Extended for spectral DVR [S4].

## Sources

[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, https://github.com/Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, fetched 2026-10-26 (unofficial)
[S3] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S4] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S5] VStudio - A Framework for Interactive Volume Visualization, https://www.cg.tuwien.ac.at/courses/Visualisierung/2008-2009/Beispiel1/Hausmair/index.html, fetched 2026-10-27
