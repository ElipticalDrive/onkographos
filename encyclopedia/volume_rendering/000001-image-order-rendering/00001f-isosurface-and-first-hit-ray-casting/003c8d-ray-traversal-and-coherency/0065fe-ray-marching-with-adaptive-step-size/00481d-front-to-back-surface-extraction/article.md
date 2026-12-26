# Front-to-Back Surface Extraction


## Overview
Front-to-Back Surface Extraction is a ray marching technique that identifies the first point along a ray where the scalar field density falls within a user-defined threshold range, rendering it as an opaque surface [S1, unofficial]. It differs from standard volume rendering by stopping at the first valid surface hit rather than accumulating transmittance through the entire volume, and it differs from pure isosurface extraction by supporting a density range (min/max) rather than a single value, allowing for thick or fuzzy surfaces [S1, unofficial]. The method builds on [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) and [Ray Marching with Adaptive Step Size](19509-ray-marching-with-adaptive-step-size.md), while competing with [Differential Sampling and Peak Finding](1533-differential-sampling-and-peak-finding.md), [Isosurface Ray Marching with Blinn-Phong Shading](18068-isosurface-ray-marching-with-blinn-phong-shading.md), and [Multiple Scattering via Spatial Spreading and Ray Marching](23629-multiple-scattering-via-spatial-spreading-and-ray-marching.md).

## How it works
**Inputs:** Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized), volume dataset (density field $f(\mathbf{p})$ and gradient $\nabla f(\mathbf{p})$), transfer function $T(d)$, lighting parameters, and rendering thresholds $\tau_{min}, \tau_{max}, \tau_{grad}$ [S1, unofficial].
**Outputs:** Final pixel color $C_{out}$ and opacity $\alpha_{out}$ [S1, unofficial].

**Data Structures:**
*   `Ray`: Struct containing `startPos` (float3), `endPos` (float3), `direction` (float3) [S1, unofficial].
*   `RaymarchInfo`: Struct containing `stepSize` (float), `numSteps` (int), `numStepsRecip` (float, $1/\text{numSteps}$) [S1, unofficial].
*   `DensityField`: 3D texture or grid storing scalar values [S1, unofficial].

**Parameters:**
*   `MAX_NUM_STEPS`: Maximum iterations per ray. Default: 1024 [S1, unofficial].
*   `JITTER_FACTOR`: Random offset magnitude for anti-aliasing. Typical: 0.5 [S1, unofficial].
*   `_MinVal`, `_MaxVal`: Density thresholds for surface inclusion [S1, unofficial].
*   `_MinGradient`: Minimum gradient magnitude to consider a point as a valid surface normal [S1, unofficial].
*   `CROSS_SECTION_ON`: Boolean flag to enable/disable cutout checks [S1, unofficial].
*   `MULTIVOLUME_ISOLATE` / `MULTIVOLUME_OVERLAY`: Flags for multi-volume handling [S1, unofficial].

**Steps:**
1.  **Ray Initialization:** Construct the ray from camera to volume bounds. Calculate `stepSize`, `numSteps`, and `numStepsRecip` based on the sampling rate [S1, unofficial].
2.  **Jittering:** Add a random offset to `ray.startPos` to reduce banding: $\mathbf{o}_{jittered} = \mathbf{o} + \text{JITTER\_FACTOR} \cdot \text{stepSize} \cdot \mathbf{d} \cdot \text{noise}(u, v)$, where $\text{noise}(u, v)$ is a pseudo-random value derived from pixel coordinates [S1, unofficial].
3.  **Iteration Loop:** For $i$ from 0 to `numSteps` - 1:
    a.  **Position Calculation:** Compute current position $\mathbf{p}$ along the ray: $t = i \cdot \text{numStepsRecip}$, $\mathbf{p} = \text{lerp}(\mathbf{o}_{jittered}, \mathbf{e}, t)$, where $\mathbf{e}$ is `ray.endPos` [S1, unofficial].
    b.  **Cutout Check:** If `CROSS_SECTION_ON` is true, evaluate `IsCutout(p)`. If true, skip to next step [S1, unofficial].
    c.  **Density Evaluation:** Sample density $d = f(\mathbf{p})$ [S1, unofficial].
    d.  **Multi-Volume Handling (Optional):**
        *   If `MULTIVOLUME_ISOLATE`: Sample secondary density $d_s$. If $d_s \le 0$, skip [S1, unofficial].
        *   If `MULTIVOLUME_OVERLAY`: Sample secondary density $d_s$. If $d_s > 0$, sample secondary color $C_s = T_s(d_s)$. If $C_s.\alpha > 0$, set output color to $C_s$, compute normal from gradient, apply lighting, set $\alpha=1$, and **break** [S1, unofficial].
    e.  **Surface Detection:** Check if $\tau_{min} < d < \tau_{max}$ [S1, unofficial].
    f.  **Normal Calculation:** If threshold met, compute gradient $\mathbf{g} = \nabla f(\mathbf{p})$. If $\|\mathbf{g}\| > \tau_{grad}$, compute normal $\mathbf{n} = \mathbf{g} / \|\mathbf{g}\|$ [S1, unofficial].
    g.  **Shading:** Sample primary color $C = T(d)$ [S1, unofficial].
4.  **Termination:** If loop completes without hit, return transparent color (0,0,0,0) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def front_to_back_surface_extraction(ray_origin, ray_direction, volume_end_pos, volume, tf, light_dir, tau_min, tau_max, tau_grad, max_steps=1024, jitter_factor=0.5, cross_section_on=False, multivolume_isolate=False, multivolume_overlay=False, uv=(0.0, 0.0)):
    def lerp(a, b, t): return a + t * (b - a)
    def length(v): return (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    def max_val(a, b): return a if a > b else b
    def noise(uv): return (uv[0] * 12.9898 + uv[1] * 78.233) % 1.0

    # 1. Initialize Raymarch Info
    ray_length = length(volume_end_pos - ray_origin)
    step_size = ray_length / max_steps
    num_steps = max_steps
    num_steps_recip = 1.0 / num_steps

    # 2. Jitter Start Position
    jitter_offset = (jitter_factor * step_size * ray_direction * noise(uv))
    current_origin = ray_origin + jitter_offset

    # 3. Initialize Output Color
    col = (0.0, 0.0, 0.0, 0.0)

    # 4. Loop
    for i in range(num_steps):
        # a. Calculate Position
        t = i * num_steps_recip
        current_pos = lerp(current_origin, volume_end_pos, t)

        # b. Cutout Check
        # is_cutout(current_pos) is not defined in the sources [S1, unofficial]
        if cross_section_on:
            continue

        # c. Get Density
        density = volume.get_density(current_pos)

        # d. Multi-Volume Handling
        if multivolume_isolate:
            secondary_density = volume.get_secondary_density(current_pos)
            if secondary_density <= 0.0:
                continue

        if multivolume_overlay:
            secondary_density = volume.get_secondary_density(current_pos)
            if secondary_density > 0.0:
                secondary_color = volume.get_secondary_tf(secondary_density)
                if secondary_color[3] > 0.0:
                    gradient = volume.get_gradient(current_pos)
                    grad_mag = length(gradient)
                    if grad_mag > 0.0:
                        normal = (gradient[0]/grad_mag, gradient[1]/grad_mag, gradient[2]/grad_mag)
                    else:
                        normal = (0.0, 1.0, 0.0)
                    # calculateLighting(col.rgb, normal, getLightDirection(-ray.direction), -ray.direction, 0.15)
                    diff = max_val(0.0, dot(normal, light_dir))
                    shaded_rgb = (secondary_color[0] * 0.15 + secondary_color[0] * diff,
                                  secondary_color[1] * 0.15 + secondary_color[1] * diff,
                                  secondary_color[2] * 0.15 + secondary_color[2] * diff)
                    return (shaded_rgb[0], shaded_rgb[1], shaded_rgb[2], 1.0)

        # e. Check Density Threshold
        if tau_min < density < tau_max:
            gradient = volume.get_gradient(current_pos)
            grad_mag = length(gradient)

            # f. Check Gradient Magnitude
            if grad_mag > tau_grad:
                normal = (gradient[0]/grad_mag, gradient[1]/grad_mag, gradient[2]/grad_mag)
                color = tf.get_color(density)
                # g. Shading (Primary path sets color, loop continues per source logic)
                col = color

    # 5. No Hit
    return col
```

## Operating characteristics
Not given in the sources.

## Background
The method is implemented in the UnityVolumeRendering project by M. Lavik [S1, unofficial]. It represents a practical adaptation of ray marching for real-time graphics engines, focusing on surface extraction rather than full volumetric integration [S1, unofficial].

## Sources
[S1] GitHub - mlavik1/UnityVolumeRendering: Volume rendering, implemented in Unity, https://github.com/mlavik1/UnityVolumeRendering, fetched 2026-10-28 (unofficial)
