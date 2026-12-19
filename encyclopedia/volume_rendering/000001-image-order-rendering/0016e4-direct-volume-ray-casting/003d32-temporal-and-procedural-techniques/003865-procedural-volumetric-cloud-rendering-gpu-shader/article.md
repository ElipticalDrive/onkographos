# Procedural Volumetric Cloud Rendering (GPU Shader)

Also called: CloudRendererProcedural, Procedural GPU Implementation

## Overview
Procedural Volumetric Cloud Rendering is a GPU-based direct volume ray casting technique that computes cloud density and lighting on-the-fly by sampling a 3D noise texture using Fractal Brownian Motion (fBm) at each sample point [S1, unofficial]. It solves the problem of rendering dynamic, high-resolution clouds with a low memory footprint by evaluating noise procedurally during the ray march rather than relying on large pre-baked density volumes [S1, unofficial]. It differs from CPU-side marching by leveraging parallel GPU execution for real-time performance [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera world position, normalized ray direction, cloud volume bounding box (`_CloudVolumeMinBound`, `_CloudVolumeMaxBound`), sun direction (`_SunDirection`), background color, and procedural parameters: `_AbsorptionCoefficient`, `_ScatterFactor`, `Cloud Scale`, `Octave Count`, `Wind Speed`, `step_size`, and `max_steps` [S1, unofficial].
*   **Outputs:** A final pixel color (`float4`) representing the cloud with alpha transparency, composited over the original scene background [S1, unofficial].

**Data Structures:**
*   **Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$, where $\mathbf{d}$ is normalized [S1, unofficial].
*   **Bounding Box:** Axis-aligned box defined by minimum $\mathbf{b}_{min}$ and maximum $\mathbf{b}_{max}$ vectors [S1, unofficial].
*   **Noise Texture:** A 3D texture (`_NoiseTex`) storing base noise values (e.g., Worley noise) [S1, unofficial].

**Numbered Steps:**

1.  **Ray Initialization:**
    *   Retrieve the original background color from the screen buffer [S1, unofficial].
    *   Set ray origin $\mathbf{o}$ to the camera world position [S1, unofficial].
    *   Compute ray direction $\mathbf{d}$ and **normalize** it. Failure to normalize causes the ray to step past the volume instantly due to large unnormalized values relative to the far clip plane [S1, unofficial].

2.  **Ray-Box Intersection:**
    *   Use the slab method to find entry ($t_{entry}$) and exit ($t_{exit}$) distances along the ray [S1, unofficial].
    *   Calculate entry/exit for each axis:
        $$ t_{min,x} = \frac{b_{min,x} - o_x}{d_x}, \quad t_{max,x} = \frac{b_{max,x} - o_x}{d_x} $$
        Compute $t_{min,y}, t_{max,y}$ and $t_{min,z}, t_{max,z}$ analogously [S1, unofficial].
    *   Determine global entry and exit:
        $$ t_{entry} = \max(t_{min,x}, t_{min,y}, t_{min,z}) $$
        $$ t_{exit} = \min(t_{max,x}, t_{max,y}, t_{max,z}) $$
    *   If $t_{entry} \ge t_{exit}$, the ray misses the volume; return the background color [S1, unofficial].

3.  **Density Marching Loop:**
    *   Initialize current position $\mathbf{p} = \mathbf{o} + \mathbf{d} \cdot t_{entry}$, distance traveled $D = t_{entry}$, total density $D_{total} = 0$, and accumulated brightness $B = 0$ [S1, unofficial].
    *   Define step size $s$ and max iterations $N$ [S1, unofficial].
    *   For $i = 0$ to $N-1$:
        *   If $D > t_{exit}$, break loop [S1, unofficial].
        *   Advance position: $\mathbf{p} \leftarrow \mathbf{p} + \mathbf{d} \cdot s$ [S1, unofficial].
        *   Update distance: $D \leftarrow D + s$ [S1, unofficial].
        *   Compute world-scaled coordinates: $\mathbf{p}_{scaled} = \mathbf{p} \cdot \text{Cloud Scale}$ [S1, unofficial].
        *   **Procedural Density Evaluation (fBm):**
            *   Initialize $D_{worley} = 0$, $A_{total} = 0$, amplitude $A = 1.0$, frequency $F = 1.0$ [S1, unofficial].
            *   For $k = 0$ to $\text{Octave Count} - 1$:
                *   Sample noise: $n = \text{sample}(\text{_NoiseTex}, \mathbf{p}_{scaled} \cdot F)$ [S1, unofficial].
                *   Accumulate density: $D_{worley} \leftarrow D_{worley} + n \cdot A$ [S1, unofficial].
                *   Accumulate amplitude: $A_{total} \leftarrow A_{total} + A$ [S1, unofficial].
                *   Update amplitude: $A \leftarrow A \cdot 0.5$ [S1, unofficial].
                *   Update frequency: $F \leftarrow F \cdot 2.0$ [S1, unofficial].
            *   Normalize density: $D_{worley} = D_{worley} / A_{total}$ if $A_{total} > 0$ else $0$ [S1, unofficial].
        *   Update total density: $D_{total} \leftarrow D_{total} + D_{worley} \cdot s$ [S1, unofficial].
        *   **Lighting Calculation:**
            *   Calculate Henyey-Greenstein scattering factor $S$ using ray direction $\mathbf{d}$ and sun direction $\mathbf{s}$:
                $$ S = \frac{1 - g^2}{4\pi (1 + g^2 - 2g \cos \theta)^{1.5}} $$
                where $g = \text{ScatterFactor}$, $\cos \theta = \mathbf{d} \cdot \mathbf{s}$ [S1, unofficial].
            *   Calculate sun transmittance $T_{sun}$ by marching from $\mathbf{p}$ towards the sun using a simplified Beer-Lambert approximation [S1, unofficial].
            *   Calculate camera transmittance $T_{cam} = e^{-D_{total} \cdot \text{AbsorptionCoefficient}}$ [S1, unofficial].
            *   Accumulate brightness:
                $$ B \leftarrow B + D_{worley} \cdot T_{sun} \cdot T_{cam} \cdot S \cdot s \cdot 0.5 $$
                *(The factor 0.5 is a constant multiplier from the source)* [S1, unofficial].

4.  **Final Composition:**
    *   Calculate cloud transmittance: $T_{cloud} = e^{-D_{total} \cdot \text{AbsorptionCoefficient}}$ [S1, unofficial].
    *   Calculate cloud color: $C_{cloud} = B \cdot \text{Sun Colour}$ [S1, unofficial].
    *   Return final color: $C_{final} = \text{lerp}(C_{bg}, C_{cloud}, 1 - T_{cloud})$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_cloud(uv, background_color, camera_pos, ray_direction, box_min, box_max, noise_tex, params):
    # 1. Ray Initialization
    origin = camera_pos
    direction = ray_direction.normalize()
    
    # 2. Ray-Box Intersection
    entry, exit = ray_box_intersection(origin, direction, box_min, box_max)
    if entry >= exit:
        return background_color

    # 3. Density Marching
    pos = origin + direction * entry
    dist_traveled = entry
    total_density = 0.0
    brightness = 0.0
    
    step_size = params.step_size
    max_steps = params.max_steps
    
    for i in range(max_steps):
        if dist_traveled > exit:
            break
            
        pos = pos + direction * step_size
        dist_traveled += step_size
        
        # Procedural Density (fBm over 3D noise texture)
        world_scaled = pos * params.cloud_scale
        worley_density = 0.0
        amp_total = 0.0
        amp = 1.0
        freq = 1.0
        
        for k in range(params.octave_count):
            n = sample_noise(noise_tex, world_scaled * freq)
            worley_density += n * amp
            amp_total += amp
            amp *= 0.5
            freq *= 2.0
            
        if amp_total > 0:
            worley_density /= amp_total
        else:
            worley_density = 0.0
            
        total_density += worley_density * step_size
        
        # Lighting
        sun_transmittance = calculate_sun_transmittance(pos, box_min, box_max, noise_tex, params)
        cam_transmittance = exp(-total_density * params.absorption_coefficient)
        
        cos_theta = direction.dot(params.sun_dir.normalize())
        g = params.scatter_factor
        g2 = g * g
        numerator = 1.0 - g2
        denominator = pow(1.0 + g2 - 2.0 * g * cos_theta, 1.5)
        scatter = numerator / (4.0 * 3.14159 * denominator)
        
        brightness += worley_density * sun_transmittance * cam_transmittance * scatter * step_size * 0.5

    # 4. Final Composition
    cloud_transmittance = exp(-total_density * params.absorption_coefficient)
    cloud_color = brightness * params.sun_colour
    final_color = lerp(background_color, cloud_color, 1.0 - cloud_transmittance)
    return final_color

def ray_box_intersection(origin, direction, box_min, box_max):
    t_min_x = (box_min.x - origin.x) / direction.x
    t_max_x = (box_max.x - origin.x) / direction.x
    t_min_y = (box_min.y - origin.y) / direction.y
    t_max_y = (box_max.y - origin.y) / direction.y
    t_min_z = (box_min.z - origin.z) / direction.z
    t_max_z = (box_max.z - origin.z) / direction.z

    entry = max(max(t_min_x, t_min_y), t_min_z)
    exit = min(min(t_max_x, t_max_y), t_max_z)
    
    return entry, exit

def calculate_sun_transmittance(pos, box_min, box_max, noise_tex, params):
    light_density = 0.0
    step_size = 20.0
    steps = 200
    current_pos = pos
    
    for _ in range(steps):
        current_pos = current_pos + params.sun_dir.normalize() * step_size
        uvw = (current_pos - box_min) / (box_max - box_min)
        if 0 <= uvw.x <= 1 and 0 <= uvw.y <= 1 and 0 <= uvw.z <= 1:
            world_scaled = current_pos * params.cloud_scale
            light_density += sample_noise(noise_tex, world_scaled).r * step_size
            
    return exp(-light_density * params.absorption_coefficient)

def sample_noise(tex, coords):
    # Standard 3D texture sampling returning a single float channel
    return tex.sample(coords).r

def lerp(a, b, t):
    return a + (b - a) * t
```

**Parameters:**
*   `_AbsorptionCoefficient`: Controls light absorption via Beer-Lambert transmittance. Higher values result in darker clouds [S1, unofficial].
*   `_ScatterFactor` ($g$): Controls forward light scattering via Henyey-Greenstein scattering. Higher values result in stronger silver linings when the sun is behind clouds [S1, unofficial].
*   `Cloud Scale`: Controls the size of cloud features in world space. Higher values result in smaller clouds [S1, unofficial].
*   `Octave Count`: Number of Fractal Brownian Motion (FBM) layers. Higher values result in more detailed cloud edges [S1, unofficial].
*   `Wind Speed`: Controls cloud animation speed by offsetting noise sample coordinates [S1, unofficial].
*   `step_size`: Distance between ray march samples. Not given in the sources.
*   `max_steps`: Maximum number of iterations per ray. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Unnormalized Rays:** If ray direction is not normalized, the step size becomes inconsistent with world units, causing the ray to skip the volume entirely [S1, unofficial].
*   **Precision:** Using `float` for density accumulation may lead to precision loss in very large volumes; `double` or higher precision may be required for extreme scales [G].
*   **Box Bounds:** The noise sampling assumes the volume is axis-aligned. Non-axis-aligned volumes require transformation of the ray or noise coordinates [G].

## Subtopics

### [Smooth Domain Warp for Volumetric Clouds](18658-smooth-domain-warp-for-volumetric-clouds.md)
Smooth Domain Warp eliminates repetitive tiling artifacts in volumetric cloud fields by applying a smooth, periodic domain warp to every noise read, ensuring the cloud field does not repeat at the original noise periods. It sets itself apart from sibling techniques by using a fixed, large-period sine-based warp carried by wind, rather than procedural noise-driven warping, which can introduce unwanted shear.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$, where $N$ is the number of pixels and $M$ is the number of ray steps (marches) per pixel. Each step involves noise sampling and fBm evaluation [S1, unofficial].
*   **Memory Complexity:** $O(1)$ per pixel for the shader state, plus $O(V)$ for the noise texture if used as the base layer, where $V$ is the texture size [S1, unofficial].
*   **Performance:** Real-time on modern GPUs. Performance is limited by the number of octaves and the cost of the 3D texture sampling [S1, unofficial].
*   **Strengths:** No need for large pre-baked density volumes; infinite resolution; dynamic lighting integration [S1, unofficial].
*   **Limitations:** High computational cost per pixel due to multiple noise evaluations; potential for banding if precision is low; requires careful tuning of step size to avoid artifacts [S1, unofficial].

## Background
This method is implemented in Unity as the `CloudRendererProcedural` component, attached to the main camera [S1, unofficial]. It builds on the principles of direct volume ray casting [19-direct-volume-ray-casting.md] and procedural noise evaluation [G].

## Sources
[S1] ldarnbr/volumetric-cloud-renderer, https://github.com/ldarnbr/volumetric-cloud-renderer, fetched 2026-10-27 (unofficial)
[S2] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S3] Efficient Algorithms for Real-Time GPU Volumetric Cloud Rendering with Enhanced Geometry, https://doi.org/10.3390/sym10040125, fetched 2026-10-26
