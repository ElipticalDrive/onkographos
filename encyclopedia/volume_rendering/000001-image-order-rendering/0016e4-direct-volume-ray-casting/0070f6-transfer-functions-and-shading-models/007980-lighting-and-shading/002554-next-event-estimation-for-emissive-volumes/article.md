# Next Event Estimation for Emissive Volumes

Also called: Emissive Media Rendering, Emissive Volume Rendering with Next Event Estimation (NEE), NEE for Emissive Volumes

## Overview
Next Event Estimation (NEE) for Emissive Volumes is a path tracing technique that directly samples light sources, including emissive volumes, to estimate direct lighting contributions and reduce noise [S1, S2, unofficial]. It differs from deterministic shading models like [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md) by using stochastic light sampling and Multiple Importance Sampling (MIS) to handle the conversion between solid angle and volume probability density functions [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray segment $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ traversing a volume, the volume density field $V(\mathbf{p})$, the emission coefficient $\sigma_e(\mathbf{p})$, and a list of light sources (which may include emissive volumes) [S1, S2, unofficial].
*   **Output:** The direct lighting contribution $L_{direct}$ at the current shading point, which is added to the indirect lighting and emitted radiance [S2, unofficial].

**Data Structures:**
*   **Ray Segment:** Defined by origin $\mathbf{o}$, direction $\mathbf{d}$, and interval $[t_{min}, t_{max}]$ [S2, unofficial].
*   **Light Source:** Contains geometry bounds (e.g., bounding box) and emission properties (e.g., emitted color/intensity) [S2, unofficial].
*   **Intersection Data:** Stores hit point $\mathbf{p}$, normal $\mathbf{n}$, distance $t$, and probability density function (PDF) values [S2, unofficial].

**Numbered Steps:**
1.  **Base Case Check:** If the recursion depth is zero, return black $\mathbf{RGB}(0,0,0)$ [S2, unofficial].
2.  **Ray Setup:** Initialize the ray with a small epsilon offset to avoid self-intersection: $t_{min} = 0.001$, $t_{max} = \infty$ [S2, unofficial].
3.  **Scene Intersection:** Find the closest hit among all scene objects (including emissive volumes) [S2, unofficial].
4.  **Background Check:** If no hit is found, return the background color [S2, unofficial].
5.  **Emission Retrieval:** Retrieve the material at the hit point. Compute the emitted radiance $\mathbf{L}_{emit} = \text{material}.\text{emitted}(\mathbf{p})$ [S2, unofficial].
6.  **Transmission Check:** If the hit object is transmissive, return $\mathbf{L}_{emit} + \text{rayColor}(\text{scattered\_ray}, \text{scene}, \text{depth}-1) \times \text{transmittance}$ [S2, unofficial].
7.  **Light Sampling:** If the scene contains lights, sample a point on the light source relative to the hit point $\mathbf{p}$ [S2, unofficial].
    *   Calculate vector to light: $\mathbf{to\_light} = \mathbf{p}_{light} - \mathbf{p}$ [S2, unofficial].
    *   Calculate distance: $d = \|\mathbf{to\_light}\|$ [S2, unofficial].
    *   Calculate light direction: $\mathbf{l} = \mathbf{to\_light} / d$ [S2, unofficial].
8.  **Shadow Ray:** Cast a shadow ray from $\mathbf{p}$ to $\mathbf{p}_{light}$ with interval $[0.001, d - 0.001]$ [S2, unofficial].
9.  **Occlusion Test:** Iterate through scene objects to check for occlusion. If the shadow ray hits an object before reaching the light, the point is in shadow [S2, unofficial].
10. **Direct Lighting Calculation:** If not in shadow and the PDF $p(\mathbf{x}) > 0$:
    *   Compute cosine factor: $\cos \theta = \max(0.0, \mathbf{n} \cdot \mathbf{l})$ [S2, unofficial].
    *   Retrieve light color: $\mathbf{L}_{light} = \text{light}.\text{getMaterial}().\text{emitted}(\mathbf{p}_{light})$ [S2, unofficial].
    *   Compute direct lighting contribution using the MIS weight:
        $$ \mathbf{L}_{direct} = \frac{\text{attenuation}}{255.0} \times \mathbf{L}_{light} \times \frac{\cos \theta}{\pi \times p(\mathbf{x})} $$
        *Note: In the context of emissive volumes, the PDF $p(\mathbf{x})$ must be carefully derived from the solid angle PDF $p(\vec{\omega})$ [S1, unofficial].*
11. **Indirect Lighting:** Compute indirect lighting via recursive ray tracing: $\mathbf{L}_{indirect} = \text{attenuation} \times \text{rayColor}(\text{scattered}, \text{scene}, \text{depth}-1)$ [S2, unofficial].
12. **Return:** Return $\mathbf{L}_{emit} + \mathbf{L}_{direct} + \mathbf{L}_{indirect}$ [S2, unofficial].

**Formulas and PDF Handling:**
A critical aspect of NEE for volumes is the conversion between solid angle PDFs and volume PDFs [S1, unofficial]. The Multiple Importance Sampling (MIS) weight is computed as $\mathrm{MIS}(r^{-2}p(\vec{\omega}), p(\vec{x}))$ [S1, unofficial].
*   $p(\vec{\omega})$ is the solid angle PDF [S1, unofficial].
*   $r$ is the distance from the shading point to the light source [S1, unofficial].
*   $p(\vec{x})$ is the standard volume PDF [S1, unofficial].

The term $r^{-2}p(\vec{\omega})dV$ is a non-normalizable PDF because the integral $\int_V r^{-2} p(\vec{\omega}) \mathrm{dV}$ expands to $\int_V p(\vec{\omega})\mathrm{\sin\theta dr d\theta d\phi}$, which does not converge to 1 in the same manner as a standard normalized PDF [S1, unofficial].

**Parameters:**
*   **Epsilon:** $0.001$ for ray offsets to prevent self-intersection [S2, unofficial].
*   **Attenuation:** A scalar factor (e.g., divided by 255.0 in some implementations) to scale light contribution [S2, unofficial].
*   **Max Depth:** Controls recursion depth [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **PDF Conversion Error:** Simply converting the solid angle PDF to a volume PDF using the differential element $r^{-2}\frac{\mathrm{dV}}{\mathrm{d\Omega}}$ yields incorrect results and is inconsistent with previous results obtained without NEE [S1, unofficial].
*   **Performance:** Integrating the volume PDF over the ray length is significantly slower (20x-40x) due to required ray casts and raises OptiX warnings in CUDA modes [S1, unofficial].
*   **Implementation Discrepancy:** In some implementations (e.g., llvm_* modes), using NEE is approximately 5x slower than not using it, while in cuda_* modes it is only 1.5x slower but provides a noticeable reduction in noise [S1, unofficial].
*   **Ray Intersection Variance:** Different ray intersection libraries (e.g., Embree vs. OptiX) may handle ray entry/exit points differently, leading to inconsistent results between CPU and GPU modes if not carefully managed [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def RGB(r, g, b):
    return (r, g, b)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def norm(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def normalize(v):
    n = norm(v)
    return (v[0]/n, v[1]/n, v[2]/n)

def trace_ray(ray_origin, ray_direction, scene, depth, max_depth, attenuation):
    # Step 1: Base case
    if depth <= 0:
        return RGB(0, 0, 0)

    # Step 2: Ray setup
    t_min = 0.001
    t_max = float('inf')

    # Step 3: Find closest hit
    hit = scene.find_closest_hit(ray_origin, ray_direction, t_min, t_max)

    # Step 4: Background check
    if hit is None:
        return scene.background_color

    # Step 5: Emission retrieval
    material = hit.material
    emitted_light = material.emitted(hit.point)

    # Step 6: Transmission check
    if hit.is_transmission:
        scattered_ray = hit.scattered_ray
        transmittance = hit.transmittance
        return emitted_light + trace_ray(scattered_ray, scene, depth - 1, attenuation) * transmittance

    # Step 7: Light sampling
    direct_light = RGB(0, 0, 0)
    if not scene.lights.empty():
        # Sample a point on the light
        light_point, pdf = scene.sample_light(hit.point)
        
        to_light = (light_point.x - hit.point.x, light_point.y - hit.point.y, light_point.z - hit.point.z)
        distance_to_light = norm(to_light)
        light_dir = normalize(to_light)

        # Step 8: Shadow ray
        shadow_t_min = 0.001
        shadow_t_max = distance_to_light - 0.001
        shadow_hit = scene.find_closest_hit(hit.point, light_dir, shadow_t_min, shadow_t_max)

        # Step 9: Occlusion test
        if shadow_hit is None:
            # Step 10: Direct lighting calculation
            cosine = max(0.0, dot(hit.normal, light_dir))
            light_color = light_point.material.emitted(light_point)
            
            # MIS weight calculation for emissive volumes
            # Note: r is distance_to_light
            # p(omega) is the solid angle PDF, converted to volume PDF via r^-2
            # p(x) is the standard volume PDF
            # This part requires careful implementation to avoid non-normalizable PDF issues [S1, unofficial]
            
            # Simplified direct lighting formula from [S2, unofficial]
            direct_light = (attenuation / 255.0) * light_color * cosine / (math.pi * pdf)

    # Step 11: Indirect lighting
    scattered_ray = hit.scattered_ray
    indirect_light = attenuation * trace_ray(scattered_ray, scene, depth - 1, attenuation)

    # Step 12: Return
    return emitted_light + direct_light + indirect_light
```

## Subtopics

### Path Tracing with Next Event Estimation
This is the standard implementation of NEE within a path tracer, where rays are recursively traced to compute pixel color, including direct lighting estimation via NEE [S2, unofficial]. It differs from simple emissive material assignment by providing physically accurate lighting integration [S2, unofficial].

### Volume Light Emission
This variant involves using a specific tool (e.g., Volume Light shelf tool) to set up a geometry light based on a selected volume [S3]. It is chosen for its simplicity, lower noise, and faster performance compared to assigning an emissive material directly [S3]. It provides convenient controls like rolloff and ensures the emissive value contributes only to the diffuse component, not the reflective component [S3].

## Operating characteristics
*   **Time Complexity:** The method introduces additional ray casts for shadow rays and light sampling, increasing computational cost [S1, unofficial]. In llvm_* modes, the implementation using NEE is approximately 5x slower than not using NEE [S1, unofficial]. In cuda_* modes, it is approximately 1.5x slower [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** In cuda_* modes, the performance penalty is mitigated, and there is a noticeable reduction in noise for the same sample count [S1, unofficial].
*   **Strengths:** Reduces noise significantly for emissive volumes; provides physically accurate direct lighting [S1, S2, unofficial].
*   **Limitations:** Slower than non-NEE approaches, especially on CPU; complex PDF conversion can lead to incorrect results if not implemented carefully [S1, unofficial].
*   **When to Use:** When rendering scenes with bright emissive volumes where noise is a major issue and performance allows for the additional computation [S1, S2, unofficial].
*   **When Not to Use:** When performance is critical and noise can be managed by other means; when using CPU-only renderers where the 5x slowdown is prohibitive [S1, unofficial].

## Background
Next Event Estimation for Emissive Volumes was developed as a feature for the Mitsuba 3 renderer [S1, unofficial]. The implementation was contributed by Microno95 and reviewed by dvicini in June 2023 [S1, unofficial]. It addresses the challenge of efficiently sampling light from volumetric sources in path tracing, a problem that arises when standard surface-based NEE is insufficient for participating media [S1, unofficial].

## Sources
[S1] [✨ feature] Emissive Volume Rendering, https://github.com/mitsuba-renderer/mitsuba3/pull/678, fetched 2026-10-26 (unofficial)
[S2] TakTikFR/Volumetric-Path-Tracing, https://github.com/TakTikFR/Volumetric-Path-Tracing, fetched 2026-10-26 (unofficial)
[S3] Rendering volumes - SideFX, https://www.sidefx.com/docs/houdini/render/volumes.html, fetched 2026-10-29
