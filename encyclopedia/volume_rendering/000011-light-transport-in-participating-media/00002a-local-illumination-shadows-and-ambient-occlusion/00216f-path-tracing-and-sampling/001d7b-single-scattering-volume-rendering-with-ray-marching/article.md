# Single Scattering Volume Rendering with Ray Marching

Also called: Ray Marching for Volume Rendering, Single Scattering Ray Marching, Single-Scattering Volume Rendering with Fixed-Length Ray Marching, Volume integration via ray marching

## Overview
Single scattering volume rendering with ray marching computes the radiance along a camera ray by numerically integrating the in-scattering contribution from participating media (fog, clouds, smoke) assuming light scatters only once before reaching the camera [S1, unofficial][S5][S6, unofficial]. It solves the problem of rendering realistic light shafts and volumetric density by combining Beer-Lambert attenuation with directional scattering, ignoring the computational cost of multiple scattering effects [S2][S6, unofficial]. It sets itself apart from basic absorption-only rendering by introducing phase functions to model how light direction changes upon scattering [S1, unofficial], and from screen-space god-ray techniques by handling multiple light sources, varying density, and physically correct behavior from any viewing angle [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position $c$, surface point $p$ (or ray origin), surface radiance $L_o(p,v)$, extinction coefficient $\sigma_e(x)$ (or absorption $\sigma_a$ and scattering $\sigma_s$), phase function $f_p$, light positions $p_{light_i}$, light radiance $L_{light_i}$, shadow map or visibility function, and step counts $n$ (camera ray) and $n_{shadow}$ (light ray) [S3, unofficial][S4, unofficial][S5][S6, unofficial].
*   **Outputs:** Final radiance $L(c, -v)$ at the camera [S3, unofficial].

**Data Structures:**
*   **Ray:** Defined by origin $o$ and direction $d$ [S3, unofficial].
*   **Shadow Map:** 2D texture storing depth values for occlusion testing [S2][S4, unofficial].
*   **Density Field:** Can be a 3D texture, Signed Distance Field (SDF), or analytical function returning $\sigma_e(x)$ or density $\rho(x)$ at position $x$ [S5][S6, unofficial].

**Formulas:**
The volume rendering equation for single scattering is [S3, unofficial]:
$$ L_i(c,-v) = T_r(p,c)L_o(p,v) + \int_{0}^{d} T_r(x_t,c) \left[L_e^V(x_t,v) + \sigma_s(x_t)\int_{S^2}f_p(x_t,w,v)L_i(x_t,w) dw \right]dt $$
Where:
*   $c$ is camera position, $p$ is surface point, $d=|c-p|$, $v=(c-p)/d$ [S3, unofficial].
*   $x_t = c - vt$ for $0 \leq t \leq d$ is the point on the ray [S3, unofficial].
*   $T_r$ is transmittance [S3, unofficial].
*   $L_o(p,v)$ is surface radiance [S3, unofficial].
*   $L_e^V$ is volume emittance (often 0 for non-emissive media) [S3, unofficial].
*   $\sigma_s$ is scattering coefficient [S3, unofficial].
*   $f_p$ is phase function [S3, unofficial].

Transmittance is calculated using the Beer-Lambert law [S3, S6, unofficial]:
$$ T_r(p,c) = e^{-\tau}, \quad \tau = \int_{p}^{c}\sigma_e(x)|dx| $$
Where $\sigma_e = \sigma_a + \sigma_s$ is the extinction coefficient [S3, unofficial].

For local illumination (point lights), the in-scattering term $L_{scat}(x_t,v)$ is approximated as [S3, unofficial]:
$$ L_{scat}(x_t,v) = \pi \sigma_s(x_t) \sum_{i=1}^{N_{lights}} f_p(x_t,l_i,v) f_v(x_t,p_{light_i}) L_{light_i}(x_t) $$
Where $l_i$ is the direction to light $i$ [S3, unofficial], and $f_v$ is the visibility function:
$$ f_v(x_t,p_{light_i}) := S(x_t,p_{light_i})T_r(x_t,p_{light_i}) $$
$S$ is the shadow function (occlusion by opaque objects) and $T_r(x_t,p_{light_i})$ is the transmittance from the light to the point [S3, unofficial].

**Parameters:**
*   $n$: Number of march steps for the camera ray. Typical value: 30 [S3, unofficial].
*   $n_{shadow}$: Number of march steps for shadow/light rays. Typical value: 15 [S3, unofficial].
*   $g$: Anisotropy parameter for Henyey-Greenstein phase function.
*   $stepSize$: Fixed step length, calculated as $d/n$ [S3, unofficial].

**Algorithm Steps:**
1.  **Initialize:** Set accumulators for in-scattering $L_{is} = 0$ and emittance $L_e = 0$. Initialize accumulator $\tau \leftarrow 0$ [G].
2.  **Camera Ray Marching:** Iterate $i$ from $0$ to $n-1$:
    a. Calculate position $x_t = c - v \cdot (i \cdot stepSize)$ [S3, unofficial].
    b. Sample extinction coefficient $\sigma_e(x_t)$ [S3, unofficial].
    c. Update optical depth: $\tau \leftarrow \tau + \sigma_e(x_t) \cdot stepSize$ [S3, S4, unofficial].
    d. Calculate current transmittance $T_r(x_t, c) = e^{-\tau}$ [S3, unofficial].
    e. **Lighting Contribution:** For each light $i$:
        i. Calculate direction $l_i$ from $x_t$ to light [S3, unofficial].
        ii. Calculate visibility $f_v$:
            *   Check shadow map for opaque occlusion $S(x_t, p_{light_i})$ [S4, unofficial].
            *   Calculate transmittance from light to $x_t$ by marching $n_{shadow}$ steps towards the light, accumulating $\sigma_e$ [S3, S6, unofficial].
        iii. Evaluate phase function $f_p(x_t, l_i, v)$ (e.g., Henyey-Greenstein) [S4, unofficial].
        iv. Add to scattering accumulator: $L_{is} \leftarrow L_{is} + T_r(x_t, c) \cdot \sigma_s(x_t) \cdot f_p \cdot f_v \cdot L_{light_i} \cdot stepSize$ [S3, S4, unofficial].
    f. **Emittance Contribution:** If emissive, add $L_e \leftarrow L_e + T_r(x_t, c) \cdot L_e^V(x_t) \cdot stepSize$ [S3, unofficial].
3.  **Final Transmittance:** Calculate surface transmittance $T_r(p,c) = e^{-\tau}$ [S3, unofficial].
4.  **Combine:** Compute surface contribution $L_{surf} = T_r(p,c) \cdot L_o(p,v)$ [S3, unofficial].
5.  **Return:** $L = L_{surf} + L_{is} + L_e$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def single_scattering_volume_rendering(ray_origin, ray_direction, ray_length, surface_radiance,
                                       extinction_func, scattering_func, phase_func,
                                       lights, shadow_map, num_steps=30, num_shadow_steps=15):
    """
    Renders single scattering volume along a ray from ray_origin to ray_origin + ray_direction * ray_length.
    Returns [R, G, B, Transmittance].
    """
    # Guard against zero-length rays to prevent division by zero [G]
    if ray_length <= 1e-6:
        return [surface_radiance[c] for c in range(3)] + [1.0]

    # Normalize ray direction to ensure correct step scaling [G]
    dx, dy, dz = ray_direction[0], ray_direction[1], ray_direction[2]
    length = math.sqrt(dx*dx + dy*dy + dz*dz)
    if length > 1e-6:
        ray_direction = [dx/length, dy/length, dz/length]
    else:
        return [surface_radiance[c] for c in range(3)] + [1.0]

    total_tau = 0.0
    in_scattered_light = [0.0, 0.0, 0.0]

    step_size = ray_length / num_steps
    for i in range(num_steps):
        t = float(i) * step_size
        x_t = [ray_origin[0] + ray_direction[0] * t,
               ray_origin[1] + ray_direction[1] * t,
               ray_origin[2] + ray_direction[2] * t]

        sigma_e = extinction_func(x_t)
        sigma_s = scattering_func(x_t)

        total_tau += sigma_e * step_size
        transmittance_to_camera = math.exp(-total_tau)

        for light in lights:
            light_dir = normalize(light.position, x_t)
            light_dist = length_vec(light.position, x_t)

            light_to_point_tau = 0.0
            if light_dist > 1e-6:
                light_step_size = light_dist / num_shadow_steps
                for j in range(num_shadow_steps):
                    t_light = float(j) * light_step_size
                    x_light = [x_t[0] + light_dir[0] * t_light,
                               x_t[1] + light_dir[1] * t_light,
                               x_t[2] + light_dir[2] * t_light]
                    light_to_point_tau += extinction_func(x_light) * light_step_size
            light_transmittance = math.exp(-light_to_point_tau)

            # Shadow map check returns True if occluded by opaque geometry [G]
            is_shadowed = sample_shadow_map(shadow_map, light.position, x_t)
            visibility = (1.0 if not is_shadowed else 0.0) * light_transmittance

            phase = phase_func(light_dir, ray_direction)

            for c in range(3):
                in_scattered_light[c] += transmittance_to_camera * sigma_s * phase * visibility * light.radiance[c] * step_size

    final_transmittance = math.exp(-total_tau)
    surface_contribution = [surface_radiance[c] * final_transmittance for c in range(3)]

    return [surface_contribution[c] + in_scattered_light[c] for c in range(3)] + [final_transmittance]

def normalize(v, origin):
    dx, dy, dz = v[0]-origin[0], v[1]-origin[1], v[2]-origin[2]
    l = math.sqrt(dx*dx + dy*dy + dz*dz)
    return [dx/l, dy/l, dz/l]

def length_vec(v, origin):
    dx, dy, dz = v[0]-origin[0], v[1]-origin[1], v[2]-origin[2]
    return math.sqrt(dx*dx + dy*dy + dz*dz)

def sample_shadow_map(shadow_map, light_pos, point):
    # Standard depth test: project point to light space, compare depth against shadow map [G].
    # Returns True if occluded by opaque geometry, False otherwise.
    pass # Not given in the sources.

def phase_func(light_dir, view_dir):
    # Isotropic phase function: constant scattering in all directions [G]
    return 1.0 / (4.0 * math.pi)
```

**Edge Cases and Pitfalls:**
*   **Precision:** Sum $L_{is}$ and $L_e$ into an accumulator $L_a$ before adding to $L_{surf}$ to improve computational precision [S3, unofficial].
*   **Light Leaks:** Opaque objects rendered before the volume do not account for volume shadowing [S6, unofficial].
*   **Hard Edges:** Volumes appear too hard at boundaries because clouds diffuse with surrounding empty space, requiring density falloff or soft blending [S6, unofficial].
*   **SDF Limitations:** SDFs help find intersections but do not help with volume integration itself; they are not a substitute for ray marching the density field [S1, unofficial].
*   **Heterogeneous Media:** Basic fixed-length steps assume homogeneous media between steps [S1, unofficial].
*   **Zero-Length Rays:** If camera and surface coincide ($d=0$), division by zero occurs in step size calculation [G].

## Subtopics

### [Volumetric Lighting with Phase Functions](2358-volumetric-lighting-with-phase-functions.md)
Illuminates participating media by computing single-scattering contributions from a light source (typically the sun) along the view ray. It solves the problem of realistic light shafts and edge highlights in volumetric scenes by combining solar attenuation with directional scattering. It sets itself apart from basic absorption-only rendering by introducing phase functions to model how light direction changes upon scattering.

### [Optimization Strategies for Volumetric Lighting](3989-optimization-strategies-for-volumetric-lighting.md)
Optimization strategies for volumetric lighting reduce the computational cost of rendering soft, low-frequency light shafts (god rays) in real-time. Half-resolution or quarter-resolution rendering provides a 4x or greater performance gain with minimal quality loss. These techniques prioritize rendering efficiency through resolution reduction, temporal accumulation, and noise management [G].

### [Basic Volume Rendering and Ray Marching Loop with Absorption & Scattering](6821-basic-volume-rendering-and-ray-marching-loop-with-absorption.md)
Basic volume rendering with ray marching computes the radiance along a camera ray by numerically integrating radiance changes due to absorption and out-scattering as the ray traverses a participating medium. It solves the problem of determining light attenuation through a volume when direct in-scattering is ignored or handled separately. Unlike analytical transmittance calculations that assume homogeneous media, this method subdivides space into discrete steps to handle heterogeneous density distributions, serving as the foundational transport mechanism for single-scattering approximations.

## Operating characteristics
*   **Complexity:** The algorithm has $O(n \cdot m \cdot k)$ complexity, where $n$ is the number of camera ray steps, $m$ is the number of lights, and $k$ is the number of light ray steps (shadow ray marches) [S6, unofficial].
*   **Performance:** More expensive than screen-space methods but handles multiple light sources, colored fog, varying density, and physically correct behavior from any viewing angle [S4, unofficial].
*   **Scaling:** Performance degrades linearly with the number of lights and steps. Optimizations like early termination (if light is fully absorbed) and deferred opaque lighting help [S6, unofficial].
*   **Strengths:** Physically accurate single-scattering approximation; handles heterogeneous media (with Woodcock tracking); supports multiple lights; correct view-dependent appearance [S1, unofficial][S4, unofficial].
*   **Limitations:** Ignores multiple scattering (no distant fog blurring or complex light transport within the volume) [S2][S6, unofficial]; computationally expensive for real-time with many lights or high step counts; requires shadow maps or light visibility queries.
*   **When to use:** Real-time rendering of volumetric effects like fog, smoke, or clouds where single scattering is visually sufficient and performance allows [S4, S6, unofficial].
*   **When not to use:** Scenes requiring realistic multiple scattering (e.g., dense fog, milk) or extremely high performance constraints with many lights [S2][S6, unofficial].

## Background
Single scattering volume rendering with ray marching originated from the need to render participating media in real-time applications [S2][S6, unofficial]. The method approximates the radiative transport equation by ignoring multiple scattering, assuming single scattering only, where the in-scattering term $L_i$ no longer depends on unknown radiance $L$ [S2]. This simplification allows for efficient GPU-based algorithms using shadow maps for shadowing and interleaved sampling to maintain high frame rates [S2]. It is used in modern engines like Unreal Engine 5 (built-in volumetric fog system with froxel grids), Unity HDRP, Red Dead Redemption 2, and The Last of Us Part II [S4, unofficial]. The technique builds on the volume rendering equation [S3, unofficial] and has been refined for real-time constraints through optimizations like half-resolution rendering and temporal accumulation [S4, unofficial].

## Sources
[S1] Volume Rendering (Path Tracing & Real-Time), https://computergraphics.stackexchange.com/questions/4412/volume-rendering-path-tracing-real-time, fetched 2026-10-26 (unofficial)
[S2] Real-time Volumetric Lighting in Participating Media, https://doi.org/10.2312/egs.20091048, fetched 2026-10-26
[S3] 【メモ】リアルタイムなVolume RenderingをGLSLで実装する(1), https://qiita.com/Renard_Renard/items/fd706def17cb8d1e8ec4, fetched 2026-10-27 (unofficial)
[S4] Volumetric Lighting (God Rays) — How It Works - Moonjump, https://moonjump.com/game-dev-mechanics-volumetric-lighting-god-rays-how-it-works/, fetched 2026-10-28 (unofficial)
[S5] Single-Scattering and Multi-Scattering in Real-time ..., https://www.iccs-meeting.org/archive/iccs2024/papers/148360159.pdf, fetched 2026-10-29
[S6] Volumetric Rendering Part 2, https://wallisc.github.io/rendering/2020/05/02/Volumetric-Rendering-Part-2.html, fetched 2026-10-29 (unofficial)
