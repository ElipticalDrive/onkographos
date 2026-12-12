# Single Scattering Volume Rendering with Ray Marching

Also called: Ray Marching for Volume Rendering, Single Scattering Ray Marching, Single-Scattering Volume Rendering with Fixed-Length Ray Marching, Volume integration via ray marching

## Overview
Single scattering volume rendering with ray marching computes the radiance along a camera ray by numerically integrating the in-scattering contribution from participating media (fog, clouds, smoke) assuming light scatters only once before reaching the observer [S1, unofficial][S5][S6, unofficial]. It solves the problem of rendering realistic light shafts and volumetric attenuation in heterogeneous media by stepping along the view ray, sampling density, and querying light visibility (shadows) at each step [S2][S4, unofficial][S6, unofficial]. Unlike screen-space god-ray techniques that are limited to single visible lights and suffer from edge artifacts, this method handles multiple light sources, colored fog, and varying density from any viewing angle, though it is significantly more expensive [S4, unofficial]. It sets itself apart from full path tracing by ignoring multiple scattering events, thereby avoiding the computational cost of indirect illumination within the medium [S1, S6, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Camera position $c$, surface point $p$ (or ray origin), surface radiance $L_o(p,v)$, number of march steps $n$, step size (derived from $n$), light sources (position, color/intensity), phase function parameters (e.g., anisotropy $g$), extinction/scattering coefficients ($\sigma_e, \sigma_s$), and shadow map or density field accessors. [S3, unofficial]
- **Output:** Final radiance $L(c, -v)$ for the pixel.

**Data Structures:**
- **Ray:** Struct containing `origin` (vec3), `direction` (vec3), `length` (float).
- **Light:** Struct containing `position` (vec3), `color` (vec3), `intensity` (float).
- **Shadow Map:** 2D texture or depth buffer for occlusion queries. [S2][S4, unofficial]
- **Density Field:** 3D texture, Signed Distance Field (SDF), or procedural function returning density $\rho(x)$ or extinction coefficient $\sigma_e(x)$ at position $x$. [S6, unofficial]

**Formulas:**
The volume rendering equation for single scattering is approximated as [S3, unofficial]:
$$ L_i(c,-v) = T_r(p,c)L_o(p,v) + \int_{0}^{d} T_r(x_t,c) \left[L_e^V(x_t,v) + \sigma_s(x_t) \int_{S^2} f_p(x_t,w,v)L_i(x_t,w) dw \right] dt $$
Under local illumination (point lights only) and single scattering, the in-scattering term $L_{scat}$ at position $x_t$ becomes [S3, unofficial]:
$$ L_{scat}(x_t,v) = \pi \sigma_s(x_t) \sum_{i=1}^{N_{lights}} f_p(x_t, l_i, v) f_v(x_t, p_{light_i}) L_{light_i}(x_t) $$
Where:
- $l_i = \frac{p_{light_i} - x_t}{\| p_{light_i} - x_t \|}$ is the direction to light $i$. [S3, unofficial]
- $f_v(x_t, p_{light_i}) = S(x_t, p_{light_i}) T_r(x_t, p_{light_i})$ is the visibility function, combining shadow function $S$ (opaque occlusion) and transmittance $T_r$ (volumetric absorption). [S3, unofficial]
- $T_r(x, y) = e^{-\tau(x,y)}$ where $\tau(x,y) = \int_{x}^{y} \sigma_e(u) |du|$ is the transmittance calculated via Beer-Lambert law [S3, S6, unofficial].
- $f_p$ is the phase function (e.g., Henyey-Greenstein) [S4, unofficial][S5].
- $x_t = \text{origin} + \text{direction} \cdot t$ for $0 \le t \le d$, where $\text{direction}$ points from the camera toward the surface.

**Parameters:**
- $n$: Number of steps along the camera ray. Typical value: 30 [S3, unofficial].
- $n_{shadow}$: Number of steps along shadow rays. Typical value: 15 [S3, unofficial].
- $g$: Anisotropy parameter for Henyey-Greenstein phase function.
- $marchSize$: Fixed step size if not derived from ray length.

**Algorithm Steps:**
1.  **Initialize:** Set `accumLight` = 0, `transmittance` = 1.0, `tau` = 0.0. Calculate ray direction $v = (c-p)/\|c-p\|$ and step size $step = \|c-p\| / n$ [S3, S4, unofficial].
2.  **Loop** $i$ from 0 to $n-1$:
    a.  **Sample Position:** $x_t = c - v \cdot (i \cdot step)$ [S3, unofficial].
    b.  **Update Transmittance:** Query extinction coefficient $\sigma_e(x_t)$. [S4, unofficial] Update optical depth: $\tau \leftarrow \tau + \sigma_e(x_t) \cdot step$. [S3, unofficial] Compute current transmittance $T_r(x_t, c) = e^{-\tau}$ [S3, S4, unofficial].
    c.  **Compute In-Scattering:**
        i.  Initialize `scatteringContrib` = 0.
        ii. For each light $i$ from 1 to $N_{lights}$:
            1.  Calculate direction $l_i$ and distance $d_i$. [S3, unofficial]
            2.  **Shadow Ray Marching:** March $n_{shadow}$ steps from $x_t$ towards $p_{light_i}$. [S6, unofficial] Accumulate absorption using Beer-Lambert law to compute volumetric transmittance $T_r(x_t, p_{light_i})$. [S3, unofficial] Query shadow map for opaque occlusion $S(x_t, p_{light_i})$ [S3, unofficial][S5][S6, unofficial].
            3.  Compute visibility $f_v = S \cdot T_r$.
            4.  Evaluate phase function $f_p(x_t, l_i, v)$ [S4, unofficial].
            5.  Add to sum: `scatteringContrib` += $f_p \cdot f_v \cdot L_{light_i}(x_t)$ [S3, unofficial].
        iii. `scatteringContrib` *= $\pi \cdot \sigma_s(x_t)$ [S3, unofficial].
    d.  **Accumulate:** `accumLight` += $T_r(x_t, c) \cdot \text{scatteringContrib} \cdot step$ [S4, unofficial].
    e.  *(Optional)* **Early Exit:** If `transmittance` is below a threshold (e.g., $10^{-4}$), break loop [S6, unofficial].
3.  **Final Transmittance:** $T_r(p,c) = e^{-\tau}$ [S3, unofficial].
4.  **Surface Contribution:** $L_{surf} = T_r(p,c) \cdot L_o(p,v)$ [S3, unofficial].
5.  **Result:** $L = L_{surf} + \text{accumLight}$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def single_scattering_volume_rendering(ray_origin, ray_direction, max_t, surface_radiance, lights, density_field, shadow_map, phase_func):
    # 1. Initialize
    num_steps = 30  # Typical value [S3, unofficial]
    step_size = max_t / num_steps
    
    tau = 0.0
    accum_light = vec3(0.0)
    
    # 2. Ray Marching Loop
    for i in range(num_steps):
        # Sample position along ray (from camera towards surface)
        t = float(i) * step_size
        pos = ray_origin + ray_direction * t
        
        # Query extinction coefficient (sigma_e = sigma_a + sigma_s)
        sigma_e = density_field.get_extinction(pos)
        
        # Update optical depth and transmittance to camera
        tau += sigma_e * step_size
        transmittance_to_camera = exp(-tau)
        
        # 3. Compute In-Scattering
        scattering_contrib = vec3(0.0)
        
        for light in lights:
            light_dir = normalize(light.position - pos)
            dist_to_light = length(light.position - pos)
            
            # 3a. Shadow Ray Marching for Visibility
            # Calculate transmittance from pos to light
            shadow_tau = 0.0
            shadow_steps = 15 # Typical value [S3, unofficial]
            shadow_step_size = dist_to_light / shadow_steps
            
            for j in range(shadow_steps):
                s_t = float(j) * shadow_step_size
                shadow_pos = pos + light_dir * s_t
                shadow_sigma_e = density_field.get_extinction(shadow_pos)
                shadow_tau += shadow_sigma_e * shadow_step_size
            
            vol_transmittance = exp(-shadow_tau)
            
            # Query opaque shadow (S) from shadow map
            opaque_shadow = shadow_map.sample(light, pos) 
            visibility = opaque_shadow * vol_transmittance
            
            # 3b. Phase Function and Scattering
            phase = phase_func(ray_direction, light_dir)
            
            # Light radiance at pos (attenuated by distance squared if point light)
            light_radiance = light.color / (dist_to_light * dist_to_light)
            
            scattering_contrib += phase * visibility * light_radiance
            
        # Multiply by scattering coefficient and pi (from local illumination approx)
        sigma_s = density_field.get_scattering(pos)
        scattering_contrib *= pi * sigma_s
        
        # 4. Accumulate
        accum_light += transmittance_to_camera * scattering_contrib * step_size
        
        # 5. Early Exit Optimization
        if transmittance_to_camera < 1e-4:
            break
            
    # 6. Final Calculation
    final_transmittance = exp(-tau)
    surface_contrib = final_transmittance * surface_radiance
    
    return surface_contrib + accum_light
```

**Edge Cases and Pitfalls:**
- **Light Leaking:** Opaque objects rendered before the volume may not account for volume shadowing. [S6, unofficial]
- **Hard Edges:** Volumes defined by SDFs or sharp density cutoffs appear unnatural. [S6, unofficial]
- **Precision:** Summing $L_{is}$ and $L_e$ into an accumulator $L_a$ before adding to $L_{surf}$ improves computational precision [S3, unofficial].
- **SDF Limitations:** Signed Distance Fields help find intersections but do not assist with volume integration itself; they are often used to define density boundaries [S1, unofficial].
- **Heterogeneous Media:** Assuming homogeneous media between steps introduces error. [S1, unofficial]
- **When to use:** Realistic volumetric fog, clouds, smoke, or light shafts where single scattering dominates visually and multiple scattering is negligible or approximated separately. [S4, S6, unofficial]

## Subtopics

### [Volumetric Lighting with Phase Functions](2358-volumetric-lighting-with-phase-functions.md)
Illuminates participating media by computing single-scattering contributions from a light source (typically the sun) along the view ray. It solves the problem of realistic light shafts and edge highlights in volumetric scenes by combining solar attenuation with directional scattering. It sets itself apart from basic absorption-only rendering by introducing phase functions to model how light direction changes upon scattering.

### [Optimization Strategies for Volumetric Lighting](3989-optimization-strategies-for-volumetric-lighting.md)
Optimization strategies for volumetric lighting reduce the computational cost of rendering soft, low-frequency light shafts (god rays) in real-time. Half-resolution or quarter-resolution rendering provides a 4x or greater performance gain with minimal quality loss. These techniques prioritize rendering efficiency through resolution reduction, temporal accumulation, and noise management [G].

### [Basic Volume Rendering and Ray Marching Loop with Absorption & Scattering](6821-basic-volume-rendering-and-ray-marching-loop-with-absorption.md)
Basic volume rendering with ray marching computes the radiance along a camera ray by numerically integrating radiance changes due to absorption and out-scattering as the ray traverses a participating medium. It solves the problem of determining light attenuation through a volume when direct in-scattering is ignored or handled separately. Unlike analytical transmittance calculations that assume homogeneous media, this method subdivides space into discrete steps to handle heterogeneous density distributions, serving as the foundational transport mechanism for single-scattering approximations.

## Operating characteristics
- **Complexity:** $O(n \cdot m \cdot k)$, where $n$ is the number of camera ray steps, $m$ is the number of lights, and $k$ is the number of shadow ray steps [S6, unofficial].
- **Performance:** Significantly more expensive than screen-space god-ray methods but handles multiple lights, colored fog, and varying density correctly from any angle [S4, unofficial]. Typical implementations use $n=30$ and $k=15$ steps [S3, unofficial].
- **Scaling:** Performance degrades linearly with the number of lights and volume density. Optimizations like early termination (when transmittance is negligible) and pre-checking light falloff are critical [S6, unofficial].
- **Strengths:** Physically plausible single-scattering effects, handles heterogeneous media, supports multiple light sources, correct shadowing from both opaque objects and the volume itself [S4, S6, unofficial].
- **Limitations:** Ignores multiple scattering (no distant fog blur or complex light bounces within the volume) [S1, S6, unofficial]. High computational cost makes it challenging for real-time without optimizations (e.g., froxel grids, temporal reprojection) [S4, unofficial].
- **When to use:** Realistic volumetric fog, clouds, smoke, or light shafts where single scattering dominates visually and multiple scattering is negligible or approximated separately. [S4, S6, unofficial]
- **When not to use:** Dense, highly scattering media where multiple scattering is significant (e.g., thick fog, milk) [S6, unofficial], or when performance is extremely constrained and screen-space approximations suffice [S4, unofficial].

## Background
The method originates from the fundamental volume rendering equation, which describes light transport in participating media [S3, unofficial]. Single scattering approximation simplifies the integro-differential radiative transfer equation by ignoring the dependency of in-scattering on unknown radiance, making it solvable for real-time applications [S2]. It has been widely adopted in modern game engines such as Unreal Engine 5 (using froxel grids), Unity HDRP, and titles like *Red Dead Redemption 2* and *The Last of Us Part II* [S4, unofficial]. The technique evolved from offline path tracing approaches to real-time implementations using shadow maps and fixed-length ray marching to balance quality and performance [S2][S4, unofficial].

## Sources
[S1] Volume Rendering (Path Tracing & Real-Time), https://computergraphics.stackexchange.com/questions/4412/volume-rendering-path-tracing-real-time, fetched 2026-10-26 (unofficial)
[S2] Real-time Volumetric Lighting in Participating Media, https://doi.org/10.2312/egs.20091048, fetched 2026-10-26
[S3] 【メモ】リアルタイムなVolume RenderingをGLSLで実装する(1), https://qiita.com/Renard_Renard/items/fd706def17cb8d1e8ec4, fetched 2026-10-27 (unofficial)
[S4] Volumetric Lighting (God Rays) — How It Works - Moonjump, https://moonjump.com/game-dev-mechanics-volumetric-lighting-god-rays-how-it-works/, fetched 2026-10-28 (unofficial)
[S5] Single-Scattering and Multi-Scattering in Real-time ..., https://www.iccs-meeting.org/archive/iccs2024/papers/148360159.pdf, fetched 2026-10-29
[S6] Volumetric Rendering Part 2, https://wallisc.github.io/rendering/2020/05/02/Volumetric-Rendering-Part-2.html, fetched 2026-10-29 (unofficial)
