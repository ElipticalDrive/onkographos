# Single-Scattering Atmosphere Rendering

Also called: Atmospheric Scattering Skydome, Nishita Physical Sky Model, Nishita Sky Rendering, Single Scattering Atmospheric Model, Single-Scattering Sky Rendering, Single-Scattering Sky-Rendering Approximation

## Overview
Single-scattering atmosphere rendering computes the color of the sky by numerically integrating the in-scattered light from a single distant light source (the sun) along a view ray through a spherical atmospheric shell [S1, S11, unofficial]. It solves the Radiative Transfer Equation (RTE) under the assumption that photons scatter only once before reaching the observer, which is valid for altitude angles greater than ~16 degrees where the expected number of scattering events is less than one [S3]. It sets itself apart from [Multiple Scattering Models](10687-multiple-scattering-models.md) by ignoring light that scatters multiple times, and from [Analytical Single Scattering without Boundaries](7210-analytical-single-scattering-without-boundaries.md) by explicitly handling the spherical geometry of the planet and atmosphere boundaries [S11, unofficial].

## How it works
**Inputs:** Camera position ($P_O$), camera view direction ($\omega$), sun direction ($\omega_{sun}$), planet radius ($R_p$), atmosphere radius ($R_a$), and physical constants (scattering/absorption coefficients, scale heights) [S2, S11, unofficial].
**Outputs:** Radiance ($L$) and transmittance ($T$) for the pixel [S1, unofficial].

**Data Structures:**
*   `sky_radiance_and_transmittance`: Struct containing `radiance` (float3) and `transmittance` (float3) [S1, unofficial].
*   Uniforms: `planetRadius`, `atmosphereRadius`, `rayleighCoeffs` (vec3), `mieCoeffs` (vec3), `ozoneCoeffs` (vec3), `rayleighHeight`, `mieHeight`, `ozoneHeight`, `mieAsymmetry` (g) [S8, unofficial].

**Physical Constants (Typical Values):**
*   Rayleigh scattering at sea level: $\sigma_{s,R} = (5.8, 13.5, 33.1) \times 10^{-6} \, m^{-1}$ [S11, unofficial].
*   Mie scattering at sea level: $\sigma_{s,M} = (21, 21, 21) \times 10^{-6} \, m^{-1}$ [S11, unofficial].
*   Ozone absorption at sea level: $\sigma_{a,O} = (3.426, 8.298, 0.356) \times 0.06 \times 10^{-5} \, m^{-1}$ [S11, unofficial].
*   Scale heights: $H_R = 8000 \, m$, $H_M = 1200 \, m$, $H_O = 8000 \, m$ [S11, unofficial].
*   Mie asymmetry factor: $g = 0.76$ or $0.8$ [S11, unofficial].

**Formulas:**
1.  **Density Profiles:**
    $$ \rho_R(h) = \exp(-\max(0, h / H_R)) $$
    $$ \rho_M(h) = \exp(-\max(0, h / H_M)) $$
    $$ \rho_O(h) = \max(0, 1 - |h - 25000| / 15000) $$
    where $h$ is height above planet surface [S1, unofficial].

2.  **Phase Functions:**
    *   Rayleigh: $P_R(\cos\theta) = \frac{3(1 + \cos^2\theta)}{16\pi}$ [S1, unofficial].
    *   Mie (Nishita): $P_M(\cos\theta) = \frac{1 - k^2}{4\pi (1 - k \cos\theta)^2}$ where $k = 1.55g - 0.55g^3$ [S1, unofficial].
    *   Mie (Hillaire): $P_M(\cos\theta) = \frac{3(1-g^2)}{2(2+g^2)} \frac{1+\cos^2\theta}{(1+g^2-2g\cos\theta)^{1.5}}$ [S8, unofficial].

3.  **Optical Depth & Transmittance:**
    Optical depth $\tau$ is the integral of the extinction coefficient $\sigma_t$ along a path [S11, unofficial]. Transmittance $T = \exp(-\tau)$ [S11, unofficial]. Total extinction includes scattering and absorption: $\sigma_t = \sigma_{s,R} + 1.11\sigma_{s,M} + \sigma_{a,O}$ [S11, unofficial].

**Algorithm Steps:**
1.  **Ray-Atmosphere Intersection:** Compute entry ($t_{in}$) and exit ($t_{out}$) distances of the view ray from the camera position through the atmosphere sphere ($R_a$) and planet sphere ($R_p$). If the ray starts inside the planet, advance the start point to the exit intersection [S1, S8, unofficial].
2.  **Sampling:** Divide the atmospheric path into $N$ steps. Use a power-law distribution to allocate more samples near the camera: $t_i = (\frac{i}{N})^E \cdot L$, where $E = 1 + \max(0, 1 - h/H) \cdot 8$ [S1, unofficial].
3.  **Loop:** For each sample point $P_i$:
    a. Calculate height $h = |P_i| - R_p$.
    b. Compute local densities $\rho_R, \rho_M, \rho_O$ [S1, unofficial].
    c. Compute **View Optical Depth** ($\tau_{view}$) from $P_i$ to camera [S1, unofficial].
    d. Compute **Light Optical Depth** ($\tau_{light}$) from $P_i$ to the sun (through atmosphere) [S1, unofficial].
    e. Compute transmittance: $T = \exp(-(\sigma_{s,R}\tau_{view,R} + \sigma_{s,M}\tau_{view,M} + \sigma_{a,O}\tau_{view,O} + \dots))$ [S1, S11, unofficial].
    f. Accumulate scattered light: $L_{scat} += \rho \cdot P(\theta) \cdot T \cdot \Delta s$ [S1, unofficial].
4.  **Final Color:** Combine accumulated scattering with direct sun disk (if visible) and background [S11, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2): return sum(a*b for a,b in zip(v1, v2))
def length(v): return math.sqrt(dot(v, v))
def normalize(v): l = length(v); return [x/l for x in v] if l > 0 else v
def vec3_add(a, b): return [a[i]+b[i] for i in range(3)]
def vec3_scale(a, s): return [a[i]*s for i in range(3)]

def render_single_scattering_atmosphere(camera_pos, camera_dir, sun_dir, planet_radius, atmosphere_radius, step_count, rayleigh_coeffs, mie_coeffs, ozone_coeffs, rayleigh_height, mie_height, ozone_height, ozone_falloff, mie_asymmetry):
    # 1. Ray-Sphere Intersection
    def ray_sphere_intersection(origin, direction, radius):
        a = 1.0
        b = 2.0 * dot(origin, direction)
        c = dot(origin, origin) - radius * radius
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0:
            return (-1.0, -1.0)
        r0 = (-b - math.sqrt(discriminant)) / (2.0 * a)
        r1 = (-b + math.sqrt(discriminant)) / (2.0 * a)
        return (min(r0, r1), max(r0, r1))

    atmos_hit = ray_sphere_intersection(camera_pos, camera_dir, atmosphere_radius)
    if atmos_hit[0] > atmos_hit[1]:
        return {"radiance": [0.0, 0.0, 0.0], "transmittance": [1.0, 1.0, 1.0]}
    
    planet_hit = ray_sphere_intersection(camera_pos, camera_dir, planet_radius)
    if planet_hit[0] > 0.0:
        camera_pos = vec3_add(camera_pos, vec3_scale(camera_dir, planet_hit[0]))
        atmos_hit = (atmos_hit[0] - planet_hit[0], atmos_hit[1] - planet_hit[0])
        
    ray_length = atmos_hit[1]
    if ray_length <= 0.0:
        return {"radiance": [0.0, 0.0, 0.0], "transmittance": [1.0, 1.0, 1.0]}

    # 2. Initialize Accumulators
    rayleigh_acc = [0.0, 0.0, 0.0]
    mie_acc = [0.0, 0.0, 0.0]
    optical_depth_view = [0.0, 0.0, 0.0]
    prev_t = 0.0
    
    # 3. Integration Loop
    for i in range(step_count):
        # Power-law sampling distribution
        sample_pos = vec3_add(camera_pos, vec3_scale(camera_dir, prev_t))
        ray_height = length(sample_pos) - planet_radius
        exponent = 1.0 + max(0.0, 1.0 - ray_height / atmosphere_radius) * 8.0
        t = pow(float(i) / float(step_count), exponent) * ray_length
        
        step_size = t - prev_t
        prev_t = t
        
        # Sample point
        p = vec3_add(camera_pos, vec3_scale(camera_dir, t))
        height = length(p) - planet_radius
        
        # Density
        rho_r = math.exp(-max(0.0, height / rayleigh_height))
        rho_m = math.exp(-max(0.0, height / mie_height))
        rho_o = max(0.0, 1.0 - abs(height - ozone_height) / ozone_falloff)
        
        # Update View Optical Depth (from p to camera)
        optical_depth_view = [optical_depth_view[j] + [rho_r, rho_m, rho_o][j] * step_size for j in range(3)]
        
        # Light Optical Depth (from p to sun)
        sun_hit = ray_sphere_intersection(p, sun_dir, atmosphere_radius)
        sun_dist = max(0.0, sun_hit[1])
        light_od = integrate_optical_depth(p, sun_dir, sun_dist, planet_radius, atmosphere_radius, rayleigh_height, mie_height, ozone_height, ozone_falloff)
        
        # Transmittance: T = exp(-(sigma_s,R * tau_view,R + sigma_s,M * tau_view,M + sigma_a,O * tau_view,O + ...))
        transmittance = [0.0, 0.0, 0.0]
        for j in range(3):
            coeff = [rayleigh_coeffs[j], mie_coeffs[j], ozone_coeffs[j]][j]
            transmittance[j] = math.exp(-coeff * (optical_depth_view[j] + light_od[j]))
        
        # Phase Function
        cos_theta = dot(normalize(camera_dir), normalize(sun_dir))
        phase_r = 3.0 * (1.0 + cos_theta * cos_theta) / (16.0 * math.pi)
        g = mie_asymmetry
        k = 1.55 * g - 0.55 * g * g * g
        phase_m = (1.0 - k * k) / (4.0 * math.pi * pow(1.0 - k * cos_theta, 2.0))
        
        # Accumulate
        rayleigh_acc = [rayleigh_acc[j] + transmittance[j] * phase_r * rho_r * step_size for j in range(3)]
        mie_acc = [mie_acc[j] + transmittance[j] * phase_m * rho_m * step_size for j in range(3)]
        
    # 4. Final Radiance
    sun_intensity = 1.0
    radiance = [rayleigh_acc[j] * rayleigh_coeffs[j] + mie_acc[j] * mie_coeffs[j] for j in range(3)]
    radiance = [radiance[j] * sun_intensity for j in range(3)]
    
    # Final Transmittance (Camera to Atmosphere Exit)
    final_transmittance = [math.exp(-optical_depth_view[j] * [rayleigh_coeffs[j], mie_coeffs[j], ozone_coeffs[j]][j]) for j in range(3)]
    
    return {"radiance": radiance, "transmittance": final_transmittance}

def integrate_optical_depth(origin, direction, max_dist, planet_radius, atmosphere_radius, rayleigh_height, mie_height, ozone_height, ozone_falloff):
    steps = 8
    ds = max_dist / float(steps)
    od = [0.0, 0.0, 0.0]
    for i in range(steps):
        s = vec3_add(origin, vec3_scale(direction, (i + 0.5) * ds))
        if length(s) > atmosphere_radius:
            break
        h = length(s) - planet_radius
        rho_r = math.exp(-max(0.0, h / rayleigh_height))
        rho_m = math.exp(-max(0.0, h / mie_height))
        rho_o = max(0.0, 1.0 - abs(h - ozone_height) / ozone_falloff)
        od = [od[j] + [rho_r, rho_m, rho_o][j] * ds for j in range(3)]
    return od
```

**Pitfalls:**
*   Ray originating inside the planet: Handled by checking `atmosphere_hit.x > 0.0`. The start point is advanced to the exit intersection and ray length is reduced accordingly to prevent invalid density sampling [S1, unofficial].
*   Ray missing the atmosphere: `sky_atmosphere_intersection` returns `(-1, -1)`. `final_ray_length` is clamped to `ray_length`, and the loop proceeds with zero or negligible density contributions [S1, unofficial].
*   Large physical luminance values may overflow non-physical renderers. Solution: Replace ground illuminance $120,000$ with $2\pi$ to normalize ground luminance to 1 for a Lambertian surface with albedo 0.5 [S11, unofficial].
*   The atmosphere model is an approximation because the integration loop is removed in some implementations, resulting in a single-step calculation rather than full multi-sample integration [S2, unofficial].

## Subtopics

### [Sky View LUT with Angular Compression](6648-sky-view-lut-with-angular-compression.md)
A technique for rendering sky and atmosphere using a precomputed Look-Up Table (LUT) with angular compression, ported from a reference implementation. It builds on [Single-Scattering Atmosphere Rendering](3289-single-scattering-atmosphere-rendering.md) by storing precomputed radiance values in a compressed texture space for efficient runtime lookup.

### [Spectral Scattering Model for Atmosphere](9399-spectral-scattering-model-for-atmosphere.md)
This method visualizes the Earth from outer space by simulating light transport through a planetary atmosphere and large water bodies, accounting for Rayleigh and Mie scattering, direct illumination, indirect scattered light, interreflections between surface and volume, and seabed reflections. It sets itself apart from its siblings by employing fully spectral computations (precomputed into lookup tables) to achieve high realism in color reproduction, supporting arbitrarily dense atmospheres and water surfaces within a single precomputation framework for real-time GPU rendering. Unlike [Single-Scattering Atmosphere Rendering](3289-single-scattering-atmosphere-rendering.md), which focuses on single scattering approximations, this method computes multiple scattering orders (typically up to 6) and integrates water body optics.

### [Jensen Nighttime Sky Rendering](12290-jensen-nighttime-sky-rendering.md)
Jensen Nighttime Sky Rendering is a method for rendering the night sky by simulating illumination from the Moon, stars, zodiacal light, and the atmosphere itself. It sets itself apart by combining the atmospheric model and phase functions of Nishita with a hybrid transport simulation that uses distribution ray-tracing and ray-marching to approximate multiple scattering effects, specifically targeting the low-light conditions of nighttime.

### Water Scattering Precomputation
Uses different physical constants and parameterization for the water texture compared to atmospheric scattering [S5]. Calculate incident light for water as attenuated through the atmosphere: $I_0^I(\lambda) = I^I(\lambda)e^{-t(P_g P, \lambda)}$ [S5]. Reduce the 4D water scattering texture to a 3D texture for rendering by using only the subset corresponding to observer depth $d=0$m [S5]. If observers below the water surface are needed, the full 4D texture can be used, fetching based on observer depth $d$ [S5]. For low accuracy requirements, only the first scattering order is needed for water because it is a weakly scattering medium [S5].

### Water Scattering Model
Water scattering model is similar to atmospheric but volume is between water level and seabed [S5]. Water has significant absorption (mainly red) and constant density [S5]. Terms for water are indicated with superscript 'water' [S5]. Density scale function $\rho$ is removed from equations [S5]. Water attenuation coefficient: $t^{\text{water}}(S, \lambda) = \|S\| (\zeta^a + \zeta^b)(\lambda)$ [S5]. Absorption and scattering coefficients for clear water ($\zeta_a, \zeta_s$) from [Buiteveld et al. 1994], sampled at 2nm [S5]. Mie scattering is not explicitly modeled in water because data for seawater is unavailable and it is strongly anisotropic (forward lobe), only noticeable looking towards light source. Since observers are above water level, it is neglected [S5].

### Jackèl and Walter Atmospheric Rendering
Highly realistic atmospheric rendering, allowing modeling of real world atmospheres (composed by ozone, haze, dust, soot, sulphur acid, etc.) [S4]. Combine four sub-models, consisting of a number of concentric shells, to determine atmospheric model: clear air, aerosol, ozone and rain layer [S4]. Account for both Rayleigh and Mie scattering [S4]. Approximate second order scattering to obtain more accurate results [S4]. Authors do not explain how the second order scattering approximation is performed [S4].

### Preetham Sky Model
Considered the rendering of outdoor scenes including sunlight and skylight, and the effects of aerial perspective (de-saturation and color shift of distant objects) [S4]. Two inexpensive analytic models are developed [S4]. Compute the sky spectral radiance function for a set of sun positions and turbidities (using the method of Nishita et al. [59]), then fit a parametric function [S4]. Wilkie et al. propose a simple analytical model for skylight polarisation to be added to Preetham’s skylight model [S4].

## Operating characteristics
**Time Complexity:** $O(STEPS)$ per pixel for the luminance integral and $O(STEPS)$ for transmittance calculations, where STEPS is the number of integration segments [S11, unofficial]. Typical implementations use 16-64 steps [S8, S10, S11, unofficial].
**Memory Complexity:** $O(1)$ for the direct integration method [S11, unofficial].
**Usage:** Used in real-time rendering [S8, S11, unofficial]. Accuracy degrades at low sun angles (high optical depth) where single-scattering assumption fails [S3].
**Limitations:** Fails to render halos, glories, or deep atmospheric colors at twilight due to lack of multiple scattering [S3][S11, unofficial].

## Background
Originated from the work of Nishita et al. (1993) "Display of the Earth from Space" and subsequent refinements by Preetham et al. (1999) and Hillaire (2016/2020) [S11, unofficial][S4]. It is widely used in real-time game engines (e.g., Blender, BabylonJS) and educational rendering tutorials [S6, S8, S11, unofficial].

## Sources
[S1] Nelarius/vxray, https://github.com/Nelarius/vxray, fetched 2026-10-24 (unofficial)
[S2] GitHub - razzle-reinizu/Voxel-World-Shader: A GLSL voxel-world shader ..., https://github.com/razzle-reinizu/Voxel-World-Shader, fetched 2026-10-25 (unofficial)
[S3] Efficient Rendering of Atmospheric Phenomena, https://doi.org/10.2312/egwr/egsr04/375-386, fetched 2026-10-26
[S4] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S5] Real-time spectral scattering in large-scale natural participating media, https://doi.org/10.1145/1925059.1925074, fetched 2026-10-28
[S6] Fix voxel GI/AO cone tracing, https://github.com/armory3d/armory/pull/3343, fetched 2026-10-26 (unofficial)
[S7] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
[S8] BarthPaleologue/volumetric-atmospheric-scattering, https://github.com/BarthPaleologue/volumetric-atmospheric-scattering, fetched 2026-10-27 (unofficial)
[S9] Depersonalizc/volumetric-clouds, https://github.com/Depersonalizc/volumetric-clouds, fetched 2026-10-27 (unofficial)
[S10] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
[S11] Sky and Atmosphere rendering: A physical approach, https://cpp-rendering.io/sky-and-atmosphere-rendering/, fetched 2026-10-28 (unofficial)
[S12] Add volumetric rendering, advanced materials, and imager effects, https://github.com/MihrimatriX/photon-engine/pull/3, fetched 2026-10-28 (unofficial)
