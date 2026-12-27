# Atmospheric Ray Marching

Also called: Basic Volumetric Rendering Atmosphere

## Overview
Atmospheric Ray Marching is a ray marching technique for rendering planetary atmospheres using single scattering, exponential density falloff, and the Rayleigh phase function [S1, unofficial]. It discretizes the Radiative Transfer Equation (RTE) along view rays to compute inscattered light and shadowing [Parent](19067-atmospheric-scattering-models.md).

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position, view direction (derived from fragment coordinates and FOV), sun direction, planet radius ($R_{planet}$), atmosphere radius ($R_{atm}$), scale height ($H$), and physical constants (scattering/absorption coefficients) [S1, unofficial].
*   **Outputs:** Final radiance color for each pixel [S1, unofficial].

**Data Structures:**
The method uses uniform buffers for camera and scene parameters [S1, unofficial]:
*   `cameraMatrices` (std140): Contains `viewMatrix`, `projectionMatrix`, `cameraMatrix` [S1, unofficial].
*   `cameraUniforms` (std140): Contains `cameraPosition` (vec3), `cameraExposure` (float), `cameraFOV` (float) [S1, unofficial].

**Parameters:**
*   `STEPS_PRIMARY`: Number of steps for the main view ray. Default: 32 [S1, unofficial].
*   `STEPS_LIGHT`: Number of steps for the light ray (shadow ray). Default: 32 [S1, unofficial].
*   `GAMMA`: Gamma correction value. Default: 2.2 [S1, unofficial].
*   `rayleigh`: Rayleigh scattering coefficient vector $\vec{3}(5.802, 13.558, 33.1) \times 10^{-6}$ [S1, unofficial].
*   `ozone`: Ozone absorption coefficient vector $\vec{3}(0.650, 1.881, 0.085) \times 3 \times 10^{-6}$ [S1, unofficial].
*   $\sigma_S$: Scattering coefficient, equal to `rayleigh` [S1, unofficial].
*   $\sigma_T$: Extinction coefficient, equal to `rayleigh` + `ozone` [S1, unofficial].

**Formulas:**
*   **Exponential Density Falloff:** $\rho(h) = e^{-h / H}$, where $h$ is height above the planet surface and $H$ is the scale height [S1, unofficial].
*   **Rayleigh Phase Function:** $P(\theta) = \frac{3}{16\pi} (1 + \cos^2\theta)$, where $\theta$ is the scattering angle [S1, unofficial].
*   **Sphere Intersection:** For a ray $\vec{o} + t\vec{d}$ and sphere radius $R$, solve $a t^2 + b t + c = 0$ with $a=1, b=2\vec{o}\cdot\vec{d}, c=\vec{o}\cdot\vec{o}-R^2$. Roots are $\frac{-b \pm \sqrt{b^2-4ac}}{2a}$ [S1, unofficial].

**Algorithm Steps:**
1.  **Ray Direction:** Calculate the view ray direction $\vec{d}$ from fragment coordinates $(x, y)$ and resolution $(w, h)$: $\vec{d} = \text{normalize}((x - 0.5w, y - 0.5h, -z))$ where $z = (0.5h) / \tan(0.5 \times \text{FOV})$ [S1, unofficial].
2.  **Intersect Atmosphere:** Intersect the view ray with the atmosphere sphere (radius $R_{atm}$) and planet sphere (radius $R_{planet}$) using the quadratic formula to determine the entry and exit points [S1, unofficial].
3.  **Initialize Accumulators:** Set total transmittance $T_{total} = 1.0$ and accumulated radiance $L_{out} = \vec{0}$ [G].
4.  **Ray Marching Loop:** Iterate $i$ from 0 to `STEPS_PRIMARY`:
    a. Calculate sample point $\vec{p}$ along the view ray.
    b. Calculate height $h$ of $\vec{p}$ above the planet surface.
    c. Calculate density $\rho = e^{-h / H}$.
    d. **Shadow Test:** Check if $\vec{p}$ is in shadow by intersecting a light ray from $\vec{p}$ towards the sun with a sphere of radius $0.95 R_{planet}$ to avoid banding artifacts [S1, unofficial].
    e. **Calculate Inscatter:** If not in shadow, calculate optical depth $\tau_{light}$ along the light ray from $\vec{p}$ to the atmosphere boundary by marching `STEPS_LIGHT` steps towards the sun, summing exponential densities, and multiplying by step size. Calculate inscattered radiance $L_{in} = S_{sun} C_{sun} e^{-\sigma_T \tau_{light}}$ [S1, unofficial].
    f. **Update Transmittance:** $T_{total} = T_{total} e^{-\sigma_T \rho \Delta s}$, where $\Delta s$ is the step size [S1, unofficial].
    g. **Accumulate Radiance:** $L_{out} += T_{total} \sigma_S \rho P(\theta) L_{in} \Delta s$ [S1, unofficial].
5.  **Gamma Correction:** Apply gamma correction to $L_{out}$ using `GAMMA` [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def atmospheric_ray_marching(camera_pos, camera_dir, sun_dir, sun_color, sun_intensity, 
                             planet_radius, atm_radius, scale_height, steps_primary, steps_light):
    # Constants from evidence
    rayleigh = [5.802, 13.558, 33.1]
    ozone = [0.650, 1.881, 0.085]
    sigma_s = [rayleigh[i] * 1e-6 for i in range(3)]
    sigma_t = [rayleigh[i] * 1e-6 + ozone[i] * 3e-6 for i in range(3)]
    sun_term = [sun_color[i] * sun_intensity for i in range(3)]

    # Initialize accumulators
    total_transmittance = 1.0
    accumulated_radiance = [0.0, 0.0, 0.0]

    # Step size calculation (not specified in sources)
    step_size = (atm_radius - planet_radius) / steps_primary

    for i in range(steps_primary):
        # Calculate sample point along view ray
        sample_pos = [camera_pos[j] + camera_dir[j] * (i * step_size) for j in range(3)]
        
        # Calculate height above planet surface
        height = (sample_pos[0]**2 + sample_pos[1]**2 + sample_pos[2]**2)**0.5 - planet_radius
        
        # Exponential density falloff
        density = math.exp(-height / scale_height)
        
        # Shadow test: intersect light ray from sample_pos towards sun
        # Sphere radius for shadow test is 0.95 * planet_radius to avoid banding
        shadow_sphere_radius = 0.95 * planet_radius
        light_ray_origin = sample_pos
        light_ray_dir = normalize(sun_dir)
        
        # Solve quadratic for light ray intersection with shadow sphere
        o = light_ray_origin
        d = light_ray_dir
        a = 1.0
        b = 2.0 * dot(o, d)
        c = dot(o, o) - shadow_sphere_radius**2
        discriminant = b*b - 4*a*c
        
        in_shadow = False
        if discriminant >= 0:
            sqrt_disc = math.sqrt(discriminant)
            t1 = (-b - sqrt_disc) / (2*a)
            t2 = (-b + sqrt_disc) / (2*a)
            if t1 > 0 or t2 > 0:
                in_shadow = True
        
        # Calculate inscattered light if not in shadow
        inscattered_light = [0.0, 0.0, 0.0]
        if not in_shadow:
            # Calculate optical depth along light ray
            tau_light = 0.0
            # Step size for light ray not specified in sources
            light_step_size = shadow_sphere_radius / steps_light
            
            current_light_pos = sample_pos
            for j in range(steps_light):
                light_height = (current_light_pos[0]**2 + current_light_pos[1]**2 + current_light_pos[2]**2)**0.5 - planet_radius
                light_density = math.exp(-light_height / scale_height)
                tau_light += light_density * light_step_size
                current_light_pos = [current_light_pos[k] + light_ray_dir[k] * light_step_size for k in range(3)]
                
                # Check if light ray has exited atmosphere or hit planet
                dist_sq = current_light_pos[0]**2 + current_light_pos[1]**2 + current_light_pos[2]**2
                if dist_sq > atm_radius**2 or dist_sq < planet_radius**2:
                    break
            
            # Calculate inscatter
            extinction_factor = math.exp(-sigma_t[0] * tau_light)
            inscattered_light = [sun_term[k] * extinction_factor for k in range(3)]
        
        # Update total transmittance
        extinction = math.exp(-sigma_t[0] * density * step_size)
        total_transmittance *= extinction
        
        # Calculate scattering angle theta
        # Angle between view direction (from sample to camera) and light direction (from sample to sun)
        cos_theta = dot([-camera_dir[k] for k in range(3)], normalize(sun_dir))
        
        # Rayleigh phase function
        phase = (3.0 / (16.0 * math.pi)) * (1.0 + cos_theta**2)
        
        # Accumulate radiance
        scattered_radiance = [total_transmittance * sigma_s[k] * density * phase * inscattered_light[k] * step_size for k in range(3)]
        accumulated_radiance = [accumulated_radiance[k] + scattered_radiance[k] for k in range(3)]
    
    # Apply gamma correction
    gamma = 2.2
    final_color = [accumulated_radiance[k]**(1.0 / gamma) for k in range(3)]
    
    return final_color
```

## Subtopics

### [Atmospheric Scattering Post-Process](18064-atmospheric-scattering-post-process.md)
A post-processing technique that renders volumetric atmospheric scattering (Rayleigh, Mie, and Ozone absorption) over a scene by tracing rays through a spherical atmosphere shell, accounting for occlusion by scene geometry. It differs from in-scene atmospheric rendering by operating on the final screen buffer, using the depth map to determine ray termination distances, and applying tonemapping and saturation adjustments to the accumulated light.

## Operating characteristics
Not given in the sources.

## Background
The method is based on the "Basic Volumetric Rendering" workshop presented at the Graphics Programming Conference in Breda, 2024 [S1, unofficial]. It builds upon the shared principles of atmospheric scattering models, specifically the discretization of the Radiative Transfer Equation (RTE) along a ray [Parent](19067-atmospheric-scattering-models.md). The specific implementation details, such as the use of exponential density falloff and Rayleigh phase function, are characteristic of early real-time atmospheric rendering techniques.

## Sources
[S1] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
