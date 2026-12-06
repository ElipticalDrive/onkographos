# Atmospheric Ray Marching
Also called: Basic Volumetric Rendering Atmosphere

## Overview
Atmospheric Ray Marching is a technique for rendering planetary atmospheres using single scattering, exponential density falloff, and the Rayleigh phase function [S1, unofficial]. It solves the Radiative Transfer Equation for a spherical atmosphere by marching along view rays and light rays to compute inscattered sunlight and shadowing [S1, unofficial]. It is distinguished from [Ray Marching with Single Scattering](2057-ray-marching-with-single-scattering.md) by its specific application to planetary spheres with analytical density profiles and its handling of shadow rays for occlusion [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position $\mathbf{o}$, direction $\mathbf{d}$, planet radius $R_{planet}$, atmosphere radius $R_{atm}$, sun direction $\mathbf{s}$, scale height $H$, and physical coefficients (scattering, absorption) [S1, unofficial].
*   **Outputs:** Final pixel color $L_{out}$ [S1, unofficial].

**Data Structures:**
*   **Uniforms:** `cameraMatrices` (std140) containing `viewMatrix`, `projectionMatrix`, `cameraMatrix`; `cameraUniforms` (std140) containing `cameraPosition` (vec3), `cameraExposure` (float), `cameraFOV` (float) [S1, unofficial].
*   **Constants:** `rayleigh` = vec3(5.802, 13.558, 33.1) $\times 10^{-6}$; `ozone` = vec3(0.650, 1.881, 0.085) $\times 3 \times 10^{-6}$; `sigmaS` (scattering coefficient) = `rayleigh`; `sigmaT` (extinction coefficient) = `rayleigh` + `ozone`; `STEPS_PRIMARY` = 32; `STEPS_LIGHT` = 32; `GAMMA` = 2.2 [S1, unofficial].

**Formulas:**
*   **Rayleigh Phase Function:** $P(\theta) = \frac{3}{16\pi} (1 + \cos^2\theta)$, where $\theta$ is the scattering angle between the view direction and the sun direction [S1, unofficial].
*   **Exponential Density Falloff:** $\rho(h) = e^{-h / H}$, where $h$ is the height above the planet surface and $H$ is the scale height [S1, unofficial].
*   **Sphere Intersection:** For a ray $r(t) = \mathbf{o} + t\mathbf{d}$ and sphere radius $R$, solve $at^2 + bt + c = 0$ with $a=1$, $b=2\mathbf{o}\cdot\mathbf{d}$, $c=\mathbf{o}\cdot\mathbf{o}-R^2$. Roots are $t = \frac{-b \pm \sqrt{b^2-4ac}}{2a}$ [S1, unofficial].

**Algorithm Steps:**
1.  **Ray Direction:** Calculate the view ray direction $\mathbf{d}$ from fragment coordinates $(x, y)$ and resolution $res$:
    $$ \mathbf{d} = \text{normalize}\left( \left( \frac{x}{res.x} - 0.5, \frac{y}{res.y} - 0.5, -z \right) \right) $$
    where $z = \frac{0.5 \cdot res.y}{\tan(0.5 \cdot FOV)}$ [S1, unofficial].
2.  **Intersect Atmosphere:** Compute the entry and exit points of the view ray with the atmosphere sphere ($R_{atm}$) and planet sphere ($R_{planet}$) using the quadratic formula [S1, unofficial]. Determine the valid segment $[t_{start}, t_{end}]$ for marching [S1, unofficial].
3.  **Initialize Accumulators:** Set total transmittance $T_{total} = 1.0$ and accumulated radiance $L_{out} = 0$ [S1, unofficial].
4.  **March View Ray:** Loop $i$ from 0 to $STEPS\_PRIMARY - 1$:
    a.  Calculate step size $\Delta s = \frac{t_{end} - t_{start}}{STEPS\_PRIMARY}$ [S1, unofficial].
    b.  Compute current position $\mathbf{p} = \mathbf{o} + (t_{start} + i \cdot \Delta s) \mathbf{d}$ [S1, unofficial].
    c.  Compute height $h = \|\mathbf{p}\| - R_{planet}$ [S1, unofficial].
    d.  Evaluate density $\rho = e^{-h / H}$ [S1, unofficial].
    e.  **Shadow Test:** Cast a shadow ray from $\mathbf{p}$ towards the sun $\mathbf{s}$ [S1, unofficial]. Intersect this ray with a sphere of radius $0.95 R_{planet}$ to determine if the point is in shadow [S1, unofficial]. Using $0.95 R_{planet}$ avoids banding artifacts at sunset [S1, unofficial].
    f.  **Inscattering Calculation:** If not in shadow:
        i.  Compute optical depth to the sun $\tau_{light}$ by marching $STEPS\_LIGHT$ steps towards the sun, summing $\rho \cdot \Delta s_{light}$ [S1, unofficial].
        ii. Compute inscattered radiance $L_{in} = S_{sun} C_{sun} e^{-\sigma_T \tau_{light}}$, where $S_{sun}$ is solar spectral irradiance and $C_{sun}$ is a constant [S1, unofficial].
    g.  **Update Transmittance:** $T_{total} \leftarrow T_{total} \cdot e^{-\sigma_T \rho \Delta s}$ [S1, unofficial].
    h.  **Accumulate:** $L_{out} \leftarrow L_{out} + T_{total} \cdot \sigma_S \cdot \rho \cdot P(\theta) \cdot L_{in} \cdot \Delta s$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def atmospheric_ray_marching(camera_pos, camera_dir, sun_dir, planet_radius, atm_radius, scale_height, solar_irradiance):
    # Constants [S1, unofficial]
    rayleigh = [5.802e-6, 13.558e-6, 33.1e-6]
    ozone = [0.650e-6, 1.881e-6, 0.085e-6]
    sigma_s = rayleigh[:]
    sigma_t = [rayleigh[i] + ozone[i] for i in range(3)]
    steps_primary = 32
    steps_light = 32
    light_step = 100.0  # Step size for light ray not given in sources [G]

    dir = normalize(camera_dir)

    # Intersect view ray with atmosphere and planet spheres [S1, unofficial]
    t_atm_start, t_atm_end = intersect_sphere(camera_pos, dir, atm_radius)
    t_planet_start, t_planet_end = intersect_sphere(camera_pos, dir, planet_radius)

    # Determine valid marching segment [S1, unofficial]
    t_start = max(t_atm_start, t_planet_start)
    t_end = min(t_atm_end, t_planet_end)
    if t_end < t_start:
        return [0.0, 0.0, 0.0]

    delta_s = (t_end - t_start) / steps_primary
    t_total_transmittance = [1.0, 1.0, 1.0]
    l_out = [0.0, 0.0, 0.0]

    for i in range(steps_primary):
        t = t_start + i * delta_s
        p = add(camera_pos, scale(dir, t))
        h = length(p) - planet_radius
        rho = math.exp(-h / scale_height)

        # Shadow test: ray from p towards sun, intersect with 0.95*R_planet [S1, unofficial]
        in_shadow = is_in_shadow(p, sun_dir, planet_radius * 0.95)

        l_in = [0.0, 0.0, 0.0]
        if not in_shadow:
            tau_light = compute_optical_depth_to_sun(p, sun_dir, steps_light, light_step, scale_height, planet_radius)
            # L_in = S_sun * C_sun * exp(-sigma_T * tau_light) [S1, unofficial]
            l_in = [solar_irradiance[j] * math.exp(-sigma_t[j] * tau_light) for j in range(3)]

        # Phase function [S1, unofficial]
        cos_theta = dot(sun_dir, dir)
        phase = (3.0 / (16.0 * math.pi)) * (1.0 + cos_theta * cos_theta)

        # Update transmittance [S1, unofficial]
        for j in range(3):
            t_total_transmittance[j] *= math.exp(-sigma_t[j] * rho * delta_s)

        # Accumulate radiance [S1, unofficial]
        for j in range(3):
            l_out[j] += t_total_transmittance[j] * sigma_s[j] * rho * phase * l_in[j] * delta_s

    return l_out

def intersect_sphere(ray_o, ray_d, radius):
    a = 1.0
    b = 2.0 * dot(ray_o, ray_d)
    c = dot(ray_o, ray_o) - radius * radius
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return -1.0, -1.0
    sqrt_disc = math.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2.0 * a)
    t2 = (-b + sqrt_disc) / (2.0 * a)
    return t1, t2

def is_in_shadow(point, sun_dir, shadow_radius):
    # Ray from point towards sun [S1, unofficial]
    ray_o = point
    ray_d = sun_dir
    t1, t2 = intersect_sphere(ray_o, ray_d, shadow_radius)
    # If intersection distance is positive, the planet blocks the sun [S1, unofficial]
    return t1 > 0.0 or t2 > 0.0

def compute_optical_depth_to_sun(point, sun_dir, steps, step_size, scale_height, planet_radius):
    tau = 0.0
    for i in range(steps):
        p = add(point, scale(sun_dir, i * step_size))
        h = length(p) - planet_radius
        rho = math.exp(-h / scale_height)
        tau += rho * step_size
    return tau

# Helper vector operations
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def length(v): return math.sqrt(dot(v, v))
def normalize(v): l = length(v); return [x / l for x in v]
def add(a, b): return [x + y for x, y in zip(a, b)]
def scale(v, s): return [x * s for x in v]
```

## Subtopics

### [Atmospheric Scattering Post-Process](18064-atmospheric-scattering-post-process.md)
A post-processing technique that renders volumetric atmospheric scattering (Rayleigh, Mie, and Ozone absorption) over a scene by tracing rays through a spherical atmosphere shell, accounting for occlusion by scene geometry. It differs from in-scene atmospheric rendering by operating on the final screen buffer, using the depth map to determine ray termination distances, and applying tonemapping and saturation adjustments to the accumulated light. Choose this when atmospheric effects need to be applied uniformly across a rendered scene without modifying the primary geometry pipeline.

## Operating characteristics
*   **Complexity:** Time complexity is $O(N \cdot M)$ per pixel, where $N$ is `STEPS_PRIMARY` and $M$ is `STEPS_LIGHT` [S1, unofficial]. Memory complexity is $O(1)$ per pixel as it computes values on the fly without storing volumetric grids [G].
*   **Performance:** The method is computationally expensive due to the nested ray marching (view ray and light ray) and exponential density calculations [S1, unofficial].

## Background
The method originates from the "Basic Volumetric Rendering" workshop at the Graphics Programming Conference in Breda, 2024 [S1, unofficial]. It is based on the repository `al-ro/volumetrics` [S1, unofficial]. The technique is a specific application of ray marching for atmospheric rendering, utilizing the Rayleigh phase function and exponential density profiles [S1, unofficial].

## Sources
[S1] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
