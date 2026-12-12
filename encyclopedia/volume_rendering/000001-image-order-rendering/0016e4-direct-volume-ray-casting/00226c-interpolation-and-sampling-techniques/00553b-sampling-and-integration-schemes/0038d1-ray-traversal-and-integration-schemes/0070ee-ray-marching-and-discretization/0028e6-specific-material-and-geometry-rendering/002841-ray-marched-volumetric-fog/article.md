# Ray-marched Volumetric Fog

Also called: Fog Filter, Fog Scattering, Forward ray-marching fog, Full-screen volumetric fog, Volumetric Fog (CRYENGINE 3), Voxel-based Volumetric Fog

## Overview
Ray-marched volumetric fog is a technique that simulates light absorption, scattering, and soft shadows by treating fog as a 3D volume of participating media traced via ray-marching from the camera to the scene [S3, unofficial]. It creates light shafts (god rays) and illuminates surfaces with scattered light, enabling aerial perspective and dynamic interaction with scene geometry and lighting [S1][S3, unofficial]. It distinguishes itself from backward ray-marching approaches by using forward ray-marching (camera to scene), which allows for early-out optimizations when transmittance drops below a threshold [S3, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Camera position, view direction, depth buffer (for scene intersection), light parameters (position, intensity $\Phi$, color), fog parameters (density $\tau$, scattering coefficient $a$, phase function parameters), and step size $\Delta l$ [S3, unofficial].
- **Outputs:** Final radiance $L$ per pixel [S3, unofficial].

**Data Structures:**
- **Depth Buffer:** 2D array of depth values $z$ corresponding to pixel UV coordinates, sampled to find the scene intersection [S3, unofficial].
- **Light Data:** Struct containing position $\mathbf{x}_L$, intensity $\Phi$, and color [S3, unofficial].
- **Fog Data:** Scalar density $\tau$ (constant for uniform fog) or sampled from a texture/volume for non-uniform fog [S3, unofficial].

**Numbered Steps:**
1. **Reconstruct 3D Position:** For each pixel with UV coordinate $(u, v)$, sample the depth buffer to get the depth value $z_{scene}$. Reconstruct the 3D world position $\mathbf{x}_{scene}$ of the scene intersection point using the camera's projection and view matrices [S3, unofficial].
2. **Initialize Ray:** Define the ray origin $\mathbf{x}_0$ as the camera position and direction $\mathbf{d}$ as the normalized vector from camera to $\mathbf{x}_{scene}$ [G].
3. **Clamp Ray Distance:** Calculate the total ray length $L_{ray} = \|\mathbf{x}_{scene} - \mathbf{x}_0\|$. Clamp this distance with a maximum value $z_{far}$ to prevent infinite marching if the ray misses the scene [S3, unofficial].
4. **Jitter Start Position:** To fix slice artifacts, add a pseudo-random delta step $\delta$ to the ray's starting position along the ray direction. This ensures samples do not align on the same "slices" across adjacent pixels [S3, unofficial].
5. **March and Accumulate:** Iterate from $n = 0$ to $N$, where $N = \lfloor L_{ray} / \Delta l \rfloor$.
   - Calculate current position: $\mathbf{x}_n = \mathbf{x}_0 + (n \Delta l + \delta) \mathbf{d}$ [S3, unofficial].
   - Calculate distance to light: $d = \|\mathbf{x}_n - \mathbf{x}_L\|$ [S3, unofficial].
   - Calculate transmittance from camera to sample: $T_n = e^{-\tau (n \Delta l + \delta)}$ [S3, unofficial].
   - Calculate in-scattering term $L_i(\mathbf{x}_n, \omega)$ (see Formula below) [S3, unofficial].
   - Accumulate radiance: $L \leftarrow L + L_i(\mathbf{x}_n, \omega) \cdot T_n \cdot \Delta l$ [S3, unofficial].
   - **Early-out:** If $T_n$ drops below a small threshold (e.g., $10^{-4}$), terminate the loop [S3, unofficial].
6. **Finalize:** The accumulated $L$ is the final fog radiance for the pixel [S3, unofficial].

**Formulas:**
The total radiance $L$ is approximated using a Riemann sum [S3, unofficial]:
$$ L = \sum_{n=0}^{N} L_i(\mathbf{x}_n, \omega) e^{-\tau l_n} \Delta l $$
Where:
- $L_i(\mathbf{x}_n, \omega)$ is the in-scattering term at step $n$ [S3, unofficial].
- $e^{-\tau l_n}$ is the transmittance from the camera to the sample point, with $l_n = n \Delta l + \delta$ [S3, unofficial].
- $\Delta l$ is the ray-march step size [S3, unofficial].
- $\tau$ is the fog density [S3, unofficial].

The in-scattering term $L_i(\mathbf{x}, \omega)$ for a point light is [S3, unofficial]:
$$ L_i(\mathbf{x}, \omega) = \frac{a \Phi}{4\pi d^2} v(\mathbf{x}) e^{-\tau d} P(\omega, \omega') $$
Where:
- $a$ is the scattering coefficient [S3, unofficial].
- $\Phi$ is the point light intensity [S3, unofficial].
- $d$ is the distance from the sample point $\mathbf{x}$ to the light source [S3, unofficial].
- $v(\mathbf{x})$ is the visibility of the sample point from the light source (set to 1 if shadow mapping is not used) [S3, unofficial].
- $e^{-\tau d}$ is the transmittance from the light to the sample point [S3, unofficial].
- $P(\omega, \omega')$ is the phase function describing the probability density of scattering direction [S3, unofficial].

**Parameters:**
- **Density ($\tau$):** Constant for uniform fog. Can be procedurally generated or sampled from textures/volumes for non-uniform fog [S3, unofficial].
- **Visibility ($v(\mathbf{x})$):** Set to 1 in basic implementations. Can be sampled from a light's cube shadow map for shadows [S3, unofficial].
- **Phase Function ($P$):** Uses the Schlick phase function approximation of Henyey-Greenstein (HG) for real-time performance [S3, unofficial].
- **Step Size ($\Delta l$):** Controls resolution and performance. Jittering reduces slice artifacts but can increase noise at larger step sizes [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_marched_volumetric_fog(camera_pos, camera_dir, depth_buffer, light_pos, light_intensity, fog_density, scattering_coeff, step_size, z_far, phase_func_params):
    L = 0.0
    # Pixel coordinates (u, v) are available from the rendering context [G]
    z_scene = depth_buffer.sample(u, v)
    x_scene = inverse_projection(camera_pos, camera_dir, z_scene) # [G]
    ray_dir = normalize(x_scene - camera_pos)
    ray_len = length(x_scene - camera_pos)
    ray_len = min(ray_len, z_far) # Clamp to prevent infinite marching [S3, unofficial]
    
    jitter = random_float(0.0, step_size) # Jitter start position to fix slice artifacts [S3, unofficial]
    num_steps = int(ray_len / step_size)
    
    for n in range(num_steps):
        l_n = n * step_size + jitter
        transmittance_camera = exp(-fog_density * l_n)
        
        if transmittance_camera < 1e-4: # Early-out optimization [S3, unofficial]
            break
            
        x_sample = camera_pos + ray_dir * l_n
        d = length(x_sample - light_pos)
        transmittance_light = exp(-fog_density * d)
        visibility = 1.0 # Default if no shadow mapping [S3, unofficial]
        
        phase = schlick_henyey_greenstein(phase_func_params, ray_dir, normalize(light_pos - x_sample))
        in_scattering = (scattering_coeff * light_intensity / (4.0 * pi * d * d)) * visibility * transmittance_light * phase
        L += in_scattering * transmittance_camera * step_size
        
    return L

def inverse_projection(camera_pos, camera_dir, z_depth):
    return camera_pos + camera_dir * z_depth # [G]

def schlick_henyey_greenstein(params, view_dir, light_dir):
    g = params.g
    cos_theta = dot(view_dir, light_dir)
    denom = 1.0 - g * g
    if denom == 0: return 1.0
    return (1.0 - g * g) / (4.0 * pi * (denom + g * g + 2.0 * g * cos_theta) * sqrt(denom + g * g + 2.0 * g * cos_theta)) # [G]
```

**Edge Cases and Pitfalls:**
- **Slice Artifacts:** Occur when rays march with the same step size starting at the same point, causing samples to align on the same "slices" [S3, unofficial]. Fixed by jittering the start position, though this can increase noise at larger step sizes [S3, unofficial].
- **Infinite Marching:** If the ray does not hit the scene, it must be clamped with a $z_{far}$ value [S3, unofficial].
- **Orthographic Mode:** This method only functions in Perspective and Free camera modes; it is disabled in Orthographic/Isometric modes [S1].
- **Ground Plane:** When enabled, the ground plane is rendered as infinitely large in all camera modes, altering scene bounds [S1].

## Subtopics

### [Ray-marched Volumetric Fog with Local Volumes and PCF Shadows](21362-ray-marched-volumetric-fog-with-local-volumes-and-pcf-shadow.md)
Renders HDR height fog and volumetric direct-light scattering by integrating exponential height density and up to 16 transformed box volumes along depth-bounded rays. It distinguishes itself by performing volume shadow lookups using hardware PCF at the actual sample point, eliminating light leakage and the cost of repeating raster surface soft-shadow filters at every march step. It operates as a full-resolution, fixed-step, single-scattering pass executed before TAA, bloom, and tone mapping.

## Operating characteristics
- **Time Complexity:** $O(N \cdot P)$, where $N$ is the number of steps per ray and $P$ is the number of pixels. The cost is linear with respect to resolution and step count [S3, unofficial].
- **Memory Complexity:** $O(1)$ per pixel for the accumulation, plus storage for the depth buffer and light data [S3, unofficial].
- **Performance:** Performance is heavily dependent on step size and scene complexity. Smaller step sizes improve quality but increase computational cost. Early-out optimization helps when transmittance is low [S3, unofficial].
- **Strengths:** Real-time performance, dynamic interaction with lighting and geometry, ability to create light shafts and soft shadows [S1][S3, unofficial].
- **Limitations:** Slice artifacts, noise at large step sizes, limited to single scattering in basic implementations, only works in perspective modes [S1][S3, unofficial].
- **When to Use:** When real-time volumetric lighting effects like god rays and aerial perspective are needed in a perspective camera setup [S1][S3, unofficial].
- **When Not to Use:** In orthographic or isometric camera modes, or when high-fidelity multi-scattering is required without significant performance budget [S1].

## Background
Ray-marched volumetric fog is based on the principles of volume rendering and participating media. The technique was popularized in real-time graphics by implementations in games like *Horizon Zero Dawn*, *Death Stranding*, and *Returnal* [S3, unofficial]. The specific forward ray-marching implementation described here follows the approach outlined in the paper "Real-time Volumetric Lighting in Participating Media" by Toth and Umenhofer [S3, unofficial]. It was implemented as a self-study project to achieve cinematic looks in games [S3, unofficial].

## Sources
[S1] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
[S2] DF3 Viewer Oosawa, https://qcganime.web.fc2.com/OOSAWA/MANUAL/FilterE.html, fetched 2026-10-29
[S3] Lon van Ettinger | Ray-marching full screen volumetric fog, https://lonvanettinger.com/portfolio-pages/fog-ray-march-article-1, fetched 2026-10-30 (unofficial)
