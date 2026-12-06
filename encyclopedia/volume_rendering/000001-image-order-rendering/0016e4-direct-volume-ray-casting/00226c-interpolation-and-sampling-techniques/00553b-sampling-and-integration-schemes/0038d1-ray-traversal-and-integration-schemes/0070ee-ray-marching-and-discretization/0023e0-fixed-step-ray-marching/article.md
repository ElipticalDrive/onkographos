# Fixed Step Ray Marching

Also called: ComputeVolume.comp, Fixed-Step Volume Rendering, Ray Marching for Volume Integration, Ray-marching Volumetric Fog

## Overview
Fixed Step Ray Marching is a direct volume rendering technique that integrates the volume rendering integral by sampling a 3D density field at uniform intervals along a ray segment defined by its intersection with a bounding box [S1, S2, S4, unofficial]. It solves the problem of visualizing translucent, heterogeneous participating media (such as fog, clouds, or smoke) without extracting intermediate geometry, relying on fixed-step traversal rather than adaptive traversal or sparse voxel structures [S1, S2, S4, unofficial]. It distinguishes itself from its siblings by using a constant step size $\Delta s$ (or a fixed number of steps per voxel) for all samples, which simplifies implementation and allows for efficient parallelization in fragment shaders, though it may require more samples than adaptive methods to resolve fine details [S1, S2, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume texture (density field), a camera ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$, a bounding box (BBox) defining the volume extent, and rendering parameters (step size, max steps, absorption coefficient, volume color, light direction) [S1, unofficial].
*   **Output:** A final pixel color $(C_r, C_g, C_b)$ and optionally opacity/transmittance [S1, S2, unofficial].

**Data Structures:**
*   **Volume Texture:** A 3D texture (e.g., `sampler3D` in GLSL) storing density values. Access is performed via normalized or world-space coordinates depending on implementation [S1, S2, unofficial].
*   **Bounding Box:** Defined by minimum $\mathbf{b}_{min}$ and maximum $\mathbf{b}_{max}$ corners. Padding is often added to the BBox to account for the step size [S1, unofficial].
*   **Ray Parameters:**
    *   $t_{enter}, t_{exit}$: Distances along the ray where it enters and exits the BBox.
    *   $\Delta s$: Step size (distance between samples).
    *   $N$: Number of steps.

**Numbered Steps:**

1.  **Ray Generation:** For each pixel $(x, y)$, compute the ray origin $\mathbf{o}$ and direction $\mathbf{d}$ in world space. This is typically done by transforming NDC coordinates using the inverse projection and view matrices [S2, unofficial].
2.  **Bounding Box Intersection:** Compute the intersection of the ray with the volume BBox. Calculate $t_{enter}$ and $t_{exit}$ [S1, S2, unofficial]. If the ray does not intersect the BBox ($t_{enter} > t_{exit}$ or no intersection), return the background color [S1, S2, unofficial].
3.  **Step Calculation:** Determine the number of steps $N$ and step size $\Delta s$.
    *   If a fixed step size is specified, $\Delta s$ is constant [S2, unofficial].
    *   If a fixed number of steps per voxel is used, calculate $\Delta s$ based on the voxel size $n_w$ and steps per voxel $s_{pv}$: $\Delta s = \frac{2 n_w}{s_{pv}}$ [S2, unofficial].
    *   Calculate $N = \lfloor \frac{t_{exit} - t_{enter}}{\Delta s} \rfloor + 1$ [S2, unofficial].
    *   *Note:* Some implementations calculate $N$ using logarithmic formulas for exponential absorption, but the standard fixed-step approach uses linear division [S2, unofficial].
4.  **Initialization:**
    *   Set current position parameter $t = \max(t_{enter}, 0.001)$ [S1, unofficial].
    *   Initialize accumulated color $C_{acc} = (0, 0, 0)$ [S1, unofficial].
    *   Initialize transmittance $T = 1.0$ [S1, unofficial].
5.  **Marching Loop:** Iterate $i$ from $0$ to $N-1$ (or up to `max_steps`):
    *   **Termination Check:** If $T < 0.005$ or $t > t_{exit}$, break the loop [S1, unofficial].
    *   **Position Calculation:** Compute the 3D position $\mathbf{p} = \mathbf{o} + t \cdot \mathbf{d}$ [S1, unofficial].
    *   **Sampling:** Sample the density $\rho$ from the volume texture at $\mathbf{p}$ [S1, S2, unofficial].
    *   **Shading (Optional):** If shading is enabled, compute the gradient $\nabla \rho$ at $\mathbf{p}$ using central differences with offset $h = \Delta s / 2$ [S1, unofficial].
        *   $g_x = \rho(\mathbf{p} + h\mathbf{x}) - \rho(\mathbf{p} - h\mathbf{x})$ [S1, unofficial]
        *   $g_y = \rho(\mathbf{p} + h\mathbf{y}) - \rho(\mathbf{p} - h\mathbf{y})$ [S1, unofficial]
        *   $g_z = \rho(\mathbf{p} + h\mathbf{z}) - \rho(\mathbf{p} - h\mathbf{z})$ [S1, unofficial]
        *   Normalize gradient $\mathbf{n} = \frac{\nabla \rho}{\|\nabla \rho\|}$ [S1, unofficial].
        *   Compute diffuse shading factor $S = 0.3 + 0.7 \max(0, -\mathbf{n} \cdot \mathbf{l})$, where $\mathbf{l}$ is the normalized light direction [S1, unofficial].
    *   **Extinction Calculation:** Compute the optical depth for the step.
        *   $ext = \rho \cdot \sigma_a \cdot \Delta s$, where $\sigma_a$ is the absorption coefficient [S1, unofficial].
        *   $T_{step} = \exp(-ext)$ [S1, unofficial].
    *   **Color Accumulation:**
        *   If shading is used, the volume color contribution is $C_{vol} \cdot S$, where $C_{vol}$ is the predefined volume color (e.g., $(1.0, 0.95, 0.88)$) [S1, unofficial].
        *   $C_{acc} += T \cdot (1 - T_{step}) \cdot C_{vol} \cdot S$ [S1, unofficial].
    *   **Transmittance Update:**
        *   $T *= T_{step}$ [S1, unofficial].
    *   **Step Increment:**
        *   $t += \Delta s$ [S1, S2, unofficial].
6.  **Final Composition:**
    *   Add the background contribution: $C_{final} = C_{acc} + T \cdot C_{bg}$, where $C_{bg}$ is the background color [S1, unofficial].
    *   Clamp RGB values to $[0, 1]$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fixed_step_ray_marching(ray_origin, ray_direction, bbox_min, bbox_max, 
                            volume_texture, step_size, absorption_coeff, 
                            volume_color, light_dir, background_color, 
                            max_steps=800, transmittance_threshold=0.005):
    """
    Renders a volume using fixed step ray marching.
    
    Args:
        ray_origin: vec3, camera ray origin in world space.
        ray_direction: vec3, camera ray direction in world space (normalized).
        bbox_min: vec3, minimum corner of the volume bounding box.
        bbox_max: vec3, maximum corner of the volume bounding box.
        volume_texture: function, samples density at a 3D coordinate.
        step_size: float, distance between samples.
        absorption_coeff: float, absorption coefficient multiplier (sigma_a).
        volume_color: vec3, color of the volume medium.
        light_dir: vec3, normalized light direction.
        background_color: vec3, color of the background.
        max_steps: int, maximum number of steps to prevent infinite loops.
        transmittance_threshold: float, early termination threshold.
        
    Returns:
        vec3, final pixel color.
    """
    
    # 1. Bounding Box Intersection (Slab method)
    t1 = (bbox_min - ray_origin) / ray_direction
    t2 = (bbox_max - ray_origin) / ray_direction
    
    t_enter = max(min(t1.x, t2.x), min(t1.y, t2.y), min(t1.z, t2.z))
    t_exit = min(max(t1.x, t2.x), max(t1.y, t2.y), max(t1.z, t2.z))
    
    if t_enter > t_exit:
        return background_color
        
    # Add padding to step size if necessary (implementation detail from [S1, unofficial])
    t_exit += step_size * 2.0
    t_enter = max(t_enter, 0.001) # [S1, unofficial]
    
    # 2. Initialization
    t = t_enter
    accumulated_color = vec3(0.0, 0.0, 0.0)
    transmittance = 1.0
    
    # 3. Marching Loop
    for i in range(max_steps):
        # Termination checks
        if transmittance < transmittance_threshold:
            break
        if t > t_exit:
            break
            
        # Position calculation
        position = ray_origin + t * ray_direction
        
        # Sampling
        density = volume_texture(position)
        
        # Shading (Gradient Calculation)
        # Using central differences with h = step_size * 0.5
        h = step_size * 0.5
        gx = volume_texture(position + vec3(h, 0.0, 0.0)) - volume_texture(position - vec3(h, 0.0, 0.0))
        gy = volume_texture(position + vec3(0.0, h, 0.0)) - volume_texture(position - vec3(0.0, h, 0.0))
        gz = volume_texture(position + vec3(0.0, 0.0, h)) - volume_texture(position - vec3(0.0, 0.0, h))
        
        gradient = vec3(gx, gy, gz)
        gradient_length = length(gradient)
        
        if gradient_length > 0.0001:
            normal = gradient / gradient_length
            # Compute diffuse shading factor
            # Note: Light direction is often assumed to be in world space
            ndotl = max(0.0, dot(-normal, light_dir))
            shade = 0.3 + 0.7 * ndotl
        else:
            shade = 1.0
            
        # Extinction and Transmittance Step
        # ext = density * absorption_coeff * step_size
        ext = density * absorption_coeff * step_size
        transmittance_step = exp(-ext)
        
        # Color Accumulation
        # Contribution = Transmittance * (1 - Transmittance_Step) * Volume_Color * Shade
        contribution = transmittance * (1.0 - transmittance_step) * volume_color * shade
        accumulated_color += contribution
        
        # Update Transmittance
        transmittance *= transmittance_step
        
        # Increment t
        t += step_size
        
    # 4. Final Composition
    final_color = accumulated_color + transmittance * background_color
    
    # Clamp to [0, 1]
    final_color = clamp(final_color, 0.0, 1.0)
    
    return final_color
```

**Parameters with Typical Values:**
*   `step_size`: Distance between samples. Default: 0.15 [S1, unofficial].
*   `absorption`: Absorption coefficient multiplier. Default: 12.0 [S1, unofficial].
*   `max_steps`: Maximum number of steps per ray. Default: 800 [S1, unofficial].
*   `vol_color`: Volume color. Default: $(1.0, 0.95, 0.88)$ [S1, unofficial].
*   `Range`: Maximum distance of ray-marching Volumetric Fog. Default: 64 [S3].
*   `Anisotropy`: Adjusts anisotropy of participating media. 0 = isotropic, 1 = perfect forward, -1 = perfect backward [S3].
*   `In-scattering`: Factor of in-scattering [S3].
*   `Extinction`: Factor of extinction [S3].
*   `Final density clamp`: Maximum range of fog effect [S3].

**Edge Cases and Pitfalls:**
*   **Homogeneous Media Assumption:** The basic fixed-step approach assumes homogeneous media between steps. For heterogeneous media, this can lead to inaccuracies. Advanced techniques like Woodcock tracking are required for physically based integration in heterogeneous media [S4, unofficial].
*   **Precision:** Floating-point precision issues may arise when computing intersections or positions for very large or very small volumes [G].
*   **Boundaries:** Incorrect handling of ray-BBox intersection can lead to artifacts at the volume boundaries. Padding the BBox by `step_size * 2.0` can help mitigate sampling errors at the edges [S1, unofficial].

## Subtopics

### [Ray Marching Volume Rendering with Henyey-Greenstein Scattering](2545-ray-marching-volume-rendering-with-henyey-greenstein-scatter.md)
Incorporates the Henyey-Greenstein phase function for anisotropic scattering. Choose when forward/backward scattering effects are critical.

### [Ray Evaluation Stepping DVR](3461-ray-evaluation-stepping-dvr.md)
Supports configurable step sizes and early-out termination, with world/object-space indexing. Choose when precise control over sampling density relative to voxel size is needed.

### [Volumetric Raycasting](3462-volumetric-raycasting.md)
General direct volume rendering using front-to-back compositing. Choose for standard absorption/emission rendering of smoke/clouds/medical data.

### [Volumetric Light Shafts (URP Raymarching)](3873-volumetric-light-shafts-urp-raymarching.md)
Real-time post-processing for light scattering from a single directional light. Choose for efficient fog beams in URP.

### [Ray Marching Volume Rendering (GLSL)](5184-ray-marching-volume-rendering-glsl.md)
Standard GPU fragment shader implementation. Choose for efficient single-pass rendering on PC hardware.

### [Ray Marching with Depth Testing](18412-ray-marching-with-depth-testing.md)
Integrates manual depth buffer comparisons. Choose when correct occlusion between volume and solid geometry is required.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Performance depends heavily on the resolution, step size, and volume density [S1, S4, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Inefficient for sparse volumes (samples empty space), fixed step size may not adapt to local density variations, assumes homogeneous media between steps [S1, S4, unofficial].
*   **When to Use:** Real-time rendering of dense participating media (fog, clouds) where simplicity and parallelism are prioritized over optimal sampling efficiency [S1, S2, S4, unofficial].
*   **When Not to Use:** Sparse volumes (use sparse voxel structures or adaptive marching), highly heterogeneous media requiring high accuracy (use Woodcock tracking) [S4, unofficial].

## Background
Fixed Step Ray Marching is a fundamental technique in direct volume rendering, originating from the early days of ray tracing and volume visualization [S4, unofficial]. It is widely used in real-time graphics for rendering volumetric effects like fog and smoke, often implemented in fragment shaders [S1, S2, S4, unofficial]. The method is a core component of voxel-based volumetric fog systems, such as those in the CRYENGINE [S3]. It builds on the principles of the volume rendering integral, discretizing the integration path into fixed intervals [S1, S2, S4, unofficial].

## Sources
[S1] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] aryaman-gupta/LiV-renderer, https://github.com/aryaman-gupta/LiV-renderer, fetched 2026-10-27 (unofficial)
[S3] CRYENGINE | Documentation - Volumetric Fog, https://www.cryengine.com/docs/static/engines/cryengine-3/categories/1114113/pages/21268322, fetched 2026-10-29
[S4] Volume Rendering (Path Tracing & Real-Time), https://computergraphics.stackexchange.com/questions/4412, fetched 2026-10-30 (unofficial)
