# Fixed Step Ray Marching

Also called: ComputeVolume.comp, Fixed-Step Volume Rendering, Ray Marching for Volume Integration, Ray-marching Volumetric Fog

## Overview
Fixed Step Ray Marching is a direct volume rendering technique that integrates light transport through participating media (such as fog, clouds, or smoke) by sampling a density field at uniform intervals along a camera ray [S1, unofficial][S2, unofficial]. It solves the problem of visualizing translucent, heterogeneous volumes without extracting intermediate geometry, relying on a fixed step size to balance rendering quality against computational cost [S2, unofficial]. Unlike adaptive methods that vary step size based on local density or distance-field techniques that trace to surfaces, this method uses a constant increment, making it predictable and straightforward to implement in fixed-function or compute shader pipelines [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume texture storing scalar density values [S1, unofficial], a camera ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$, a bounding box defining the volume extent, and parameters: `step_size` (default 0.15), `absorption` (default 12.0), `max_steps` (default 800), and `vol_color` (default `(1.0, 0.95, 0.88)`) [S1, unofficial].
*   **Output:** A final pixel color $(R, G, B)$ [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Volume Texture:** 3D texture storing scalar density values [S1, unofficial].
*   **Bounding Box:** Defined by minimum $\mathbf{b}_{min}$ and maximum $\mathbf{b}_{max}$ coordinates, often padded by `step_size * 2.0` to prevent sampling artifacts at boundaries [S1, unofficial].

**Algorithm Steps:**

1.  **Ray Generation and Intersection:**
    For each pixel $(x, y)$, generate the view ray in world space by transforming Normalized Device Coordinates (NDC) using the inverse projection and view matrices: $\mathbf{w}_{front} = M_{view}^{-1} M_{proj}^{-1} [x, y, -1, 1]^T$, then $\mathbf{o} = \mathbf{w}_{front}.xyz / \mathbf{w}_{front}.w$ and $\mathbf{d} = \text{normalize}(\mathbf{w}_{front}.xyz)$ [S1, unofficial][S2, unofficial]. Intersect the ray with the volume bounding box to find entry $t_{enter}$ and exit $t_{exit}$ distances; if the ray does not intersect the box, return the background color [S1, unofficial][S2, unofficial].

2.  **Initialization:**
    Initialize the ray position parameter $t = \max(t_{enter}, 0.001)$ to prevent precision errors [S1, unofficial]. Initialize accumulated color $C_{acc} = (0, 0, 0)$ and transmittance $T = 1.0$ [S1, unofficial].

3.  **Marching Loop:**
    Iterate up to `max_steps` iterations [S1, unofficial]. In each step:
    *   **Termination Check:** If $t > t_{exit}$ or $T < 0.005$, break the loop [S1, unofficial].
    *   **Position Calculation:** Compute the current sample position $\mathbf{p} = \mathbf{o} + t \mathbf{d}$ [S1, unofficial].
    *   **Sampling:** Sample the density $\rho$ from the volume texture at $\mathbf{p}$ [S1, unofficial].
    *   **Shading and Gradient:** If $\rho > 0.001$:
        *   Compute the gradient $\nabla \rho$ using central differences with step $h = \text{step\_size} \times 0.5$:
            $$ g_x = \rho(\mathbf{p} + [h, 0, 0]) - \rho(\mathbf{p} - [h, 0, 0]) $$
            $$ g_y = \rho(\mathbf{p} + [0, h, 0]) - \rho(\mathbf{p} - [0, h, 0]) $$
            $$ g_z = \rho(\mathbf{p} + [0, 0, h]) - \rho(\mathbf{p} - [0, 0, h]) $$
        *   Normalize the gradient $\mathbf{n} = \text{normalize}([g_x, g_y, g_z])$ [S1, unofficial].
        *   Compute the diffuse shading factor using the light direction $\mathbf{l}$:
            $$ \text{shade} = 0.3 + 0.7 \times \max(0.0, -\mathbf{n} \cdot \mathbf{l}) $$
            [S1, unofficial].
    *   **Integration (Beer-Lambert Law):**
        *   Calculate the optical depth for the step: $ext = \rho \times \text{absorption} \times \text{step\_size}$ [S1, unofficial].
        *   Calculate the transmittance through this step: $tr_{step} = \exp(-ext)$ [S1, unofficial].
        *   Update accumulated color:
            $$ C_{acc} += T \times (1.0 - tr_{step}) \times \text{vol\_color} \times \text{shade} $$
            [S1, unofficial].
        *   Update transmittance: $T \times= tr_{step}$ [S1, unofficial].
    *   **Step Advance:**
        $$ t \leftarrow t + \text{step\_size} $$

4.  **Final Composition:**
    Add the background contribution attenuated by the final transmittance:
    $$ C_{final} = C_{acc} + T \times C_{background} $$
    Clamp RGB values to $[0, 1]$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fixed_step_ray_march(ray_origin, ray_dir, volume_texture, bbox_min, bbox_max, 
                         step_size=0.15, absorption=12.0, max_steps=800, 
                         vol_color=(1.0, 0.95, 0.88), light_dir=(0.0, 1.0, 0.0)):
    # 1. Intersect ray with bounding box
    t_enter, t_exit = ray_box_intersect(ray_origin, ray_dir, bbox_min, bbox_max)
    if t_enter > t_exit:
        return background_color
    
    # 2. Initialize
    t = max(t_enter, 0.001)
    transmittance = 1.0
    acc_color = (0.0, 0.0, 0.0)
    
    # Precompute light direction normalization
    light_dir = normalize(light_dir)
    
    # 3. Marching Loop
    for _ in range(max_steps):
        if t > t_exit or transmittance < 0.005:
            break
            
        # Current position
        pos = (ray_origin[0] + ray_dir[0] * t,
               ray_origin[1] + ray_dir[1] * t,
               ray_origin[2] + ray_dir[2] * t)
        
        # Sample density
        density = sample_volume(volume_texture, pos)
        
        if density > 0.001:
            # Gradient calculation (central differences)
            h = step_size * 0.5
            p_plus_x = (pos[0] + h, pos[1], pos[2])
            p_minus_x = (pos[0] - h, pos[1], pos[2])
            p_plus_y = (pos[0], pos[1] + h, pos[2])
            p_minus_y = (pos[0], pos[1] - h, pos[2])
            p_plus_z = (pos[0], pos[1], pos[2] + h)
            p_minus_z = (pos[0], pos[1], pos[2] - h)
            
            gx = sample_volume(volume_texture, p_plus_x) - sample_volume(volume_texture, p_minus_x)
            gy = sample_volume(volume_texture, p_plus_y) - sample_volume(volume_texture, p_minus_y)
            gz = sample_volume(volume_texture, p_plus_z) - sample_volume(volume_texture, p_minus_z)
            
            # Normalize gradient for shading
            grad_len = math.sqrt(gx*gx + gy*gy + gz*gz)
            if grad_len > 0.0001:
                nx, ny, nz = gx/grad_len, gy/grad_len, gz/grad_len
            else:
                nx, ny, nz = 0.0, 0.0, 0.0
                
            # Shading
            ndotl = max(0.0, -(nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]))
            shade = 0.3 + 0.7 * ndotl
            
            # Integration
            ext = density * absorption * step_size
            tr_step = math.exp(-ext)
            
            # Accumulate color
            contribution = transmittance * (1.0 - tr_step) * shade
            acc_color = (
                acc_color[0] + contribution * vol_color[0],
                acc_color[1] + contribution * vol_color[1],
                acc_color[2] + contribution * vol_color[2]
            )
            
            # Update transmittance
            transmittance *= tr_step
            
        t += step_size
        
    # 4. Final Composition
    final_color = (
        acc_color[0] + transmittance * background_color[0],
        acc_color[1] + transmittance * background_color[1],
        acc_color[2] + transmittance * background_color[2]
    )
    
    return (max(0.0, min(1.0, final_color[0])),
            max(0.0, min(1.0, final_color[1])),
            max(0.0, min(1.0, final_color[2])))

# Helper: Standard slab method for AABB intersection
def ray_box_intersect(origin, direction, bmin, bmax):
    tmin = (bmin[0] - origin[0]) / direction[0] if direction[0] != 0 else float('-inf')
    tmax = (bmax[0] - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
    if tmin > tmax: tmin, tmax = tmax, tmin
    
    tymin = (bmin[1] - origin[1]) / direction[1] if direction[1] != 0 else float('-inf')
    tymax = (bmax[1] - origin[1]) / direction[1] if direction[1] != 0 else float('inf')
    if tymin > tymax: tymin, tymax = tymax, tymin
    
    if (tmin > tymax) or (tymin > tmax): return (float('inf'), float('-inf'))
    if tymin > tmin: tmin = tymin
    if tymax < tmax: tmax = tymax
    
    tzmin = (bmin[2] - origin[2]) / direction[2] if direction[2] != 0 else float('-inf')
    tzmax = (bmax[2] - origin[2]) / direction[2] if direction[2] != 0 else float('inf')
    if tzmin > tzmax: tzmin, tzmax = tzmax, tzmin
    
    if (tmin > tzmax) or (tzmin > tmax): return (float('inf'), float('-inf'))
    if tzmin > tmin: tmin = tzmin
    if tzmax < tmax: tmax = tzmax
    
    return (tmin, tmax)

# Helper: Standard 3D texture lookup (nearest-neighbor or trilinear)
def sample_volume(texture, pos):
    # Implementation depends on texture format; returns scalar density at pos
    return texture.lookup(pos)

# Helper: Vector normalization
def normalize(v):
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if length == 0: return (0.0, 0.0, 0.0)
    return (v[0]/length, v[1]/length, v[2]/length)

# Constant: Background color
background_color = (0.0, 0.0, 0.0)
```

## Subtopics

### [Ray Marching Volume Rendering with Henyey-Greenstein Scattering](2545-ray-marching-volume-rendering-with-henyey-greenstein-scatter.md)
Extends fixed-step marching by incorporating the Henyey-Greenstein phase function to model anisotropic scattering, allowing for forward or backward scattering effects in participating media.

### [Ray Evaluation Stepping DVR](3461-ray-evaluation-stepping-dvr.md)
A variant that supports both world-space and object-space indexing, allowing precise control over sampling density relative to voxel size or total ray length, while using fixed steps.

### [Volumetric Raycasting](3462-volumetric-raycasting.md)
The broader category of direct volume rendering using ray marching; fixed-step is a specific implementation of this where step size is constant rather than adaptive.

### [Volumetric Light Shafts (URP Raymarching)](3873-volumetric-light-shafts-urp-raymarching.md)
A real-time post-processing technique using fixed-step raymarching through shadow maps to approximate light shafts, limited to single light sources.

### [Ray Marching Volume Rendering (GLSL)](5184-ray-marching-volume-rendering-glsl.md)
A standard GLSL implementation of fixed-step ray marching through 3D volume textures, often used for fog and clouds on PC hardware.

### [Ray Marching with Depth Testing](18412-ray-marching-with-depth-testing.md)
Enhances fixed-step marching by integrating depth buffer comparisons to correctly occlude volume samples behind opaque geometry.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Performance is heavily dependent on `step_size` and volume density [S1, unofficial]. Typical default `step_size` is 0.15, with `max_steps` around 800 [S1, unofficial].
*   **Strengths:** Simple to implement; predictable performance; no need for complex acceleration structures like BVHs or KD-trees for the volume itself (though bounding box culling is used) [S1, unofficial][S2, unofficial].
*   **Limitations:** Fixed step size can lead to aliasing or visual artifacts if the step is too large relative to density variations [S1, unofficial]. It assumes homogeneous media between steps, which can cause inaccuracies in highly heterogeneous volumes unless steps are very small [S4, unofficial]. It does not handle multiple scattering efficiently without additional passes [S4, unofficial].

## Background
Fixed Step Ray Marching is implemented in various open-source projects and commercial engines, such as the Lyr.jl library [S1, unofficial], the LiV-renderer [S2, unofficial], and CRYENGINE's Volumetric Fog system [S3]. The method relies on the Beer-Lambert law for light attenuation and front-to-back compositing for color accumulation [S1, unofficial][S4, unofficial].

## Sources
[S1] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] aryaman-gupta/LiV-renderer, https://github.com/aryaman-gupta/LiV-renderer, fetched 2026-10-27 (unofficial)
[S3] CRYENGINE | Documentation - Volumetric Fog, https://www.cryengine.com/docs/static/engines/cryengine-3/categories/1114113/pages/21268322, fetched 2026-10-29
[S4] Volume Rendering (Path Tracing & Real-Time), https://computergraphics.stackexchange.com/questions/4412, fetched 2026-10-30 (unofficial)
