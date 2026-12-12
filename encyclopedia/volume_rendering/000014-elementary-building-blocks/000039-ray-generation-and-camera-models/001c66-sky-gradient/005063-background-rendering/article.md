# Background Rendering

Also called: Software Sky Rendering

## Overview
Background Rendering composites a distant environment (sky, sun, clouds) onto the accumulated color of rays that have transmitted through the foreground volumetric scene [S4, S5, unofficial]. It solves the problem of rendering infinite or distant backgrounds within a finite-volume rendering framework by representing the background as a 3D spherical grid sampled along concentric spheres [S4, S5, unofficial]. Unlike [Sky Gradient](1262-sky-gradient.md), which uses simple linear interpolation of zenith/horizon colors, this method supports complex 3D textures (equirectangular projections) and procedural effects like sun glow and volumetric light shafts [S3, S5, unofficial]. It differs from [SkyboxRendering](2619-skyboxrendering.md) by using a volumetric density field on concentric shells rather than a single geometric primitive, allowing for soft transitions and occlusion by foreground volume [S4, S5, unofficial].

## How it works
**Inputs:**
*   Ray origin $O$ and direction $D$ (normalized).
*   Background grid parameters: resolution $R$ (equirectangular width/height), number of depth layers $N_{layers}$ [S4, S5, unofficial].
*   Sampling parameters: step size $s$, stop threshold $T_{stop}$, background brightness $B_{bg}$ [S4, S5, unofficial].
*   Pre-computed log-transmittance $L_{trans}$ from the foreground volume pass [S4, S5, unofficial].
*   Background data texture $Tex$ containing density $\sigma$ and color $C$ (typically 4 channels: RGB + $\sigma$) [S4, S5, unofficial].
*   World-space step size $w_{step}$ (distance between concentric spheres along the ray) [S4, S5, unofficial].

**Outputs:**
*   Background color $C_{bg}$ and final composited color $C_{final}$ [S4, S5, unofficial].

**Data Structures:**
*   `Grid`: Contains `background_reso` (integer), `background_nlayers` (integer), and `background_data` (3D texture/tensor of shape $2 \cdot R \times R \times N_{layers}$) [S4, S5, unofficial]. The horizontal dimension is $2 \cdot R$ to support equirectangular wrapping [S5, unofficial].
*   `RaySpec`: Contains `origin`, `dir`, and `world_step` (distance between samples) [S4, S5, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Calculate the distance from the ray origin to the scene origin: $d_{origin} = \|O\|$ [S2, S5, unofficial].
    *   Set the minimum sampling radius (inner radius): $r_{min} = \max(d_{origin} + \epsilon, 1.0)$, where $\epsilon = 10^{-3}$ [S2, S5, unofficial].
    *   Calculate the number of sampling steps: $N_{steps} = \lfloor N_{layers} / s \rfloor + 2$ [S4, S5, unofficial].
    *   Initialize inverse radius tracking: $invr_{last} = 1.0 / r_{min}$ [S5, unofficial].
    *   Initialize output color accumulator $C_{out} = (0, 0, 0)$ [S4, S5, unofficial].

2.  **Early Termination Check:**
    *   If $e^{L_{trans}} < T_{stop}$ (i.e., the ray is already fully occluded by the foreground volume), return $C_{final} = C_{out} + e^{L_{trans}} \cdot B_{bg}$ [S2, S4, S5, unofficial].

3.  **Sampling Loop:**
    *   Iterate $i$ from $0$ to $N_{steps} - 1$:
        a.  **Calculate Radius:** Compute the sampling radius for this step using inverse radius spacing to maintain constant angular resolution:
            $$r_i = \frac{N_{steps}}{N_{steps} - i - 0.5}$$ [S2, S4, S5, unofficial].
        b.  **Intersection Check:** If $r_i < r_{min}$, continue to next iteration [S2, S4, S5, unofficial].
        c.  **Ray-Sphere Intersection:** Intersect the ray with the sphere of radius $r_i$. Let $t$ be the intersection distance along the ray direction [S4, S5, unofficial].
        d.  **Sample Position:** Calculate the 3D position on the sphere:
            $$P = O + t \cdot D$$ [S4, S5, unofficial].
        e.  **Normalize and Convert Coordinates:**
            *   Compute the norm of $P$: $norm = \|P\|$.
            *   Compute the inverse radius at this point: $invr_{mid} = 1.0 / norm$ [S4, S5, unofficial]. *(Note: Source [S5, unofficial] refers to this variable as the norm, but the attenuation formula and variable name `invr` confirm it represents the inverse radius.)*
            *   Normalize $P$: $\hat{P} = P / norm$.
            *   Convert $\hat{P}$ to equirectangular texture coordinates $(u, v)$ [S2, S4, S5, unofficial].
            *   Compute the depth layer index $z$:
                $$z = \text{clamp}\left( (1.0 - invr_{mid}) \cdot N_{layers} - 0.5, 0, N_{layers} - 1 \right)$$ [S2, S4, S5, unofficial].
        f.  **Trilinear Sampling:**
            *   Determine integer lattice indices $l$ and fractional offsets $f$ from $(u, v, z)$ [S2, S4, S5, unofficial].
            *   Clamp $l$ to valid bounds: $l_x \in [0, 2R-1]$, $l_y \in [0, R-1]$, $l_z \in [0, N_{layers}-2]$ [S2, S4, S5, unofficial].
            *   Sample density $\sigma$ and color $C_{rgb}$ from $Tex$ using trilinear interpolation at $(l, f)$ [S2, S4, S5, unofficial].
        g.  **Attenuation and Weight:**
            *   If $\sigma > 0$:
                *   Calculate optical depth for the step:
                    $$pcnt = (invr_{last} - invr_{mid}) \cdot w_{step} \cdot \sigma$$ [S4, S5, unofficial].
                *   Calculate contribution weight:
                    $$weight = e^{L_{trans}} \cdot (1 - e^{-pcnt})$$ [S4, S5, unofficial].
                *   Update log-transmittance for subsequent steps:
                    $$L_{trans} \leftarrow L_{trans} - pcnt$$ [S4, S5, unofficial].
                *   Update inverse radius tracking: $invr_{last} = invr_{mid}$ [S4, S5, unofficial].
            *   Else:
                *   $weight = 0$.
                *   $invr_{last} = invr_{mid}$ [S5, unofficial].
        h.  **Color Accumulation:**
            *   For each color channel $c \in \{R, G, B\}$:
                *   Apply bias and clamp: $C_{sample} = \max(C_{rgb}[c] \cdot C_0 + 0.5, 0.0)$, where $C_0$ is the SH DC factor (typically $1.0$) [S2, S4, S5, unofficial].
                *   Accumulate: $C_{out}[c] += weight \cdot C_{sample}$ [S2, S4, S5, unofficial].
        i.  **Early Break:**
            *   If $e^{L_{trans}} < T_{stop}$, break loop [S2, S4, S5, unofficial].

4.  **Final Composition:**
    *   Add the background brightness term scaled by the final transmittance:
        $$C_{final} = C_{out} + e^{L_{trans}} \cdot B_{bg}$$ [S2, S4, S5, unofficial].
    *   Composite with foreground color $C_{fg}$ (if applicable):
        $$C_{result} = C_{fg} + C_{bg\_transmittance} \cdot C_{final}$$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_background_forward(ray_origin, ray_dir, log_transmit, grid, opt, world_step=1.0):
    """
    Renders the background color for a single ray using concentric sphere sampling.
    
    Args:
        ray_origin: (3,) float array, ray origin.
        ray_dir: (3,) float array, normalized ray direction.
        log_transmit: float, pre-computed log-transmittance from foreground volume.
        grid: Object containing background_reso, background_nlayers, background_data.
        opt: Object containing step_size, stop_thresh, background_brightness.
        world_step: float, world-space distance between concentric spheres along the ray.
        
    Returns:
        out_color: (3,) float array, final background color.
    """
    # 1. Initialization
    dist_to_origin = math.sqrt(ray_origin[0]**2 + ray_origin[1]**2 + ray_origin[2]**2)
    inner_radius = max(dist_to_origin + 1e-3, 1.0)
    
    n_steps = int(grid.background_nlayers / opt.step_size) + 2
    invr_last = 1.0 / inner_radius
    
    out_color = [0.0, 0.0, 0.0]
    C0 = 1.0  # SH DC factor
    
    # 2. Early Termination
    if math.exp(log_transmit) < opt.stop_thresh:
        return [out_color[0] + math.exp(log_transmit) * opt.background_brightness,
                out_color[1] + math.exp(log_transmit) * opt.background_brightness,
                out_color[2] + math.exp(log_transmit) * opt.background_brightness]

    # 3. Sampling Loop
    for i in range(n_steps):
        # Calculate radius r
        r = n_steps / (n_steps - i - 0.5)
        
        # Check intersection with sphere of radius r
        if r < inner_radius:
            continue
            
        # Ray-sphere intersection: ||O + tD||^2 = r^2
        # a = 1, b = 2*dot(O, D), c = dot(O, O) - r^2
        a = 1.0
        b = 2.0 * (ray_origin[0]*ray_dir[0] + ray_origin[1]*ray_dir[1] + ray_origin[2]*ray_dir[2])
        c = (ray_origin[0]**2 + ray_origin[1]**2 + ray_origin[2]**2) - r * r
        discriminant = b * b - 4 * a * c
        
        if discriminant < 0:
            continue
            
        sqrt_disc = math.sqrt(discriminant)
        t = (-b - sqrt_disc) / (2 * a)
        
        if t < 0:
            continue
            
        # Calculate position
        pos = [ray_origin[0] + t*ray_dir[0], ray_origin[1] + t*ray_dir[1], ray_origin[2] + t*ray_dir[2]]
        norm_pos = math.sqrt(pos[0]**2 + pos[1]**2 + pos[2]**2)
        invr_mid = 1.0 / norm_pos
        
        # Normalize position for texture lookup
        norm_vec = [pos[0]/norm_pos, pos[1]/norm_pos, pos[2]/norm_pos]
        
        # Convert to equirectangular coordinates
        u = (math.atan2(norm_vec[0], norm_vec[2]) / (2 * math.pi)) + 0.5
        v = math.acos(max(-1.0, min(1.0, norm_vec[1]))) / math.pi
        
        # Compute depth layer index
        z = (1.0 - invr_mid) * grid.background_nlayers - 0.5
        z = max(0.0, min(z, grid.background_nlayers - 1))
        
        # Trilinear interpolation setup
        reso = grid.background_reso
        nlayers = grid.background_nlayers
        
        ix = int(u * 2 * reso) % (2 * reso)
        iy = int(v * reso)
        iz = int(z)
        
        fx = u * 2 * reso - ix
        fy = v * reso - iy
        fz = z - iz
        
        ix_next = (ix + 1) % (2 * reso)
        iy_next = min(iy + 1, reso - 1)
        iz_next = min(iz + 1, nlayers - 2)
        
        # Sample density and color
        sigma = trilerp_bg_one(grid.background_data, ix, iy, iz, fx, fy, fz, ix_next, iy_next, iz_next, channel=3)
        
        if sigma > 0:
            pcnt = (invr_last - invr_mid) * world_step * sigma
            weight = math.exp(log_transmit) * (1.0 - math.exp(-pcnt))
            log_transmit -= pcnt
            invr_last = invr_mid
            
            for c in range(3):
                color_val = trilerp_bg_one(grid.background_data, ix, iy, iz, fx, fy, fz, ix_next, iy_next, iz_next, channel=c)
                color_val = color_val * C0 + 0.5
                color_val = max(color_val, 0.0)
                out_color[c] += weight * color_val
        else:
            invr_last = invr_mid
            
        if math.exp(log_transmit) < opt.stop_thresh:
            break
            
    # 4. Final Composition
    out_color[0] += math.exp(log_transmit) * opt.background_brightness
    out_color[1] += math.exp(log_transmit) * opt.background_brightness
    out_color[2] += math.exp(log_transmit) * opt.background_brightness
    return out_color

def trilerp_bg_one(data, ix, iy, iz, fx, fy, fz, ix_next, iy_next, iz_next, channel):
    """
    Trilinear interpolation for background data.
    data shape: [2*reso, reso, nlayers, 4]
    """
    v000 = data[ix, iy, iz, channel]
    v100 = data[ix_next, iy, iz, channel]
    v010 = data[ix, iy_next, iz, channel]
    v110 = data[ix_next, iy_next, iz, channel]
    v001 = data[ix, iy, iz_next, channel]
    v101 = data[ix_next, iy, iz_next, channel]
    v011 = data[ix, iy_next, iz_next, channel]
    v111 = data[ix_next, iy_next, iz_next, channel]
    
    v00 = v000 * (1 - fx) + v100 * fx
    v01 = v010 * (1 - fx) + v110 * fx
    v10 = v001 * (1 - fx) + v101 * fx
    v11 = v011 * (1 - fx) + v111 * fx
    
    v0 = v00 * (1 - fy) + v01 * fy
    v1 = v10 * (1 - fy) + v11 * fy
    
    return v0 * (1 - fz) + v1 * fz
```

## Subtopics

### [Background Rendering Kernel (Forward)](14913-background-rendering-kernel-forward.md)
A CUDA kernel implementation that renders the background color for rays that have transmitted through the volume. It composites the background environment onto the accumulated volume color for rays that have not been fully occluded.

### [Skybox Rendering with Procedural Shading](16291-skybox-rendering-with-procedural-shading.md)
A procedural sky rendered on a back-face culled sphere using a custom shader material, combining horizon/zenith gradients, ground reflection, tiling noise clouds, and a sun disk with glow. It differs from kernel-based forward rendering by computing the background color per-fragment via analytical functions and noise sampling rather than precomputing or accumulating contributions in a separate pass.

### [Background Color Resolution](18468-background-color-resolution.md)
Determines the final background color for rays that do not intersect any foreground geometry or volumetric scene elements. It serves as the fallback color in the compositing equation, ensuring that empty space is rendered with a consistent appearance. It differs from Background Rendering by focusing specifically on the scalar or tensor resolution of the background value itself, rather than the procedural generation of sky gradients or sun glow.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Supports complex 3D background structures (clouds, volumetric light shafts) and soft transitions. Inverse radius sampling ensures constant angular resolution, avoiding artifacts at infinity [S4, S5, unofficial].
*   **Limitations:** Requires pre-computation or training of the background volume. Numerical instability can occur for rays with very low transmittance if not handled by early termination (e.g., $L_{trans} < -25$) [S4, S5, unofficial]. The bias of 0.5 in color calculation suggests specific encoding requirements [S5, unofficial].

## Background
Background Rendering using concentric spheres and inverse radius sampling was introduced in the context of neural volume rendering and 3D Gaussian Splatting extensions, specifically in the svox2 framework [S4, unofficial] and the IPRF method [S5, unofficial]. It adapts equirectangular environment mapping to a volumetric representation for seamless integration with foreground volumes. The method addresses the limitations of simple sky gradients by allowing for occlusion and interaction with foreground geometry [S4, S5, unofficial].

## Sources
[S1] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S2] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S3] el-bakkali/manim-glsl-butterflies, https://github.com/el-bakkali/manim-glsl-butterflies, fetched 2026-10-26 (unofficial)
[S4] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
[S5] OSHMOS/IPRF, https://github.com/OSHMOS/IPRF, fetched 2026-10-27 (unofficial)
[S6] Realtime Voxel Landscape Engines - Part 5 - Quality Improvement, https://www.flipcode.com/archives/Realtime_Voxel_Landscape_Engines-Part_5_Quality_Improvement.shtml, fetched 2026-10-30 (unofficial)
