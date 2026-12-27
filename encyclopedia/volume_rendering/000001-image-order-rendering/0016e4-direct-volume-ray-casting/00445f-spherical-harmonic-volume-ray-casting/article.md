# Spherical Harmonic Volume Ray Casting

Also called: GPU-based volume ray-caster with SH coefficients, SH Volume Ray Casting with Hybrid CPU/GPU Projection, SH-based interactive volume rendering, Spherical Harmonic (SH) Volume Ray Casting with Hybrid CPU/GPU Projection

## Overview
Spherical Harmonic Volume Ray Casting is a technique for interactive volume rendering that approximates complex light-material interactions (such as subsurface scattering and color bleeding) by pre-computing Spherical Harmonic (SH) coefficients for material and light functions on the CPU, storing them in 3D volumes, and evaluating the rendering integral via Monte-Carlo ray marching in a GPU fragment shader [S1]. It sets itself apart from standard direct volume ray casting by replacing expensive per-sample shading integrals with a pre-convolved SH representation, allowing for real-time performance at the cost of low-frequency approximation [S1].

## How it works
The method operates in two distinct phases: an offline (or pre-computation) phase on the CPU to generate SH coefficient volumes, and an online rendering phase on the GPU using fragment shaders [S1].

### Inputs and Outputs
**Inputs:**
*   Scalar volume data $V(\mathbf{x})$ [S1].
*   Transfer function $T(V) \rightarrow (\mathbf{c}, \alpha)$ mapping scalar values to color and opacity [S1].
*   Material function $M(\mathbf{x}, \omega_i, \omega_o)$ and incoming light $L_i(\mathbf{x}, \omega_i)$ [S1].
*   Camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$) [G].

**Outputs:**
*   Final image color $\mathbf{C}_{out}$ and accumulated opacity $\alpha_{out}$ [S1].
*   3D coefficient volumes containing SH coefficients for the modulated material/light interactions [S1].

### Data Structures and Layouts

**1. BRDF Coefficient Texture (CPU-side)**
A partitioned 2D texture used to store SH coefficients for the material function $M$ and incoming light $L_i$ [S1].
*   **Dimensions:** 3 columns, 4 quadrants per column. Each quadrant is $N \times N$ texels, where $N$ is the number of random samples [S1].
*   **Coordinate System:**
    *   X-axis of each quadrant: $\vartheta$ of outgoing direction $\omega_o$, ranging from $0$ to $\pi$ [S1].
    *   Y-axis of each quadrant: $\phi$ of outgoing direction $\omega_o$, ranging from $0$ to $2\pi$ [S1].
*   **Content Layout (for Band Limit $L=3$, 16 coefficients):**
    *   **Lower-Left Quadrant:** First 4 coefficients (Bands 0 and 1) [S1].
    *   **Lower-Right Quadrant:** Next 4 coefficients (First 4 of Band 2) [S1].
    *   **Upper-Left Quadrant:** Next 4 coefficients (One of Band 2, three of Band 3) [S1].
    *   **Upper-Right Quadrant:** Final 4 coefficients (Remaining 4 of Band 3) [S1].
*   **Purpose:** Allows the GPU to look up the necessary SH coefficients for any outgoing direction $\omega_o$ [S1].

**2. SH Coefficient Volumes (GPU-side)**
3D textures storing the pre-computed SH coefficients for the volume [S1].
*   **Standard Layout:** 16 coefficients per color channel (for $L=3$). Rendered into 4 slices with 4 channels simultaneously using Multiple Render Targets (MRTs) [S1].
*   **Optimized Chromaticity/Luminance Layout:** To reduce memory and MRT usage, chromaticity uses a 2-band projection (4 coefficients) and luminance uses a 4-band projection [S1].
    *   Total coefficients: $3 \times 4 = 12$ (3 color channels $\times$ 4 coefficients for chroma/luma split logic described as 3 sets of 4, totaling 12 coefficients handled by three FBO-attached textures) [S1].
    *   This fits within the 8 MRT limit (using 7 targets) [S1].

**3. Random Sample Textures (GPU-side)**
*   **Sample Directions:** Normalized Cartesian vectors generated on the CPU, uploaded as a 2D texture [S1].
*   **Basis Values:** Values of spherical harmonic basis functions $Y_{lm}(\vartheta, \phi)$ for each sample direction, uploaded as a second 2D texture [S1].

### Algorithm Steps

#### Phase 1: Pre-computation (CPU)
1.  **Generate Random Samples:** Create $N$ random normalized Cartesian vectors on the CPU for Monte-Carlo integration [S1].
2.  **Compute Basis Values:** Calculate $Y_{lm}(\vartheta, \phi)$ for each sample direction [S1].
3.  **Compute SH Coefficients:** Project the material function $M$ and light $L_i$ onto the SH basis [S1].
    *   The physical triple product integral is approximated by two successive double products to simplify computation: first integrating over Material $M$ and Incoming Light $L_i$ to get local material effects, then modulating by Environmental Illumination $L_{mi}$ [S1].
    *   Store the resulting coefficients in the partitioned 2D BRDF texture [S1].
4.  **Generate Coefficient Volumes:** Use GPU framebuffer objects (FBOs) and MRTs to ray march slice-by-slice into 3D coefficient textures, distributing the $(L+1)^2$ SH coefficients for each voxel to the attached render targets [S1].

#### Phase 2: Rendering (GPU Fragment Shader)
For each pixel, cast a ray $r(t) = \mathbf{o} + t\mathbf{d}$ intersecting the volume bounding box $[0,1]^3$ [G].

1.  **Initialization:** Initialize accumulated color $\mathbf{C}_{acc} = (0,0,0)$ and opacity $\alpha_{acc} = 0$ [G].
2.  **Ray Marching Loop:** While $t < t_{far}$ and $\alpha_{acc} < 0.95$ (early termination threshold) [S1]:
    a.  **Sample Volume:** Retrieve scalar value $V(\mathbf{p})$ at current ray position $\mathbf{p} = r(t)$ using trilinear interpolation [G].
    b.  **Check Boundaries:** If any coordinate of $\mathbf{p}$ in volume space $[0,1]^3$ reaches $0$ or $1$, terminate ray [S1].
    c.  **Classification:** Map $V(\mathbf{p})$ to color $\mathbf{c}$ and opacity $\alpha$ using the transfer function [G].
    d.  **SH Evaluation:**
        i.  Retrieve the SH coefficients for the current voxel from the 3D coefficient volume [S1].
        ii. Retrieve the pre-computed $Y_{lm}$ values for the current viewing direction from the 2D texture [S1].
        iii. Evaluate the SH function using the coefficients and $Y_{lm}$ values to obtain the sample color contribution [S1].
    e.  **Compositing:** Update $\mathbf{C}_{acc}$ and $\alpha_{acc}$ using the front-to-back equation [G]:
        $$ \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c} \cdot \alpha $$
        $$ \alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha $$
    f.  **Advance:** Increase $t$ by the ray step size $\Delta t$ [S1].
3.  **Output:** Write $\mathbf{C}_{acc}$ and $\alpha_{acc}$ to the framebuffer [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raycast_sh_volume(ray_origin, ray_direction, volume_texture, coefficient_volume, y_lm_tex, transfer_func, step_size):
    # Ray-AABB intersection for [0,1]^3 box
    t_min, t_max = intersect_aabb(ray_origin, ray_direction, [0,0,0], [1,1,1])
    if t_max < 0 or t_min > t_max:
        return [0.0, 0.0, 0.0], 0.0
    
    t = t_min
    c_acc = [0.0, 0.0, 0.0]
    a_acc = 0.0
    
    while t < t_max:
        p = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
        
        # Boundary check in volume space [0,1]^3
        if p[0] < 0.0 or p[0] > 1.0 or p[1] < 0.0 or p[1] > 1.0 or p[2] < 0.0 or p[2] > 1.0:
            break
            
        v_val = sample_volume(volume_texture, p)
        c_sample, alpha = transfer_func(v_val)
        
        # Retrieve SH coefficients per channel
        sh_r = sample_3d_texture(coefficient_volume, p, channel=0)
        sh_g = sample_3d_texture(coefficient_volume, p, channel=1)
        sh_b = sample_3d_texture(coefficient_volume, p, channel=2)
        
        # Retrieve Y_lm values for viewing direction
        y_vals = sample_2d_texture(y_lm_tex, ray_direction)
        
        # Evaluate SH function per channel
        color_r = sum(sh_r[i] * y_vals[i] for i in range(len(sh_r)))
        color_g = sum(sh_g[i] * y_vals[i] for i in range(len(sh_g)))
        color_b = sum(sh_b[i] * y_vals[i] for i in range(len(sh_b)))
        color_contrib = [color_r, color_g, color_b]
        
        # Front-to-back compositing
        for i in range(3):
            c_acc[i] = c_acc[i] + (1.0 - a_acc) * color_contrib[i] * alpha
        a_acc = a_acc + (1.0 - a_acc) * alpha
        
        if a_acc >= 0.95:
            break
        t += step_size
        
    return c_acc, a_acc

def intersect_aabb(origin, direction, min_b, max_b):
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        inv_d = 1.0 / direction[i] if direction[i] != 0.0 else float('inf')
        t1 = (min_b[i] - origin[i]) * inv_d
        t2 = (max_b[i] - origin[i]) * inv_d
        t_min = max(t_min, min(t1, t2))
        t_max = min(t_max, max(t1, t2))
    return t_min, t_max

def sample_volume(tex, p):
    # Trilinear interpolation of scalar volume
    return tex.interpolate(p)

def sample_3d_texture(tex, p, channel):
    # Trilinear interpolation of 3D coefficient texture for specific channel
    return tex[channel].interpolate(p)

def sample_2d_texture(tex, direction):
    # Bilinear interpolation of 2D Y_lm texture using spherical coordinates of direction
    theta = math.acos(direction[2] / math.sqrt(sum(d*d for d in direction)))
    phi = math.atan2(direction[1], direction[0])
    return tex.interpolate([theta, phi])

def transfer_func(scalar):
    # Piecewise transfer function mapping scalar to color and opacity
    return [0.5, 0.5, 0.5], 0.1
```

### Parameters and Edge Cases
*   **Ray Opacity Threshold:** 95% for early ray termination [S1].
*   **Boundary Condition:** Ray terminates if any position coordinate reaches 0 or 1 in volume space $[0,1]^3$ [S1].
*   **SH Band Limit ($L$):** Typically 3, yielding 16 coefficients per color channel [S1].
*   **Coefficient Downsampling:** Coefficient volumes are downsampled to ~33% of the original size to optimize performance, assuming low-frequency radiance transfer [S1].
*   **Ray Step Size:** Can be increased to speed up computation [S1].
*   **Pitfalls:**
    *   **GLSL Random Numbers:** GLSL random number generation was not implemented in the target driver at the time of the source, necessitating CPU-side generation [S1].
    *   **MRT Limit:** Limited to 8 simultaneous output targets, constraining the max coefficients written per fragment (hence the choice of $L=3$ or chromaticity/luminance split) [S1].
    *   **Gibbs Ringing:** SH approximation restricts representation to low-frequency functions. Materials with sharp specular highlights may cause Gibbs ringing artifacts [S1].

## Operating characteristics
*   **Time Complexity:** The pre-computation phase is expensive, scaling with the number of voxels and the complexity of the material/light integration [S1]. Rendering is interactive for simple effects (shadows only) but degrades with scattering and color bleeding [S1].
*   **Memory Complexity:** Requires storing 3D coefficient volumes [S1]. Downsampling to 33% size mitigates this [S1].
*   **Measured Performance:**
    *   Hardware: Intel Core2 Quad Q9450 (2.66 GHz), 4GB RAM, nVidia GeForce 9800 GTX (512MB RAM) [S1].
    *   Resolution: 400x400 window [S1].
    *   **128^3 voxels:** Shadows only: 0.9s projection / 24 fps. +Scattering: 21.3s / 17 fps. +Bleeding: 58.9s / 13 fps [S1].
    *   **256^2x128 voxels:** Shadows only: 2.6s / 20 fps. +Scattering: 70.2s / 14 fps. +Bleeding: 180s / 5 fps [S1].
    *   **256^3 voxels:** Shadows only: 3.4s / 6 fps. +Scattering: 149s / 3 fps. +Bleeding: 388s / 1 fps [S1].
*   **Strengths:** Enables interactive frame rates for complex lighting effects (shadows, scattering, color bleeding) that would otherwise be too slow for real-time ray casting [S1].
*   **Limitations:** Restricted to low-frequency functions; unsuitable for materials with sharp specular highlights due to Gibbs ringing. Performance degrades significantly with color bleeding [S1].

## Background
*   **Origin:** The method was introduced by F. Lindemann and T. Ropinski in the paper "Advanced Light Material Interaction for Direct Volume Rendering" (2010) [S1].
*   **History:** It was implemented in the Voreen volume rendering engine [S1].
*   **Usage:** Applied in medical imaging and computational fluid dynamics, where predefined transfer functions are common [S1].

## Sources
[S1] Advanced Light Material Interaction for Direct Volume Rendering, https://doi.org/10.2312/vg/vg10/101-108, fetched 2026-10-26
