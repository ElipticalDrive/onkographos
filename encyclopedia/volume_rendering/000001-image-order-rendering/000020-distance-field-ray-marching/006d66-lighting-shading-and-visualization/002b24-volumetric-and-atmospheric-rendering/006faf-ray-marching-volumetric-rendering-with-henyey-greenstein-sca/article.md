# Ray Marching Volumetric Rendering with Henyey-Greenstein Scattering

Also called: GLSL Volumetric Rendering, TouchDesigner Volumetric Rendering

## Overview
This method renders volumetric scenes by marching rays through a procedural signed distance field (SDF) and computing lighting contributions using the Henyey-Greenstein phase function for anisotropic scattering [S1, unofficial]. It differs from standard isotropic volume rendering by explicitly modeling directional scattering preference and uses a procedural fractal SDF for density generation rather than sampled voxel data [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Inputs**: Fragment coordinates, resolution, time, and constant parameters (`RAY_ITER`, `LIGHT_ITER`, `LIGHT_ATTEN`, `RAY_STEP_SIZE`, `FOWARD`, `BACKWARD`) [S1, unofficial].
*   **Outputs**: A final color value per pixel [S1, unofficial].

### Data Structures
No external data structures are used; all geometry and density are defined procedurally via a fractal SDF function, with state maintained in local variables within the shader loop [S1, unofficial].

### Parameters
*   `RAY_ITER`: Number of ray marching iterations. Typical value: 120 [S1, unofficial].
*   `LIGHT_ITER`: Number of iterations for shadow/light density accumulation. Typical value: 16 [S1, unofficial].
*   `LIGHT_ATTEN`: Light attenuation coefficient. Typical value: 64.0 [S1, unofficial].
*   `RAY_STEP_SIZE`: Step size for the main ray march. Typical value: 0.01 [S1, unofficial].
*   `FOWARD`: Forward scattering coefficient ($g$) for Henyey-Greenstein. Typical value: 0.8 [S1, unofficial].
*   `BACKWARD`: Backward scattering coefficient ($g$) for Henyey-Greenstein. Typical value: -0.2 [S1, unofficial].

### Algorithm Steps
1.  Normalize fragment coordinates to $[-1, 1]$ [S1, unofficial].
2.  Set camera position $\mathbf{o} = (0.0, 0.0, -2.0)$ and compute ray direction $\mathbf{d}$ from $\mathbf{o}$ through the pixel [S1, unofficial].
3.  Initialize accumulated color $\mathbf{C}_{\text{out}} = \mathbf{0}$ and transmittance $T = 1.0$ [S1, unofficial].
4.  Compute dynamic light position $\mathbf{l}$ using a Lissajous curve based on time [S1, unofficial].
5.  Advance ray start position: $\mathbf{p}_{\text{ray}} = \mathbf{o} + \mathbf{d}$ [S1, unofficial].
6.  Ray Marching Loop (iterate $i$ from 0 to `RAY_ITER`):
    *   Advance ray position: $\mathbf{p}_{\text{ray}} \leftarrow \mathbf{p}_{\text{ray}} + \mathbf{d} \cdot \text{RAY\_STEP\_SIZE}$ [S1, unofficial].
    *   Sample density $\rho$ at $\mathbf{p}_{\text{ray}}$ using the procedural SDF [S1, unofficial].
    *   If $\rho \le 0.0$, skip to the next iteration [S1, unofficial].
    *   Compute light direction $\mathbf{l}_{\text{dir}} = \text{normalize}(\mathbf{l} - \mathbf{p}_{\text{ray}})$ and light distance $L = \|\mathbf{l} - \mathbf{p}_{\text{ray}}\|$ [S1, unofficial].
    *   Compute light step size: $s_l = L / \text{LIGHT\_ITER}$ [S1, unofficial].
    *   Compute scattering angle cosine: $c = \text{dot}(\mathbf{d}, -\mathbf{l}_{\text{dir}})$ [S1, unofficial].
    *   Compute scattering coefficient $S$ using the mixed Henyey-Greenstein function [S1, unofficial].
    *   Initialize shadow density $\rho_{\text{shadow}} = 0.0$ and light ray position $\mathbf{p}_l = \mathbf{p}_{\text{ray}}$ [S1, unofficial].
    *   Iterate $j$ from 0 to `LIGHT_ITER`: $\rho_{\text{shadow}} \leftarrow \rho_{\text{shadow}} + \text{sampleDensity}(\mathbf{p}_l) \cdot s_l$, then $\mathbf{p}_l \leftarrow \mathbf{p}_l + \mathbf{l}_{\text{dir}} \cdot s_l$ [S1, unofficial].
    *   Compute external light contribution: $\mathbf{L}_{\text{ext}} = \mathbf{1} \cdot \exp(-\rho_{\text{shadow}} \cdot \text{LIGHT\_ATTEN}) \cdot S$ [S1, unofficial].
    *   Accumulate color: $\mathbf{C}_{\text{out}} \leftarrow \mathbf{C}_{\text{out}} + T \cdot \mathbf{L}_{\text{ext}} \cdot \rho$ [S1, unofficial].
    *   Update transmittance: $T \leftarrow T \cdot \exp(-\rho \cdot \text{RAY\_STEP\_SIZE} \cdot \text{LIGHT\_ATTEN})$ [S1, unofficial].
    *   If $T < 0.01$, break the loop early [S1, unofficial].
7.  Apply gamma correction: $\mathbf{C}_{\text{out}} \leftarrow \mathbf{C}_{\text{out}}^{(1/2.2)}$ [S1, unofficial].
8.  Output $\mathbf{C}_{\text{out}}$ [S1, unofficial].

### Formulas

**Henyey-Greenstein Phase Function**:
$$ P(\cos \theta, g) = \frac{1 - g^2}{(1 + g^2 - 2g \cos \theta)^{1.5}} $$
Where:
*   $\cos \theta$ is `sundotrd` (dot product of view ray direction and negative light direction) [S1, unofficial].
*   $g$ is the anisotropy parameter (either `FOWARD` or `BACKWARD`) [S1, unofficial].

**Mixed Scattering**:
$$ S = 0.5 \cdot P(\cos \theta, \text{FOWARD}) + 0.5 \cdot P(\cos \theta, \text{BACKWARD}) $$
This mixes forward and backward scattering equally [S1, unofficial].

**Procedural Density**:
$$ \rho(\mathbf{p}) = 10.0 \cdot \max(-\text{SDF}(\mathbf{p}), 0.0)^{1.3} $$
Where $\text{SDF}(\mathbf{p})$ is the result of the fractal function [S1, unofficial].

**Fractal SDF**:
The SDF is generated by iterating 8 times:
1.  Rotate point $\mathbf{p}$ around X-axis by $t \cdot 0.2$ and Y-axis by $t \cdot 0.1$ [S1, unofficial].
2.  Apply reflective symmetry:
    *   If $p_x + p_y < 0$, apply component swap and negate: $p_x \leftarrow -p_y, p_y \leftarrow -p_x$ [S1, unofficial].
    *   If $p_y + p_z < 0$, apply component swap and negate: $p_y \leftarrow -p_z, p_z \leftarrow -p_y$ [S1, unofficial].
    *   If $p_z + p_x < 0$, apply component swap and negate: $p_z \leftarrow -p_x, p_x \leftarrow -p_z$ [S1, unofficial].
3.  Scale and translate: $\mathbf{p} \leftarrow \mathbf{p} - 0.06$ [S1, unofficial].
4.  Return $\|\mathbf{p}\| - 0.15$ [S1, unofficial].

**Light Position (Lissajous Curve)**:
$$ \mathbf{l}(t) = (A \sin(at + \delta), B \sin(bt), C \sin(ct)) $$
With $A=1.5, B=1.2, C=1.1, a=3.1, b=2.2, c=4.3, \delta=0.2$ [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rotate_vector(p, axis, angle):
    """Rotate vector p around axis by angle using the GLSL rotation matrix."""
    a = axis
    c = math.cos(angle)
    s = math.sin(angle)
    cx, cy, cz = a[0], a[1], a[2]
    m00 = c + cx*cx*(1-c)
    m01 = cx*cy*(1-c) - cz*s
    m02 = cx*cz*(1-c) + cy*s
    m10 = cy*cx*(1-c) + cz*s
    m11 = c + cy*cy*(1-c)
    m12 = cy*cz*(1-c) - cx*s
    m20 = cz*cx*(1-c) - cy*s
    m21 = cz*cy*(1-c) + cx*s
    m22 = c + cz*cz*(1-c)
    new_x = m00*p[0] + m01*p[1] + m02*p[2]
    new_y = m10*p[0] + m11*p[1] + m12*p[2]
    new_z = m20*p[0] + m21*p[1] + m22*p[2]
    return [new_x, new_y, new_z]

def fractal_sdf(p, time):
    """Compute the procedural fractal SDF."""
    pt = list(p)
    for _ in range(8):
        pt = rotate_vector(pt, [1.0, 0.0, 0.0], time * 0.2)
        pt = rotate_vector(pt, [0.0, 1.0, 0.0], time * 0.1)
        if pt[0] + pt[1] < 0.0:
            pt[0], pt[1] = -pt[1], -pt[0]
        if pt[1] + pt[2] < 0.0:
            pt[1], pt[2] = -pt[2], -pt[1]
        if pt[2] + pt[0] < 0.0:
            pt[2], pt[0] = -pt[0], -pt[2]
        pt[0] -= 0.06
        pt[1] -= 0.06
        pt[2] -= 0.06
    return math.sqrt(pt[0]**2 + pt[1]**2 + pt[2]**2) - 0.15

def sample_density(p, time):
    """Convert SDF to density."""
    sdf_val = fractal_sdf(p, time)
    return max(-sdf_val, 0.0) ** 1.3 * 10.0

def henyey_greenstein(cos_theta, g):
    """Henyey-Greenstein phase function."""
    gg = g * g
    denom = 1.0 + gg - 2.0 * g * cos_theta
    return (1.0 - gg) / (denom ** 1.5)

def get_scattering(cos_theta):
    """Mix forward and backward scattering."""
    fwd = henyey_greenstein(cos_theta, 0.8)
    bwd = henyey_greenstein(cos_theta, -0.2)
    return 0.5 * fwd + 0.5 * bwd

def light_pos_lissajous(time):
    """Compute light position using Lissajous curve."""
    A, B, C = 1.5, 1.2, 1.1
    a, b, c = 3.1, 2.2, 4.3
    delta = 0.2
    x = A * math.sin(a * time + delta)
    y = B * math.sin(b * time)
    z = C * math.sin(c * time)
    return [x, y, z]

def render_ray(uv, time):
    """Render a single ray for a given UV coordinate."""
    RAY_ITER = 120
    LIGHT_ITER = 16
    LIGHT_ATTEN = 64.0
    RAY_STEP_SIZE = 0.01

    cam_pos = [0.0, 0.0, -2.0]
    ray_dir = [uv[0] - cam_pos[0], uv[1] - cam_pos[1], 0.0 - cam_pos[2]]
    len_rd = math.sqrt(ray_dir[0]**2 + ray_dir[1]**2 + ray_dir[2]**2)
    ray_dir = [v / len_rd for v in ray_dir]

    light_pos = light_pos_lissajous(time * 0.2)

    ray_pos = [cam_pos[0] + ray_dir[0], cam_pos[1] + ray_dir[1], cam_pos[2] + ray_dir[2]]
    transmittance = 1.0
    col = [0.0, 0.0, 0.0]

    for _ in range(RAY_ITER):
        ray_pos[0] += ray_dir[0] * RAY_STEP_SIZE
        ray_pos[1] += ray_dir[1] * RAY_STEP_SIZE
        ray_pos[2] += ray_dir[2] * RAY_STEP_SIZE

        density = sample_density(ray_pos, time)

        if density <= 0.0:
            continue

        light_dir_vec = [light_pos[0] - ray_pos[0], light_pos[1] - ray_pos[1], light_pos[2] - ray_pos[2]]
        light_dist = math.sqrt(light_dir_vec[0]**2 + light_dir_vec[1]**2 + light_dir_vec[2]**2)
        if light_dist < 1e-6:
            light_dist = 1e-6
        light_dir = [v / light_dist for v in light_dir_vec]

        light_step = light_dist / LIGHT_ITER

        sundotrd = -(ray_dir[0]*light_dir[0] + ray_dir[1]*light_dir[1] + ray_dir[2]*light_dir[2])
        scattering = get_scattering(sundotrd)

        shadow_density = 0.0
        light_ray_pos = list(ray_pos)
        for _ in range(LIGHT_ITER):
            shadow_density += sample_density(light_ray_pos, time) * light_step
            light_ray_pos[0] += light_dir[0] * light_step
            light_ray_pos[1] += light_dir[1] * light_step
            light_ray_pos[2] += light_dir[2] * light_step

        ext_light = math.exp(-shadow_density * LIGHT_ATTEN) * scattering

        col[0] += transmittance * ext_light * density
        col[1] += transmittance * ext_light * density
        col[2] += transmittance * ext_light * density

        transmittance *= math.exp(-density * RAY_STEP_SIZE * LIGHT_ATTEN)

        if transmittance < 0.01:
            break

    col = [v ** (1.0/2.2) for v in col]
    return col
```

## Operating characteristics
*   **Time Complexity**: $O(N \cdot M)$ per pixel, where $N$ is `RAY_ITER` and $M$ is `LIGHT_ITER` [G].
*   **Memory Complexity**: $O(1)$ auxiliary space per pixel [G].
*   **Performance**: Not given in the sources.
*   **Scaling**: Not given in the sources.
*   **Strengths**: Fully procedural generation and support for anisotropic scattering [S1, unofficial].
*   **Limitations**: Computationally expensive per pixel due to nested loops and complex SDF evaluation [S1, unofficial].
*   **When to use**: Real-time artistic effects and shaders [S1, unofficial].
*   **When not to use**: High-fidelity scientific visualization requiring accurate physical density data [G].

## Background
The technique is described in a GLSL/WebGL tutorial that implements distance-field ray marching with the Henyey-Greenstein phase function for anisotropic scattering [S1, unofficial]. It uses a Lissajous curve for light animation and a fractal SDF for geometry [S1, unofficial].

## Sources

[S1] GLSL Volumetric Rendering (The Rigorous, Harder Version) · Okdalto, https://okdalto.github.io/en/glsl-volumetric-rendering-rigorous/, fetched 2026-10-30 (unofficial)
