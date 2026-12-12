# 3D Lookup Table Illumination Model

Also called: Henyey-Greenstein LUT

## Overview
The 3D Lookup Table (LUT) Illumination Model is a local shading technique for volume rendering that precomputes the angular dependence of anisotropic scattering into a 3D texture indexed by geometric angles [S1]. It solves the problem of efficiently evaluating light-particle interactions without performing expensive per-pixel ray-marching integrations [S1]. Unlike [Shading models](837-shading-models.md) which often use isotropic approximations, or [Shading for Semi-Transparent Volumes](2144-shading-for-semi-transparent-volumes.md) which rely on simpler transmittance, this method explicitly captures the directional relationship between the light source, the viewer, and the local surface normal via a 3D parameterization [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Voxel position $\mathbf{p}$, view position $\mathbf{v}$, light source positions $\{\mathbf{l}_i\}$, surface normal $\mathbf{n}$ (approximated from the negative gradient), reflection factor $a_{\text{FactorReflection}}$, base color $a_{\text{Color}}$, and the precomputed 3D LUT texture $T_{\text{illum}}$ [S1].
*   **Output:** Radiance contribution $L$ at $\mathbf{p}$ [S1].

**Data Structures:**
*   **3D LUT ($T_{\text{illum}}$):** A 3D texture of resolution $n \times n \times n$ storing Henyey-Greenstein phase function values [S1]. The indices $(a, b, c)$ map to angles $\alpha, \beta, \gamma$ via $a = \alpha n / \pi$, $b = \beta n / \pi$, $c = \gamma n / \pi$ [S1]. Values are normalized to $[0, 1]$ for GPU texture sampling [S1].
*   **Normal Vector ($\mathbf{n}$):** Approximated as the negative gradient of the volume scalar field, normalized: $\mathbf{n} = -\frac{\nabla V}{\|\nabla V\|}$ [S1].

**Parameters:**
*   $n$: LUT resolution (integer) [S1].
*   $g$: Anisotropy factor for the Henyey-Greenstein phase function (typically $0 \le g < 1$) [S1].
*   Angles $\alpha, \beta, \gamma$ are constrained to $[0, \pi]$ due to symmetry [S1].

**Steps:**
1.  **Compute Normal:** Approximate the surface normal $\mathbf{n}$ at the current voxel position using the negative gradient of the volume data, then normalize it [S1].
2.  **Compute Directions:** Calculate the incoming light direction $\vec{L}_i = \text{normalize}(\mathbf{l} - \mathbf{p})$ and the outgoing view direction $\vec{L}_o = \text{normalize}(\mathbf{v} - \mathbf{p})$ [S1].
3.  **Project Vectors:** Remove the component parallel to the normal by projecting $\vec{L}_i$ and $\vec{L}_o$ onto the tangent plane:
    $$ \vec{L}_i' = \vec{L}_i - \langle \vec{L}_i, \mathbf{n} \rangle \mathbf{n} $$
    $$ \vec{L}_o' = \vec{L}_o - \langle \vec{L}_o, \mathbf{n} \rangle \mathbf{n} $$
    [S1]
4.  **Calculate Angles:**
    *   $\alpha = \arccos(\langle \mathbf{n}, \vec{L}_i \rangle)$: Angle between normal and light [S1].
    *   $\beta = \arccos(\langle \mathbf{n}, \vec{L}_o \rangle)$: Angle between normal and view [S1].
    *   $\gamma = \arccos\left( \frac{\langle \vec{L}_i', \vec{L}_o' \rangle}{\|\vec{L}_i'\| \|\vec{L}_o'\|} \right)$: Angle between the projected light and view vectors [S1]. If either projection is a zero vector, $\gamma$ is undefined; handle as an edge case [G].
5.  **Compute Phase Function Value:**
    *   Rotate $\vec{L}_o$ around the axis $\mathbf{n}$ by angle $\gamma$ to obtain $\vec{L}_{o,\text{rot}}$ [S1].
    *   Compute $\theta = \arccos(\langle \vec{L}_{o,\text{rot}}, \vec{L}_i \rangle)$ [S1].
    *   Evaluate the Henyey-Greenstein phase function $HG(\theta, g)$ [S1].
    *   Map angles to LUT indices: $a = \lfloor \alpha n / \pi \rfloor$, $b = \lfloor \beta n / \pi \rfloor$, $c = \lfloor \gamma n / \pi \rfloor$, clamped to $[0, n-1]$ [S1].
    *   Lookup value: $light = T_{\text{illum}}(a, b, c)$ using trilinear interpolation [S1].
6.  **Accumulate Light:**
    *   Compute reflection term: $reflection = a_{\text{FactorReflection}} \cdot T_{\text{reflection}}(\mathbf{p})$ [S1].
    *   Add contribution: $result \leftarrow result + (reflection \cdot light \cdot \text{lightSource.color} \cdot a_{\text{Color}})$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rotate_around_axis(v, axis, angle):
    """Rodrigues' rotation formula for a single vector."""
    axis = axis / math.sqrt(sum(c*c for c in axis))
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return [
        v[i] * cos_a + (math.cross(axis, v)[i]) * sin_a + axis[i] * math.dot(axis, v) * (1 - cos_a)
        for i in range(3)
    ]

def trilinear_interpolate(tex, x, y, z, n):
    """Standard trilinear interpolation for a 3D array of size n^3."""
    def clamp(v, mn, mx): return max(mn, min(mx, v))
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    def idx(i, j, k): return i * n * n + j * n + k
    v000 = tex[idx(clamp(ix,0,n-1), clamp(iy,0,n-1), clamp(iz,0,n-1))]
    v100 = tex[idx(clamp(ix+1,0,n-1), clamp(iy,0,n-1), clamp(iz,0,n-1))]
    v010 = tex[idx(clamp(ix,0,n-1), clamp(iy+1,0,n-1), clamp(iz,0,n-1))]
    v110 = tex[idx(clamp(ix+1,0,n-1), clamp(iy+1,0,n-1), clamp(iz,0,n-1))]
    v001 = tex[idx(clamp(ix,0,n-1), clamp(iy,0,n-1), clamp(iz+1,0,n-1))]
    v101 = tex[idx(clamp(ix+1,0,n-1), clamp(iy,0,n-1), clamp(iz+1,0,n-1))]
    v011 = tex[idx(clamp(ix,0,n-1), clamp(iy+1,0,n-1), clamp(iz+1,0,n-1))]
    v111 = tex[idx(clamp(ix+1,0,n-1), clamp(iy+1,0,n-1), clamp(iz+1,0,n-1))]
    def lerp(a, b, t): return a + (b - a) * t
    return lerp(
        lerp(lerp(v000, v100, fx), lerp(v010, v110, fx), fy),
        lerp(lerp(v001, v101, fx), lerp(v011, v111, fx), fy),
        fz
    )

def shade_3d_lut(a_position, a_view_position, a_surface_normal, a_color, 
                 a_factor_reflection, a_light_sources, lut_illumination, n):
    """
    Calculate illumination at a_position using 3D LUT.
    a_surface_normal is assumed to be pre-normalized.
    lut_illumination is a 1D array of size n^3 representing an n x n x n texture.
    """
    result = 0.0
    norm = a_surface_normal
    
    for light_source in a_light_sources:
        # 1. Compute directions
        light_out = [light_source.position[i] - a_position[i] for i in range(3)]
        light_in = [a_view_position[i] - a_position[i] for i in range(3)]
        len_out = math.sqrt(sum(c*c for c in light_out))
        len_in = math.sqrt(sum(c*c for c in light_in))
        light_out = [c/len_out for c in light_out]
        light_in = [c/len_in for c in light_in]
        
        # 2. Project vectors onto tangent plane
        dot_out = sum(light_out[i] * norm[i] for i in range(3))
        dot_in = sum(light_in[i] * norm[i] for i in range(3))
        light_out_proj = [light_out[i] - dot_out * norm[i] for i in range(3)]
        light_in_proj = [light_in[i] - dot_in * norm[i] for i in range(3)]
        
        # Handle degenerate projections
        len_out_proj = math.sqrt(sum(c*c for c in light_out_proj))
        len_in_proj = math.sqrt(sum(c*c for c in light_in_proj))
        
        if len_out_proj < 1e-6 or len_in_proj < 1e-6:
            gamma = 0.0
        else:
            light_out_proj = [c/len_out_proj for c in light_out_proj]
            light_in_proj = [c/len_in_proj for c in light_in_proj]
            # 3. Calculate angles
            alpha = math.acos(sum(norm[i] * light_out[i] for i in range(3)))
            beta = math.acos(sum(norm[i] * light_in[i] for i in range(3)))
            gamma = math.acos(sum(light_in_proj[i] * light_out_proj[i] for i in range(3)))
            
        # 4. Map to LUT indices
        idx_a = int(math.floor(clamp(alpha / math.pi * n, 0.0, n - 1.0)))
        idx_b = int(math.floor(clamp(beta / math.pi * n, 0.0, n - 1.0)))
        idx_c = int(math.floor(clamp(gamma / math.pi * n, 0.0, n - 1.0)))
        
        # 5. Rotate and lookup illumination
        L_o_rot = rotate_around_axis(light_out, norm, gamma)
        theta = math.acos(sum(L_o_rot[i] * light_in[i] for i in range(3)))
        # HG phase function evaluation omitted as it is a standard mathematical function [G]
        light = trilinear_interpolate(lut_illumination, idx_a, idx_b, idx_c, n)
        
        # 6. Compute reflection term
        reflection = a_factor_reflection * 1.0 # Placeholder for separate reflection texture lookup [S1]
        
        # 7. Accumulate
        result += reflection * light * light_source.color * a_color
        
    return result
```

## Subtopics

### Approximate Cloud Lighting Model
A simplified variant specifically for volumetric clouds that combines Beer's Law attenuation with the Henyey-Greenstein phase function to approximate three key effects: Directional Scattering, Silver Lining (forward scattering), and Dark Edges (out-scattering/absorption) [S2, unofficial]. It computes energy as $E = e^{-d} \cdot HG$, where $d$ is optical depth and $HG$ is the phase function value [S2, unofficial]. It is chosen when computational budget is extremely limited (e.g., real-time games) and high-fidelity multiple scattering is not required, accepting that brute-force multiple scattering is too expensive for games [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(L)$ per voxel, where $L$ is the number of light sources. The cost is dominated by the number of lights and the gradient computation [S1].
*   **Memory Complexity:** $O(n^3)$ for the 3D LUT, where $n$ is the resolution [S1].
*   **Performance:** The method is designed for high performance on GPUs, leveraging texture hardware for interpolation [S1]. It is significantly faster than brute-force multiple scattering integration [S2, unofficial].
*   **Strengths:** Captures anisotropic scattering (silver lining) efficiently; decouples scattering physics from ray marching [S1].
*   **Limitations:** Approximation quality depends heavily on LUT resolution and the accuracy of the normal estimation; relies on approximations because brute-force multiple scattering is too expensive for games [S2, unofficial].
*   **When to use:** Real-time volume rendering where anisotropic lighting is desired but full path tracing is too expensive [S1][S2, unofficial].
*   **When not to use:** Offline rendering requiring physically accurate multiple scattering or when normals are unreliable [S2, unofficial].

## Background
The 3D LUT approach was introduced in the context of GPU-enabled volume rendering, specifically to provide flexible illumination for particle-based or scalar field volumes [S1]. The underlying Henyey-Greenstein phase function was originally developed in 1941 for astronomical light calculations to model anisotropic scattering [S2, unofficial]. The specific 3D parameterization using angles $\alpha, \beta, \gamma$ was proposed to efficiently index this phase function in a texture-based renderer [S1]. The Approximate Cloud Lighting Model variant was developed for the game *Horizon Zero Dawn* to achieve cinematic cloud lighting within real-time constraints [S2, unofficial].

## Sources
[S1] GPU-Enabled Volume Renderer for Use with MATLAB, https://doi.org/10.3390/digital4040049, fetched 2026-10-29
[S2] The Real-time Volumetric Cloudscapes of Horizon, https://advances.realtimerendering.com/s2015/The%20Real-time%20Volumetric%20Cloudscapes%20of%20Horizon%20-%20Zero%20Dawn%20-%20ARTR.pdf, fetched 2026-10-29 (unofficial)
