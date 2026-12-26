# 3D Lookup Table Illumination Model

Also called: Henyey-Greenstein LUT

## Overview
The 3D Lookup Table (LUT) Illumination Model is a local shading technique for volume rendering that precomputes the angular dependence of anisotropic scattering into a 3D texture indexed by geometric angles [S1]. It evaluates light-particle interactions efficiently by mapping the directional relationship between the light source, the viewer, and the local surface normal to a parameterized lookup [S1]. Unlike [Shading models](837-shading-models.md) which often use isotropic approximations, or [Shading for Semi-Transparent Volumes](2144-shading-for-semi-transparent-volumes.md) which rely on simpler transmittance, this method explicitly captures the full angular geometry via a 3D parameterization [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Voxel position $\mathbf{p}$, view position $\mathbf{v}$, light source positions $\{\mathbf{l}_i\}$, surface normal $\mathbf{n}$ (approximated from the negative gradient), reflection factor $a_{\text{FactorReflection}}$, base color $a_{\text{Color}}$, the precomputed 3D illumination LUT texture $T_{\text{illum}}$, and a 3D reflection texture $T_{\text{reflection}}$ [S1].
*   **Output:** Radiance contribution $L$ at $\mathbf{p}$ [S1].

**Data Structures:**
*   **3D Illumination LUT ($T_{\text{illum}}$):** A 3D texture storing precomputed Henyey-Greenstein phase function values [S1]. The LUT is indexed by normalized angles in $[0, 1]$ [S1]. Values are normalized to $[0, 1]$ for GPU texture sampling [S1].
*   **Normal Vector ($\mathbf{n}$):** Approximated as the negative gradient of the volume scalar field, normalized: $\mathbf{n} = -\frac{\nabla V}{\|\nabla V\|}$ [S1].

**Parameters:**
*   $n$: LUT resolution (integer) [S1].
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
    *   $\gamma = \arccos(\langle \vec{L}_i', \vec{L}_o' \rangle)$: Angle between the projected light and view vectors [S1]. If either projection is a zero vector, $\gamma$ is set to $0$ [G].
5.  **Compute Phase Function Value:**
    *   Rotate $\vec{L}_o$ around the axis $\mathbf{n}$ by angle $\gamma$ to obtain $\vec{L}_{o,\text{rot}}$ [S1].
    *   Compute $\theta = \arccos(\langle \vec{L}_{o,\text{rot}}, \vec{L}_i \rangle)$ [S1].
    *   The LUT stores $HG(\theta, g)$ values, so the lookup directly yields the phase function result [S1].
    *   Lookup value: $light = T_{\text{illum}}(\beta/\pi, \alpha/\pi, \gamma/\pi)$ using trilinear interpolation [S1].
6.  **Accumulate Light:**
    *   Compute reflection term: $reflection = a_{\text{FactorReflection}} \cdot T_{\text{reflection}}(\mathbf{p})$ [S1].
    *   Add contribution: $result \leftarrow result + (reflection \cdot light \cdot \text{lightSource.color} \cdot a_{\text{Color}})$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def normalize(v):
    length = math.sqrt(dot(v, v))
    if length < 1e-8:
        return [0.0, 0.0, 0.0]
    return [vi / length for vi in v]

def cross(a, b):
    return [
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ]

def rotate_around_axis(v, axis, angle):
    """Rodrigues' rotation formula for a single vector."""
    axis = normalize(axis)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return [
        v[i] * cos_a + cross(axis, v)[i] * sin_a + axis[i] * dot(axis, v) * (1 - cos_a)
        for i in range(3)
    ]

def trilinear_interpolate(tex, u, v, w, n):
    """Trilinear interpolation for a 1D array representing an n^3 3D texture.
    Inputs u, v, w are normalized coordinates in [0, 1]."""
    def clamp(val, mn, mx): return max(mn, min(mx, val))
    scale = n - 1
    ix, iy, iz = int(u * scale), int(v * scale), int(w * scale)
    fx, fy, fz = u * scale - ix, v * scale - iy, w * scale - iz
    def idx(i, j, k): return i * n * n + j * n + k
    def val(i, j, k): return tex[idx(clamp(i, 0, n-1), clamp(j, 0, n-1), clamp(k, 0, n-1))]
    def lerp(a, b, t): return a + (b - a) * t
    return lerp(
        lerp(lerp(val(ix, iy, iz), val(ix+1, iy, iz), fx), lerp(val(ix, iy+1, iz), val(ix+1, iy+1, iz), fx), fy),
        lerp(lerp(val(ix, iy, iz+1), val(ix+1, iy, iz+1), fx), lerp(val(ix, iy+1, iz+1), val(ix+1, iy+1, iz+1), fx), fy),
        fz
    )

def lookup_3d_texture(tex, pos, n):
    """Simple 3D texture lookup assuming pos is in [0,1]."""
    return trilinear_interpolate(tex, pos[0], pos[1], pos[2], n)

def shade_3d_lut(a_position, a_view_position, a_surface_normal, a_color,
                 a_factor_reflection, a_light_sources, lut_illumination, n, reflection_tex):
    """
    Calculate illumination at a_position using 3D LUT.
    Follows Algorithm 1 from [S1].
    """
    result = 0.0
    norm = normalize(a_surface_normal)

    for light_source in a_light_sources:
        # 1. Compute directions (S1 naming: lightOut=light dir, lightIn=view dir)
        light_dir = normalize([light_source.position[i] - a_position[i] for i in range(3)])
        view_dir = normalize([a_view_position[i] - a_position[i] for i in range(3)])

        # 2. Project vectors onto tangent plane
        dot_out = dot(light_dir, norm)
        dot_in = dot(view_dir, norm)
        light_dir_proj = [light_dir[i] - dot_out * norm[i] for i in range(3)]
        view_dir_proj = [view_dir[i] - dot_in * norm[i] for i in range(3)]

        len_out_proj = math.sqrt(dot(light_dir_proj, light_dir_proj))
        len_in_proj = math.sqrt(dot(view_dir_proj, view_dir_proj))

        # Handle degenerate projections (light/view parallel to normal)
        if len_out_proj < 1e-6 or len_in_proj < 1e-6:
            alpha = math.acos(max(-1.0, min(1.0, dot(norm, light_dir))))
            beta = math.acos(max(-1.0, min(1.0, dot(norm, view_dir))))
            gamma = 0.0
        else:
            light_dir_proj = [c / len_out_proj for c in light_dir_proj]
            view_dir_proj = [c / len_in_proj for c in view_dir_proj]

            # 3. Calculate angles
            alpha = math.acos(max(-1.0, min(1.0, dot(norm, light_dir))))
            beta = math.acos(max(-1.0, min(1.0, dot(norm, view_dir))))
            gamma = math.acos(max(-1.0, min(1.0, dot(view_dir_proj, light_dir_proj))))

        # 4. Map to LUT indices: normalized to [0, 1] for texture sampling [S1]
        idx_a = alpha / math.pi
        idx_b = beta / math.pi
        idx_c = gamma / math.pi

        # 5. Rotate view direction around normal by gamma to compute theta [S1]
        view_dir_rot = rotate_around_axis(view_dir, norm, gamma)
        theta = math.acos(max(-1.0, min(1.0, dot(view_dir_rot, light_dir))))
        # LUT stores precomputed HG(theta, g) values [S1]
        # S1 Algorithm 1 specifies lookup order: (beta/pi, alpha/pi, gamma/pi)
        light = trilinear_interpolate(lut_illumination, idx_b, idx_a, idx_c, n)

        # 6. Compute reflection term [S1]
        reflection = a_factor_reflection * lookup_3d_texture(reflection_tex, a_position, n)

        # 7. Accumulate
        result += reflection * light * light_source.color * a_color

    return result
```

## Subtopics

### Approximate Cloud Lighting Model
A simplified variant specifically for volumetric clouds that combines Beer's Law attenuation with the Henyey-Greenstein phase function to approximate three key effects: Directional Scattering, Silver Lining (forward scattering), and Dark Edges (out-scattering/absorption) [S2, unofficial]. It computes energy as $E = e^{-d} \cdot HG$, where $d$ is optical depth and $HG$ is the phase function value [S2, unofficial]. It is chosen when computational budget is extremely limited (e.g., real-time games) and high-fidelity multiple scattering is not required, accepting that brute-force multiple scattering is too expensive for games [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(L)$ per voxel, where $L$ is the number of light sources [S1].
*   **Memory Complexity:** $O(n^3)$ for the 3D LUT, where $n$ is the resolution [S1].
*   **Strengths:** Efficient angular evaluation via precomputed LUT, captures anisotropic scattering [S1].
*   **Limitations:** Approximates multiple scattering because brute-force is too expensive for real-time/games [S2, unofficial].
*   **When to use:** Real-time volume rendering where anisotropic lighting is needed [S2, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The 3D LUT approach was introduced in the context of GPU-enabled volume rendering to provide flexible illumination for particle-based or scalar field volumes [S1]. The underlying Henyey-Greenstein phase function was originally developed in 1941 for astronomical light calculations to model anisotropic scattering [S2, unofficial]. The specific 3D parameterization using angles $\alpha, \beta, \gamma$ was proposed to efficiently index this phase function in a texture-based renderer [S1].

## Sources
[S1] GPU-Enabled Volume Renderer for Use with MATLAB, https://doi.org/10.3390/digital4040049, fetched 2026-10-29
[S2] The Real-time Volumetric Cloudscapes of Horizon, https://advances.realtimerendering.com/s2015/The%20Real-time%20Volumetric%20Cloudscapes%20of%20Horizon%20-%20Zero%20Dawn%20-%20ARTR.pdf, fetched 2026-10-29 (unofficial)
