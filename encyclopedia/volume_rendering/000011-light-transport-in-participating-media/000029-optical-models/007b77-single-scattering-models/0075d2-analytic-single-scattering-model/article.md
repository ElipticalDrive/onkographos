# Analytic Single Scattering Model

Also called: Practical Analytic Single Scattering Model, Sun et al. model

## Overview
The Analytic Single Scattering Model is a real-time rendering technique for participating media that captures light scattering effects, such as glows around light sources and diffuse shading changes, by using an explicit analytic integration of the single scattering light transport equations for an isotropic point light source in a homogeneous medium [S1]. It is implemented via lookup tables to maintain interactive performance [S1]. Unlike the basic OpenGL fog model, which only blends fog color with object color based on distance, this method adds volumetric glows (airlight), impacts surface shading by diffusing specular highlights, and supports complex lighting like environment maps [S1]. It builds on the [Single Scattering Models](15290-single-scattering-models.md) family but distinguishes itself by providing a closed-form solution for the scattering integrals, avoiding the numerical integration required by general single scattering approaches [S1].

## How it works
The method computes the final radiance by summing the attenuated surface radiance and the airlight contribution from the light source [S1]. It assumes single scattering, meaning light scatters at most once, which is accurate for thin fog [S1]. The model explicitly excludes surface-to-viewer single scattering because it requires depth-dependent convolution [S1].

### Inputs and Outputs
**Inputs:**
*   $\beta$: Scattering coefficient of the medium, representing the density of fog [S1].
*   $\mathbf{p}$: Position of the surface point being shaded [S1].
*   $\mathbf{v}$: View direction [S1].
*   $\mathbf{l}$: Direction to the light source [S1].
*   $d_{vp}$: Distance from viewer to surface point [S1].
*   $d_{pl}$: Distance from surface point to light source [S1].
*   $d_{vl}$: Distance from viewer to light source (derived from geometry) [S1].
*   $L_p$: Exitant radiance at the surface in clear air, computed via the material's BRDF and incident airlight [S1].
*   $L_e$: Radiance of the point light source [S1].

**Outputs:**
*   $L$: Final exitant radiance at the surface [S1].

### Data Structures
The implementation relies on precomputed 2D lookup tables stored as floating-point textures [S1].
*   **Texture F**: Stores the special function $F$ [S1].
*   **Texture G0**: Stores the special function $G_0$ [S1].
*   **Texture Gn**: Stores the special function $G_n$ [S1].

These functions are smooth, purely numerical, and independent of physical parameters [S1].

### Numbered Steps
1. Compute geometric distances $d_{vp}$, $d_{pl}$, and $d_{vl}$ from camera and light positions to the surface point [S1].
2. Evaluate geometric arguments for the precomputed special functions $F$, $G_0$, and $G_n$ [S1].
3. Perform four 2D texture lookups: two for $F$, one for $G_0$, and one for $G_n$ [S1].
4. Compute the airlight term $L_a$ using the sampled function values and the analytic integral from equation 11 [S1].
5. Compute the transmittance based on optical thickness to attenuate the clear-day surface radiance [S1].
6. Compute the exitant surface radiance $L_p$ using the material BRDF and incident airlight [S1].
7. Combine the terms to produce the final radiance $L$ in a single rendering pass [S1].

### Formulas
The final radiance is computed as [S1]:
$$ L = e^{-T_{vp}} L_p + L_a \quad (19) $$

Where:
*   $T_{vp}$: Optical thickness representing distance-based attenuation [S1].
*   $\beta$: Scattering coefficient of the homogeneous medium [S1].
*   $L_p$: Exitant radiance at the surface in clear air, computed via equations 17 and 18 depending on the BRDF [S1].
*   $L_a$: Airlight term derived from the analytic integration of the single scattering equation [S1].

### Parameters
*   $\beta$: Scattering coefficient [S1].
*   Texture Resolution: $64 \times 64$ floating point textures for $F$, $G_0$, and $G_n$ [S1].

### Edge Cases and Pitfalls
*   **Single Scattering Approximation**: The model is only accurate for thin fog and assumes light scatters at most once [S1].
*   **Shadows**: The model assumes no cast or volumetric shadows unless added via precomputed light transport methods [S1].
*   **Surface-to-Viewer Scattering**: The model explicitly excludes the effect where surface radiance is single scattered before reaching the viewer [S1].
*   **Texture Resolution**: The lookup tables are precomputed as $64 \times 64$ floating point textures to ensure smooth numerical evaluation [S1].

### Pseudocode
The following pseudocode represents the fragment shader implementation described in the source [S1]. It assumes the special functions $F$, $G_0$, and $G_n$ are available as texture samplers [S1]. The exact arguments for the texture lookups are not specified in the text, but the source indicates 4 lookups are performed: two for $F$, one for $G_0$, and one for $G_n$ [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_analytic_single_scattering(p, v, l, beta, L_p, L_e, d_vp, d_pl, d_vl, F_texture, G0_texture, Gn_texture):
    """
    Computes final radiance L for a point in a participating medium.
    Implements the single pass shader described in the source [S1].
    """
    # Helper: standard 2D texture sampling with clamping and bilinear interpolation
    def sample_2d(tex, u, v):
        u = max(0.0, min(1.0, u))
        v = max(0.0, min(1.0, v))
        return tex[u][v]

    # 1. Compute geometric arguments for special functions
    # The source states: "two for special function F, and one each for G0 and Gn" [S1].
    # Exact arguments are not given in the sources.
    arg_F1 = 0.0  # Not given in the sources.
    arg_F2 = 0.0  # Not given in the sources.
    arg_G0 = 0.0  # Not given in the sources.
    arg_Gn = 0.0  # Not given in the sources.

    # 2. Perform 4 texture lookups
    val_F1 = sample_2d(F_texture, arg_F1, arg_F2)
    val_F2 = sample_2d(F_texture, arg_F2, arg_F1)
    val_G0 = sample_2d(G0_texture, arg_G0, 0.0)
    val_Gn = sample_2d(Gn_texture, arg_Gn, 0.0)

    # 3. Compute airlight La
    # The source references equation 11 for La but does not expand it in the provided text.
    La = 0.0  # Not given in the sources. Equation 11 is referenced but not expanded.

    # 4. Compute transmittance and combine
    transmittance = math.exp(-beta * d_vp)
    L = transmittance * L_p + La
    return L
```

## Operating characteristics
*   **Time Complexity**: Rendering time is linear in the number of light sources [S1].
*   **Memory Complexity**: Requires storage for three $64 \times 64$ floating-point textures [S1].
*   **Performance**: Achieved ~20 fps for a scene with 39,999 vertices, 66,454 triangles, and 4 light sources on an NVIDIA GeForce 6800 [S1].
*   **Strengths**: Real-time performance; captures glows around light sources; impacts surface shading by diffusing highlights; supports complex lighting like environment maps and precomputed radiance transfer [S1].
*   **Limitations**: Single scattering approximation only; no volumetric shadows by default; limited to isotropic point lights in homogeneous media [S1].
*   **When to use**: Real-time applications requiring physically based volumetric effects in thin fog or mist where performance is critical [S1].
*   **When not to use**: Scenes requiring multiple scattering, thick media, or accurate shadowing without precomputation [S1].

## Background
The method was introduced by Srinivasa G. Narasimhan and Shree K. Nayar [S1]. It addresses the limitations of existing real-time methods like OpenGL fog, which exclude important qualitative effects like glows and surface shading changes, while being faster than high-quality but slow Monte Carlo or finite element simulation methods [S1]. The key contribution is the derivation of an explicit compact formula for single scattering from an isotropic point source in a homogeneous medium, allowing implementation in programmable graphics hardware using lookup tables [S1].

## Sources
[S1] A Practical Analytic Single Scattering Model for Real Time Rendering, https://cseweb.ucsd.edu/~ravir/papers/singlescat/scattering.pdf, fetched 2026-10-29
