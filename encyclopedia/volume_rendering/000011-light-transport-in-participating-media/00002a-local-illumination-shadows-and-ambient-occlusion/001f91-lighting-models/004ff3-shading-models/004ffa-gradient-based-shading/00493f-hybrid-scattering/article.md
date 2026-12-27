# Hybrid Scattering
Also called: Gradient-guided Hybrid Scattering

## Overview
Hybrid Scattering is a stochastic shading technique for distance-field ray marching that switches between surface-based Bidirectional Reflectance Distribution Function (BRDF) and volumetric phase function scattering based on the local gradient magnitude [S1]. It solves the problem of rendering ambiguity in ill-defined regions by providing specular highlights where gradients are strong and volumetric scattering where gradients are weak, reducing sample variance compared to conventional ray casters [S1]. Unlike conventional Phong shading, the underlying BRDF model is reciprocal and energy conserving [S1]. It builds on [Gradient-based shading](13956-gradient-based-shading.md) and differs from siblings like [Hybrid Gradient Volume Raycasting with Lasso Masking](2059-hybrid-gradient-volume-raycasting-with-lasso-masking.md) and [Gradient-based Surface Model](14087-gradient-based-surface-model.md) by stochastically blending surface and volume scattering per sample rather than using deterministic masks or surface approximations [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume texture (stored in CUDA texture memory), directional light vector, camera ray direction, sample position $x$, and gradient factor $g \in [0, 1]$ [S1].
*   **Output:** Shaded color contribution integrated into the DVR accumulation loop [S1].

**Data Structures:**
The transfer function is a 1D texture stored in CUDA texture memory with the following channels, each stored as a 16-bit unsigned short:
1.  Opacity ($a_x$)
2.  Emission
3.  Diffuse Color
4.  Specular Color
5.  Specular Roughness
6.  Index of Reflection [S1]

**Algorithm Steps:**

1.  **Compute Gradient:** Calculate the local voxel gradient vector $\nabla V(x)$ at sample position $x$ on the fly using finite differences [S1]. Compute the normalized gradient magnitude $D(\tilde{x}) = \|\nabla V(x)\|$ [S1].
2.  **Calculate BRDF Probability:** Compute the probability $P_{brdf}$ that surface scattering will be used [S1]. The formula is:
    $$ P_{brdf} = a_x \cdot (1 - e^{-25 \cdot g \cdot D(\tilde{x})}) $$
    Where:
    *   $a_x$ is the opacity at position $x$ retrieved from the transfer function [S1].
    *   $g$ is the gradient factor, a scalar in $[0, 1]$ controlling the balance between surface and volumetric scattering [S1].
    *   $D(\tilde{x})$ is the normalized gradient magnitude [S1].
    *   The constant $25$ is hardcoded in the source [S1].
3.  **Calculate Phase Probability:** Compute the probability $P_{phase}$ for volumetric scattering:
    $$ P_{phase} = 1 - P_{brdf} $$
4.  **Stochastic Selection:** Draw a random number $j$ from a uniform distribution $U[0, 1]$ [S1]. If $j < P_{brdf}$, select **Surface Scattering** [S1]. Otherwise, select **Volumetric Scattering** [S1].
5.  **Shading Calculation:**
    *   **If Surface Scattering:** Use the Fresnel Blend BRDF model [S1].
        *   The model blends a diffuse Lambertian component and a glossy microfacet Blinn component [S1].
        *   The blend is controlled by Schlick’s approximation to Fresnel reflectance [S1].
        *   Parameters used: Diffuse color, Specular color, Specular roughness (Blinn exponent), and Index of Reflection from the transfer function [S1].
        *   This model is reciprocal and energy conserving, unlike conventional Phong shading [S1].
    *   **If Volumetric Scattering:** Use an isotropic phase function [S1]. (Note: Anisotropic functions like Schlick’s phase function could be used, but isotropic is the default implementation) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class Texture:
    """Simulates CUDA texture memory lookup for the transfer function channels."""
    def __init__(self, opacity, emission, diffuse, specular, roughness, ior):
        self.opacity = opacity
        self.emission = emission
        self.diffuse = diffuse
        self.specular = specular
        self.roughness = roughness
        self.ior = ior
    def sample(self, pos):
        return self.opacity, self.emission, self.diffuse, self.specular, self.roughness, self.ior

def sample_volume(tex, pos, step=1.0):
    """Central finite differences for gradient magnitude [S1]."""
    dx = tex.sample(pos + (step, 0.0, 0.0))[0] - tex.sample(pos + (-step, 0.0, 0.0))[0]
    dy = tex.sample(pos + (0.0, step, 0.0))[0] - tex.sample(pos + (0.0, -step, 0.0))[0]
    dz = tex.sample(pos + (0.0, 0.0, step))[0] - tex.sample(pos + (0.0, 0.0, -step))[0]
    return math.sqrt(dx*dx + dy*dy + dz*dz)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def normalize(v):
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if length == 0.0:
        return (0.0, 0.0, 1.0)
    return (v[0]/length, v[1]/length, v[2]/length)

def hybrid_scattering(sample_pos, light_dir, view_dir, gradient_factor, volume_texture):
    # Step 1: Compute gradient magnitude on the fly with finite differences [S1]
    grad_mag = sample_volume(volume_texture, sample_pos)

    # Step 2: Retrieve opacity at sample position x [S1]
    opacity = volume_texture.sample(sample_pos)[0]

    # Step 3: Calculate BRDF probability [S1]
    exponent = -25.0 * gradient_factor * grad_mag
    p_brdf = opacity * (1.0 - math.exp(exponent))

    # Step 4: Calculate phase probability [S1]
    p_phase = 1.0 - p_brdf

    # Step 5: Stochastic selection [S1]
    j = random.uniform(0.0, 1.0)
    if j < p_brdf:
        # Surface Scattering: Fresnel Blend BRDF [S1]
        # The gradient vector is used for BRDF calculations [S1]
        normal = normalize((sample_volume(volume_texture, sample_pos + (1.0, 0.0, 0.0)) - sample_volume(volume_texture, sample_pos + (-1.0, 0.0, 0.0)),
                            sample_volume(volume_texture, sample_pos + (0.0, 1.0, 0.0)) - sample_volume(volume_texture, sample_pos + (0.0, -1.0, 0.0)),
                            sample_volume(volume_texture, sample_pos + (0.0, 0.0, 1.0)) - sample_volume(volume_texture, sample_pos + (0.0, 0.0, -1.0))))
        return fresnel_blend_brdf(light_dir, view_dir, normal, volume_texture)
    else:
        # Volumetric Scattering: Isotropic phase function [S1]
        return isotropic_phase_function(light_dir, view_dir)

def fresnel_blend_brdf(light_dir, view_dir, normal, volume_texture):
    # Retrieve parameters from transfer function [S1]
    _, _, diffuse_color, specular_color, roughness, ior = volume_texture.sample((0,0,0))

    half_vector = normalize((light_dir[0] + view_dir[0], light_dir[1] + view_dir[1], light_dir[2] + view_dir[2]))

    # Schlick's approximation to Fresnel reflectance [S1]
    cos_theta = max(0.0, dot(view_dir, normal))
    f0 = ((1.0 - ior) / (1.0 + ior)) ** 2
    fresnel = f0 + (1.0 - f0) * ((1.0 - cos_theta) ** 5)

    # Diffuse component (Lambert) [S1]
    diffuse_term = max(0.0, dot(normal, light_dir))
    diffuse_contribution = diffuse_color * diffuse_term

    # Glossy component (Microfacet Blinn) [S1]
    cos_h_n = max(0.0, dot(half_vector, normal))
    glossy_term = cos_h_n ** roughness
    glossy_contribution = specular_color * glossy_term

    # Blend diffuse and glossy using Schlick's Fresnel [S1]
    shaded_color = (1.0 - fresnel) * diffuse_contribution + fresnel * glossy_contribution
    return shaded_color

def isotropic_phase_function(light_dir, view_dir):
    # Isotropic phase function [S1]
    return 1.0 / (4.0 * math.pi)
```

**Edge Cases and Pitfalls:**
*   **Gradient Noise:** The method is designed to handle ill-defined gradient vectors and can be applied to data sets with lower signal-to-noise ratios by adjusting the gradient factor $g$ [S1].
*   **Precision:** The opacity and transfer function channels are stored as 16-bit unsigned shorts [S1].
*   **Boundary Conditions:** Finite difference gradient computation requires access to neighboring voxels [G]. Boundary checks must be implemented to avoid out-of-bounds memory access [G].

## Operating characteristics
*   **Complexity:** The method adds a constant-time stochastic decision and gradient computation per sample to the standard DVR loop [G]. The gradient computation involves six texture lookups and basic arithmetic [G].
*   **Performance:** The method reduces sample variance compared to conventional ray casters [S1].
*   **Strengths:** Provides vivid specular highlights in well-defined regions while maintaining volumetric appearance in ill-defined regions [S1]. It is more physically plausible than Phong shading [S1].
*   **Limitations:** Requires on-the-fly gradient computation, increasing memory bandwidth usage [G].

## Background
Hybrid Scattering was introduced in the "Exposure Render" framework, an interactive photo-realistic volume rendering system [S1]. The method was designed to integrate surface and volumetric scattering into stochastic volume rendering, addressing the limitations of conventional ray casters that use non-energy-conserving shading models like Phong [S1].

## Sources
[S1] Exposure Render: An Interactive Photo-Realistic Volume Rendering Framework, https://doi.org/10.1371/journal.pone.0038586, fetched 2026-10-26
