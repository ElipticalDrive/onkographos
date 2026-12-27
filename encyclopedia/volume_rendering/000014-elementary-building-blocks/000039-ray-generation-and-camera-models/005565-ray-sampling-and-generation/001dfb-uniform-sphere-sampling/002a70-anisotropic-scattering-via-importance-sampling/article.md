# Anisotropic Scattering via Importance Sampling

Also called: Importance Sampling for Anisotropic Scattering, Phase Function Importance Sampling

## Overview
This method samples scattering directions in participating media according to the volume's phase function, avoiding the high-variance artifacts produced by uniform sphere sampling weighted by the phase function [S1, unofficial]. It differs from its parent, [Uniform Sphere Sampling](1669-uniform-sphere-sampling.md), by replacing isotropic direction generation with a biased sampler that concentrates samples in directions favored by the phase function, thereby reducing noise in anisotropic media [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Incident direction $\omega_i$, asymmetry parameter $g$, random numbers $u_1, u_2 \in [0, 1]$ [G].
- Output: Outgoing scattering direction $\omega_o$ [G].

**Data Structures:**
- Not given in the sources. The method is stateless and computes $\omega_o$ from $\omega_i$ and random inputs [G].

**Formulas:**
The Henyey-Greenstein phase function is used to model anisotropic scattering [S1, unofficial]. The exact cumulative distribution function (CDF) inversion formula for $\cos \theta$ is not given in the sources [G]. Standard implementations invert the CDF analytically [G]. The cosine of the scattering angle is defined as $\cos \theta = \omega_i \cdot \omega_o$ [G]. The azimuthal angle $\phi$ is sampled uniformly from $[0, 2\pi)$ using $u_2$ [G].

**Numbered Steps:**
1. If $g = 0$, set $\cos \theta = 2u_1 - 1$ [G].
2. Else, compute $\cos \theta$ using the standard inverse CDF formula for the Henyey-Greenstein distribution [G].
3. Compute $\sin \theta = \sqrt{1 - \cos^2 \theta}$ [G].
4. Compute $\cos \phi = \cos(2\pi u_2)$ and $\sin \phi = \sin(2\pi u_2)$ [G].
5. Construct a local coordinate system where the z-axis aligns with $\omega_i$ [G]. Let $\mathbf{t}$ and $\mathbf{b}$ be two orthogonal unit vectors perpendicular to $\omega_i$ [G].
6. Compute the outgoing direction in the local frame: $\omega_{local} = \sin \theta \cos \phi \, \mathbf{t} + \sin \theta \sin \phi \, \mathbf{b} + \cos \theta \, \omega_i$ [G].
7. Return $\omega_o = \omega_{local}$ [G].

**Parameters:**
- $g$: Henyey-Greenstein asymmetry parameter. Tested values include $g=0.8$, $g=0$ (isotropic), and $g=1$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- Uniform sphere sampling with phase function weighting creates artifacts due to high variance [S1, unofficial]. Importance sampling is required to mitigate this [S1, unofficial].
- When $g \approx 1$, the distribution becomes sharply peaked; numerical stability in the CDF inversion should be checked [G].
- The local basis vectors $\mathbf{t}$ and $\mathbf{b}$ must be orthogonal to $\omega_i$ and to each other [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_henyey_greenstein(omega_i, g, u1, u2):
    """
    Samples outgoing direction omega_o given incident omega_i and asymmetry g.
    Uses Henyey-Greenstein phase function importance sampling.
    """
    # Step 1: Sample cos(theta)
    if g == 0:
        cos_theta = 2.0 * u1 - 1.0
    else:
        # Standard inverse CDF for Henyey-Greenstein [G]
        denom = 1.0 - g + 2.0 * g * u1
        if denom == 0:
            cos_theta = 1.0
        else:
            term = (1.0 - g * g) / denom
            cos_theta = (1.0 + g * g - term * term) / (2.0 * g)
            
    # Clamp to [-1, 1] to handle floating point errors [G]
    cos_theta = max(-1.0, min(1.0, cos_theta))
    
    # Step 2: Compute sin(theta)
    sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)
    
    # Step 3: Sample phi
    cos_phi = math.cos(2.0 * math.pi * u2)
    sin_phi = math.sin(2.0 * math.pi * u2)
    
    # Step 4: Construct local basis
    # Find a vector not parallel to omega_i [G]
    if abs(omega_i[0]) < 0.9:
        t = normalize(cross(omega_i, [1.0, 0.0, 0.0]))
    else:
        t = normalize(cross(omega_i, [0.0, 1.0, 0.0]))
    b = cross(omega_i, t)
    
    # Step 5: Compute local direction
    tx = sin_theta * cos_phi * t[0]
    ty = sin_theta * cos_phi * t[1]
    tz = sin_theta * cos_phi * t[2]
    
    bx = sin_theta * sin_phi * b[0]
    by = sin_theta * sin_phi * b[1]
    bz = sin_theta * sin_phi * b[2]
    
    ox = tx + bx + cos_theta * omega_i[0]
    oy = ty + by + cos_theta * omega_i[1]
    oz = tz + bz + cos_theta * omega_i[2]
    
    # Step 6: Return normalized direction
    return normalize([ox, oy, oz])

def normalize(v):
    len_sq = v[0]**2 + v[1]**2 + v[2]**2
    if len_sq == 0:
        return [0.0, 0.0, 0.0]
    inv_len = 1.0 / math.sqrt(len_sq)
    return [v[0] * inv_len, v[1] * inv_len, v[2] * inv_len]

def cross(a, b):
    return [
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ]
```

## Subtopics

### [Anisotropic Scattering via CVAE Sampling](19952-anisotropic-scattering-via-cvae-sampling.md)
This method uses a Conditional Variational Autoencoder (CVAE) to predict the statistical distribution of the cosine of the scattering angle, $\cos(\theta)$, for bypassed path sections in sphere-tracing [G]. It solves the problem of efficiently sampling scattering directions in anisotropic media by learning the complex multi-scattering statistics rather than relying on analytic approximations or uniform sampling [G]. It differs from its parent, [Anisotropic Scattering via Importance Sampling](4770-anisotropic-scattering-via-importance-sampling.md), by replacing explicit importance sampling calculations with a learned probabilistic model that captures the non-trivial dependencies between extinction, anisotropy, and scattering angles [G].

### Importance Sampling Strategy
Split secondary samples evenly between diffuse color (due to $f_{\text{diffuse}}$) and specular color (due to $f_{\text{specular}}$) [S2]. For diffuse color, use multiple importance sampling with half the samples from an occlusion-aware importance sampler and half from cosine-weighted hemisphere sampling [S2]. For specular color, importance sample according to the distribution function D [S2].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample [G]. The computation involves basic arithmetic operations and trigonometric functions [G].
- **Memory Complexity:** $O(1)$ [G]. No additional memory is required beyond the input parameters and random numbers [G].
- **Measured Performance:** Not given in the sources [G].
- **Strengths:** Significantly reduces variance compared to uniform sampling with weighting, leading to cleaner images in anisotropic media [S1, unofficial].
- **Limitations:** Requires the phase function to be analytically invertible (or approximated) [G]. The Henyey-Greenstein model is an approximation and may not capture all physical scattering behaviors [G].
- **When to use:** When rendering scenes with anisotropic participating media and noise reduction is critical [G].
- **When not to use:** When the phase function is complex and cannot be easily sampled, or when isotropic scattering is sufficient [G].

## Background
The technique was implemented in a ray marcher for rendering participating media [S1, unofficial]. The authors initially attempted to use uniform sphere sampling with phase function weighting but encountered artifacts [S1, unofficial]. They then modified the ray marcher to importance sample the scattering direction based on the phase function, specifically using the Henyey-Greenstein model with varying asymmetry parameters $g$ [S1, unofficial].

## Sources
[S1] CS348b Final Project - Rendering Underwater Scenes, http://www.graphics.stanford.edu/courses/cs348b-competition/cs348b-04/underwater/index.html, fetched 2026-10-30 (unofficial)
[S2] Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering, https://doi.org/10.1007/978-3-031-73390-1_2, fetched 2026-10-27
