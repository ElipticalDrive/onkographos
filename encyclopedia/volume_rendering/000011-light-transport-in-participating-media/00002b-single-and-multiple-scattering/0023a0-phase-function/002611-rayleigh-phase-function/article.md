# Rayleigh Phase Function

Also called: Rayleigh Scattering Phase Function, RayleighSphere, Simple Rayleigh scattering

## Overview
The Rayleigh Phase Function models the angular distribution of light scattered by particles much smaller than the wavelength of light, such as air molecules [S2, S3, unofficial]. It serves as a more physically accurate alternative to isotropic scattering for clear atmospheres and fog [S2, unofficial]. Unlike the Henyey-Greenstein function, which is a parametric approximation, the Rayleigh function is derived from dipole radiation theory and exhibits a distinct double-lobe structure with peaks in the forward and backward directions and a null at 90 degrees [S3, S4, unofficial].

## How it works
**Inputs and Outputs:** Incident direction $\omega_i$, random samples $s_0, s_1 \in [0,1]$ for sampling [S2, S3, unofficial]. Outputs the sampled scattered direction $\omega'$ or the probability density $p(\omega')$ [S3, unofficial].
**Data Structures:** `RayleighSphere` PDF variant containing `incident: Vector3` representing the direction light came from ($-\omega_i$) [S3, unofficial]. `Rayleigh` material containing `reflectance_texture: Arc<dyn Texture>` (albedo color) and `emittance_texture: Arc<dyn Texture>` (always `SolidColor::BLACK`) [S3, unofficial].
**Numbered Steps:**
1. Sample azimuth $\phi$ uniformly on $[0, 2\pi]$ [S3, unofficial].
2. Sample $\cos \theta$ using the inverse CDF of $1 + \cos^2 \theta$ by solving the cubic equation $\cos^3 \theta + 3\cos \theta + 4(1 - 2\xi) = 0$ for $\cos \theta$, where $\xi = s_0$ is a uniform random variable in $[0,1]$ [S3, unofficial].
3. Compute the real solution using Cardano's formula: $u = \sqrt[3]{b + \sqrt{b^2 + a^3}}$, where $a=1$ and $b = 4s_0 - 2$ [S2, S3, unofficial].
4. Build an orthonormal basis around the incident direction. Compute the local direction from $\cos \theta$ and $\phi$. Transform to world space [S3, unofficial].
**Formulas:** The phase function depends on the scattering angle $\theta$, defined as the angle between the incident direction $\omega_i$ and the scattered direction $\omega'$ [S4, unofficial]. The cosine of the scattering angle is $\cos \theta = \omega_i \cdot \omega'$ [S3, unofficial]. The normalized phase function is $p(\cos \theta) = \frac{3}{16\pi} (1 + \cos^2 \theta)$ [S3, unofficial]. This integrates to 1 over the sphere [S3, unofficial].
**Parameters:** Normalization constant is $\frac{3}{16\pi}$ [S3, unofficial].
**Edge Cases and Pitfalls:** Volume scattering uses $\int p(\omega') L(\omega') d\omega'$ without a cosine term, so the PDF path must use 1.0 for the phase function cosine term [S3, unofficial]. The cubic solver returns a value that the source validates with `assert(-1.0f < cosine && cosine <= 1.0f)` rather than clamping [S2, unofficial]. For spectrally-varying density in constant volumes, sample distance using the maximum $\sigma$ across all hero wavelengths to avoid bias, then apply per-wavelength transmittance weighting [S3, unofficial]. Wavelength-dependent scattering coefficient follows $\sigma_s(\lambda) = \sigma_s(\lambda_0) \times (\lambda_0 / \lambda)^4$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def normalize(v):
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/length, v[1]/length, v[2]/length)

def cardano_formula(a, b):
    """Computes the real solution for x^3 + 3*a*x + 2*b = 0.
    Returns u directly as per source implementation [S2, unofficial]."""
    val = b + math.sqrt(b*b + a*a*a)
    u = math.pow(val, 1.0/3.0)
    return u

def sample_rayleigh_phase(incident, s):
    """Samples a scattered direction given the incident direction."""
    phi = 2.0 * math.pi * s[1]
    cos_theta = cardano_formula(1.0, 4.0 * s[0] - 2.0)
    # Source uses assert(-1.0 < cosine && cosine <= 1.0) rather than clamping [S2, unofficial]
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    if abs(incident[1]) < 0.999:
        up = (0.0, 1.0, 0.0)
    else:
        up = (1.0, 0.0, 0.0)
    tangent = normalize(cross(incident, up))
    bitangent = cross(incident, tangent)
    local_dir = (sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta)
    scattered_dir = (
        tangent[0]*local_dir[0] + bitangent[0]*local_dir[1] + incident[0]*local_dir[2],
        tangent[1]*local_dir[0] + bitangent[1]*local_dir[1] + incident[1]*local_dir[2],
        tangent[2]*local_dir[0] + bitangent[2]*local_dir[1] + incident[2]*local_dir[2]
    )
    return scattered_dir

def evaluate_rayleigh_phase(incident, scattered):
    """Evaluates the PDF of the Rayleigh phase function."""
    cos_theta = dot(incident, scattered)
    return (3.0 / (16.0 * math.pi)) * (1.0 + cos_theta * cos_theta)

def rayleigh_brdf(incident, scattered, albedo):
    """Computes the BRDF value for Rayleigh scattering."""
    cos_theta = dot(incident, scattered)
    return albedo * (3.0 / (16.0 * math.pi)) * (1.0 + cos_theta * cos_theta)
```

## Subtopics

### [Classical Phase Function Coefficient Calculation](13683-classical-phase-function-coefficient-calculation.md)
Computes coefficients for classical phase functions including Rayleigh.

## Operating characteristics
- **Time Complexity:** Sampling is $O(1)$ involving a few trigonometric and cubic root operations [S2, S3, unofficial]. Evaluation is $O(1)$ [S3, unofficial].
- **Memory Complexity:** $O(1)$ for the phase function state (only the incident direction needs to be stored in the PDF struct) [S3, unofficial].
- **Performance:** Rejection sampling offers a simpler implementation with a 75% acceptance rate, which may be faster than the cubic root calculation on some hardware, but inverse CDF is deterministic and exact [S3, unofficial].
- **Strengths:** Physically accurate for molecular scattering; produces the "silver lining" effect in clouds and atmospheric haze [S4, unofficial].
- **Limitations:** Only valid for particles much smaller than the wavelength (Rayleigh regime). Does not account for polarization (uses unpolarized average) [S3, unofficial].

## Background
The Rayleigh phase function is derived from the theory of dipole radiation scattering, originally described by Lord Rayleigh [S3, unofficial]. It is used in atmospheric scattering and volume rendering to simulate anisotropic scattering effects, specifically the "silver lining" effect when viewing into the sun [S4, unofficial]. It was added to renderers like Appleseed to provide a more physically accurate alternative to isotropic scattering for media with small particles [S2, unofficial].

## Sources
[S1] nff747/volumetric-clouds-wgsl, https://github.com/nff747/volumetric-clouds-wgsl, fetched 2026-10-27 (unofficial)
[S2] Refactor volumes, add Rayleigh phase function, fix some bugs, https://github.com/appleseedhq/appleseed/pull/2382, fetched 2026-10-27 (unofficial)
[S3] Add Rayleigh scattering phase function (importance-sampling compatible), https://github.com/paulwrubel/luxide/issues/175, fetched 2026-10-28 (unofficial)
[S4] Real-Time Cloud Rendering, https://www.cs.unc.edu/techreports/01-005.pdf, fetched 2026-10-28 (unofficial)
