# Phase Function

Also called: Angular Distribution of Scattering, Scattering Phase Function

## Overview
A phase function describes the angular distribution of light scattering at any point within a participating medium, defining the fraction of incoming light traveling along direction $\omega'$ that is scattered into direction $-\omega$ (towards the eye) [S1, S2, S3, unofficial]. It serves as the volumetric equivalent of a Bidirectional Reflectance Distribution Function (BRDF), simplifying the complex physics of anisotropic scattering into a normalized probability density function [S2, S4, unofficial]. Unlike [Isotropic Phase Function](5147-isotropic-phase-function.md), which scatters light equally in all directions, or [Rayleigh Phase Function](3721-rayleigh-phase-function.md), which models wavelength-dependent scattering by small particles, phase functions generally allow for anisotropic behavior (forward or backward bias) to accurately represent media like clouds, fog, and biological tissue [S1, S3, S4, unofficial].

## How it works
### Inputs and Outputs
*   **Input:** Position $\mathbf{x}$, incident direction $\omega'$ (from light to point), outgoing direction $\omega$ (from point to eye), and optional parameters (e.g., asymmetry factor $g$) [S1, S3, unofficial].
*   **Output:** A scalar value representing the probability density of scattering from $\omega'$ to $\omega$ [S1, unofficial].

### Data Structures
The phase function is typically implemented as a pure function or a class with an `evaluate` method [G]. No persistent state is required unless parameterized (e.g., storing $g$) [G].

### Formulas and Definitions
The phase function $p(\mathbf{x}, \omega, \omega')$ is defined by two fundamental properties:

1.  **Reciprocity:** The scattering probability is symmetric with respect to the direction vectors [S1, S4, unofficial].
    $$ p(\mathbf{x}, \omega, \omega') = p(\mathbf{x}, \omega', \omega) $$
    This allows the function to be written as $p(\theta)$, where $\theta$ is the angle between the vectors [S1, S4, unofficial].

2.  **Normalization:** The integral over the sphere of directions $\mathbb{S}^2$ must equal 1 in the convention used by [S1, unofficial], ensuring that scattering does not create or destroy energy [S1, unofficial]. In the convention used by [S3, unofficial], the normalization condition is $\frac{1}{4\pi} \iint p(\mathbf{x}, \omega, \omega') \, d\omega = 1$, meaning the integral over the sphere equals $4\pi$ [S3, unofficial]. The following implementation follows the [S1, unofficial] convention where $\int p \, d\omega = 1$.

### Common Implementations

#### Isotropic Phase Function
Scatters light equally in all directions [S3, S4, unofficial].
$$ p(\theta) = \frac{1}{4\pi} $$
*   **Parameters:** None.
*   **Use Case:** Baseline model [S1, unofficial].

#### Rayleigh Phase Function
Models scattering by particles much smaller than the wavelength of light (e.g., air molecules) [S4, unofficial].
$$ p(\theta) = \frac{3}{4\pi} \left( \frac{1 + \cos^2\theta}{2} \right) = \frac{3}{8\pi} (1 + \cos^2\theta) $$
*   **Parameters:** None.
*   **Use Case:** Clear atmospheres, sky rendering [S3, S4, unofficial].

#### Henyey-Greenstein Phase Function
A parametric model for anisotropic scattering, widely used for clouds, haze, and tissue [S3, S4, S6, unofficial].
$$ p(\theta) = \frac{1 - g^2}{4\pi (1 + g^2 - 2g \cos\theta)^{3/2}} $$
*   **Parameters:**
    *   $g \in (-1, 1)$: Asymmetry factor.
    *   $g > 0$: Forward scattering.
    *   $g = 0$: Isotropic scattering.
    *   $g < 0$: Backward scattering.
*   **Use Case:** General-purpose anisotropic scattering [S3, S4, S6, unofficial].

#### Cornette and Shanks Phase Function
An alternative to Henyey-Greenstein, often used for real-time cloud rendering [S1, unofficial].
$$ p(\theta) = \frac{3}{4\pi} \frac{(1 - g^2)(1 + \cos^2\theta)}{(1 + g^2 - 2g \cos\theta)^{5/2}} $$
*   **Parameters:** $g \in (-1, 1)$.
*   **Use Case:** Real-time volumetric rendering of clouds and fog [S1, unofficial].

### Pseudocode
The following Python-like pseudocode implements the evaluation of common phase functions [G]. It assumes the convention from [S1, unofficial]: $\omega$ points to the eye, $\omega'$ points to the light.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot_product(v1, v2):
    """Computes the dot product of two 3D vectors."""
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def cosine_angle(v1, v2):
    """Computes cos(theta) between two unit vectors."""
    return dot_product(v1, v2)

def phase_isotropic():
    """Returns the value for isotropic scattering."""
    return 1.0 / (4.0 * math.pi)

def phase_rayleigh(cos_theta):
    """
    Rayleigh phase function.
    Args:
        cos_theta: cos(angle) between incident and outgoing directions.
    Returns:
        Phase function value.
    """
    cos_sq = cos_theta * cos_theta
    return (3.0 / (8.0 * math.pi)) * (1.0 + cos_sq)

def phase_henyey_greenstein(cos_theta, g):
    """
    Henyey-Greenstein phase function.
    Args:
        cos_theta: cos(angle) between incident and outgoing directions.
        g: Asymmetry factor, range (-1, 1).
    Returns:
        Phase function value.
    """
    g_sq = g * g
    denom_sq = 1.0 + g_sq - 2.0 * g * cos_theta
    # Avoid division by zero if denom_sq is extremely small
    if denom_sq < 1e-12:
        denom_sq = 1e-12
    denom = math.pow(denom_sq, 1.5)
    return (1.0 - g_sq) / (4.0 * math.pi * denom)

def phase_cornette_shanks(cos_theta, g):
    """
    Cornette and Shanks phase function.
    Args:
        cos_theta: cos(angle) between incident and outgoing directions.
        g: Asymmetry factor, range (-1, 1).
    Returns:
        Phase function value.
    """
    g_sq = g * g
    cos_sq = cos_theta * cos_theta
    denom_sq = 1.0 + g_sq - 2.0 * g * cos_theta
    if denom_sq < 1e-12:
        denom_sq = 1e-12
    denom = math.pow(denom_sq, 2.5)
    return (3.0 * (1.0 - g_sq) * (1.0 + cos_sq)) / (4.0 * math.pi * denom)

def evaluate_phase_function(name, cos_theta, g=0.0):
    """
    Dispatcher for phase functions.
    Args:
        name: String identifier ('isotropic', 'rayleigh', 'henyey_greenstein', 'cornette_shanks').
        cos_theta: Cosine of the angle between light and view directions.
        g: Asymmetry parameter (used for anisotropic functions).
    Returns:
        Phase function value.
    """
    if name == 'isotropic':
        return phase_isotropic()
    elif name == 'rayleigh':
        return phase_rayleigh(cos_theta)
    elif name == 'henyey_greenstein':
        return phase_henyey_greenstein(cos_theta, g)
    elif name == 'cornette_shanks':
        return phase_cornette_shanks(cos_theta, g)
    else:
        raise ValueError(f"Unknown phase function: {name}")
```

### Parameters and Typical Values
*   **Asymmetry Factor ($g$):**
    *   $g = 0$: Isotropic.
    *   $g \approx 0.6 - 0.8$: Typical for water droplets in clouds (strong forward scattering) [S3, S4, unofficial].
    *   $g \approx -0.3$: Backward scattering (e.g., some biological tissues) [S4, unofficial].
*   **Wavelength:** Rayleigh scattering is strongly wavelength-dependent ($\propto \lambda^{-4}$), while Mie/Henyey-Greenstein are generally wavelength-independent in simple models [S4, S6, unofficial].

### Edge Cases and Pitfalls
1.  **Vector Convention:** The most common implementation error is incorrect vector orientation [S1, unofficial]. The standard convention (used in [S1, unofficial] and [S3, unofficial]) defines $\omega$ as pointing *from* the scattering point *to* the eye, and $\omega'$ as pointing *from* the scattering point *to* the light source. If your engine stores light directions as "light to point" and view directions as "point to eye", you must negate the light direction before computing the dot product [S1, unofficial].
2.  **Singularity:** For Henyey-Greenstein, if $g \to 1$ and $\cos\theta \to 1$, the denominator approaches zero [G]. In practice, clamp the denominator or handle the delta-function limit if $g=1$ is required (though $g$ is typically strictly $<1$) [S3, unofficial].
3.  **Normalization:** Ensure the chosen phase function matches the normalization convention of the rest of the rendering equation [G]. If the rendering equation uses a $1/4\pi$ factor in the in-scattering integral, the phase function should integrate to $4\pi$ [S3, unofficial]. If the rendering equation does not use this factor, the phase function should integrate to 1 [S1, unofficial].

## Subtopics

### [Henyey-Greenstein Phase Function](1010-henyey-greenstein-phase-function.md)
The Henyey-Greenstein (HG) phase function is a parametric model for the angular distribution of light scattering in participating media, controlled by a single asymmetry parameter $g$. It solves the problem of efficiently approximating complex, anisotropic scattering (such as that caused by dust, water droplets, or biological tissue) with a closed-form expression that is easy to fit to measured data and simple to sample. Unlike the [Isotropic Phase Function](5147-isotropic-phase-function.md), which scatters light equally in all directions, or the [Rayleigh Phase Function](3721-rayleigh-phase-function.md), which is wavelength-dependent and symmetric, the HG function biases scattering toward the forward direction ($g > 0$) or backward direction ($g < 0$). It is widely used in production rendering for clouds and haze because it provides a good fit for real-world data while remaining computationally inexpensive.

### [Cornette and Shanks Phase Function](1710-cornette-and-shanks-phase-function.md)
The Cornette and Shanks phase function is an anisotropic scattering model used to approximate Mie scattering in participating media, specifically designed to produce a realistic forward-scattering halo. It is distinguished from the Henyey-Greenstein phase function by its specific algebraic form which includes a $(1 + \mu^2)$ term, providing a different angular distribution profile for the same asymmetry parameter $g$. It is commonly used in real-time volumetric rendering of clouds and fog.

### [Rayleigh Phase Function](3721-rayleigh-phase-function.md)
The Rayleigh Phase Function models the angular distribution of light scattered by particles much smaller than the wavelength of light, such as air molecules. It serves as a more physically accurate alternative to isotropic scattering for clear atmospheres and fog. Unlike the Henyey-Greenstein function, which is a parametric approximation, the Rayleigh function is derived from dipole radiation theory and exhibits a distinct double-lobe structure with peaks in the forward and backward directions and a null at 90 degrees.

### [Phase Function Interface](5117-phase-function-interface.md)
The Phase Function Interface defines the abstract contract for phase functions in the pbrt rendering system, requiring implementations to evaluate the scattering probability density and sample new scattering directions. It distinguishes itself from sibling implementations by enforcing a specific direction convention where both incident and outgoing vectors point away from the scattering point, differing from standard scattering literature.

### [Isotropic Phase Function](5147-isotropic-phase-function.md)
The Isotropic Phase Function models light scattering in a participating medium where the probability of scattering into any direction is uniform, independent of the incoming light direction. It serves as the baseline symmetric scattering model, contrasting with anisotropic variants like the [Henyey-Greenstein Phase Function](1010-henyey-greenstein-phase-function.md) which bias scattering forward or backward. While computationally trivial, it is physically unrealistic for most dense media such as clouds, which exhibit strong directional dependence.

### [In-scattering Model](5367-in-scattering-model.md)
In-scattering is the phenomenon where light is scattered from other directions back into the viewing direction as it travels through a participating medium. It represents the "light gained" component of radiative transfer, contrasting with out-scattering and absorption which constitute "light lost". While the [Phase Function](3111-phase-function.md) defines the angular distribution of scattering events, the In-scattering Model quantifies the accumulation of this scattered radiance along a ray, attenuated by the medium's extinction.

### Lambertian Phase Function (Geometric Optics)
A simpler phase function derived by geometric optics for a spherical particle much larger than the light wavelength, scattering diffusely by Lambert's law [S5, unofficial].
$$ p(\boldsymbol{\omega}, \boldsymbol{\omega}') = \frac{8}{3\pi} (\sin \alpha + (\pi - \alpha) \cos \alpha) $$
where $\alpha$ is the angle between directions [S5, unofficial].

### Composite Medium Definition
A method to define participating media by summing multiple phase terms, each with its own density, phase function, and absorption, to produce a composite medium [S6, unofficial].
*   **Rayleigh Phase Function:** $\rho(\theta) = \frac{1 + \cos^2(\theta)}{16\pi}$ [S6, unofficial].
*   **Mie-Hazy Phase Function:** $\rho(\theta) = \frac{1}{4\pi} \frac{1 + \cos^2(\theta)}{2 + 2\cos^2(\theta)}$ [S6, unofficial].
*   **Mie-Murky Phase Function:** $\rho(\theta) = \frac{1}{4\pi} \left( \frac{1 + \cos^2(\theta)}{2 + 2\cos^2(\theta)} \right)^2$ [S6, unofficial].
Parameters include Density (optical depth per channel), Phase Function (directional distribution), Phase Parameters (eccentricity $g$), and Absorption (optical depth) [S6, unofficial].

### Scattering Asymmetry Factor
A single quantity describing the shape of the phase function, defined as the average cosine on the scattering angle $\theta$, assuming particles have random, uncorrelated orientations [S7, unofficial].
$$ g = \int_{\Omega_{4\pi}} f_p(\theta) \cos \theta \, d\boldsymbol{\omega}' $$
The value of $g$ is in the range $[-1, 1]$. $g > 0$ favors forward scattering; negative values favor backscattering [S7, unofficial].

### Scattering Part of Emission
The scattering contribution to the emission coefficient $j$ is calculated by integrating the incoming radiance over all directions, weighted by the scattering coefficient $\sigma$ and the phase function $p$ [S3, unofficial].
$$ j(\mathbf{x}, \mathbf{n}, \nu) = \frac{1}{4\pi} \iint \sigma(\mathbf{x}, \mathbf{n}', \nu') p(\mathbf{x}, \mathbf{n}', \mathbf{n}, \nu', \nu) I(\mathbf{x}, \mathbf{n}', \nu) \, d\Omega' \, d\nu' $$
This term is part of the total emission coefficient $\eta = q + j$, where $q$ is true emission [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per evaluation [G]. The Henyey-Greenstein and Rayleigh functions involve a few arithmetic operations and a power function [G].
*   **Memory Complexity:** $O(1)$ if parameters are stored; $O(N)$ if precomputed lookup tables are used for sampling [G].
*   **Strengths:** Simple to implement; computationally inexpensive; physically plausible for many media (especially HG for clouds) [G].
*   **Limitations:** Henyey-Greenstein is an empirical fit and may not accurately represent all real-world scattering profiles (e.g., it cannot capture sharp peaks as well as Cornette-Shanks or measured data) [G]. It does not account for polarization [G].
*   **When to use:** Use Henyey-Greenstein for general-purpose anisotropic scattering (clouds, fog) [G]. Use Rayleigh for atmospheric sky scattering [G]. Use Isotropic only for simple approximations or debugging [G].

## Background
The concept of the phase function originates from radiative transfer theory in physics and astrophysics [S3, unofficial]. In computer graphics, it was adopted to simplify the complex physics of light scattering in participating media. The Henyey-Greenstein function was originally developed by Henyey and Greenstein in 1941 for neutron scattering [S3, unofficial]. The Rayleigh phase function is derived from classical electromagnetism (dipole radiation) [S3, S4, unofficial].

## Sources
[S1] From the Radiative Transfer Equation to the Volume Rendering Equation, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-summary-equations.html, fetched 2026-10-25 (unofficial)
[S2] Volumetric rendering fundamental concepts and terminology, https://computergraphics.stackexchange.com/questions/145/volumetric-rendering-fundamental-concepts-and-terminology, fetched 2026-10-27 (unofficial)
[S3] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S4] Volume Rendering Volume Rendering, https://docslib.org/doc/1400821/volume-rendering, fetched 2026-10-28 (unofficial)
[S5] [PDF] Optical Models for Direct Volume Rendering - Duke Computer Science, https://courses.cs.duke.edu/spring03/cps296.8/papers/max95opticalModelsForDirectVolumeRendering.pdf, fetched 2026-10-26 (unofficial)
[S6] Volumetric Light Scattering in Fallout 4, https://www.scribd.com/document/748135006/Fast-Flexible-Physically-Based-Volumetric-Light-Scattering, fetched 2026-10-29 (unofficial)
[S7] PDF Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
