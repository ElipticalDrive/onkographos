# Henyey-Greenstein Phase Function

Also called: HG Phase Function, HG function, HG model, Henyey-Greenstein

## Overview
The Henyey-Greenstein (HG) phase function is a parametric model for the angular distribution of light scattering in participating media, controlled by a single asymmetry parameter $g$ [S2, S15, unofficial][S23]. It solves the problem of efficiently approximating complex, anisotropic scattering (such as that caused by dust, water droplets, or biological tissue) with a closed-form expression that is easy to fit to measured data and simple to sample [S23][S29, S34, unofficial]. Unlike the [Isotropic Phase Function](5147-isotropic-phase-function.md), which scatters light equally in all directions, or the [Rayleigh Phase Function](3721-rayleigh-phase-function.md), which is wavelength-dependent and symmetric, the HG function biases scattering toward the forward direction ($g > 0$) or backward direction ($g < 0$) [S2, S14, S40, unofficial]. It is widely used in production rendering for clouds and haze because it provides a good fit for real-world data while remaining computationally inexpensive [S1, S28, unofficial].

## How it works
**Inputs:**
- $g$: The asymmetry parameter, a float in the range $(-1, 1)$ [S2, S14, unofficial].
- $\omega_i$: The incoming light direction (unit vector) [S15, unofficial][S25].
- $\omega_o$: The outgoing view direction (unit vector) [S15, unofficial][S25].
- $u$: Two uniform random numbers in $[0, 1]$ for sampling [S15, unofficial][S25].

**Outputs:**
- $p(\omega_i, \omega_o)$: The phase function value (probability density) [S15, unofficial].
- $\omega_s$: The sampled outgoing scattering direction (unit vector) [S15, unofficial][S25].

**Data Structures:**
The implementation typically stores $g$ as a constant member variable of a `HenyeyGreenstein` class, which inherits from a generic `PhaseFunction` interface [S23][S41, unofficial]. The class provides two methods: one for evaluation (`p`) and one for sampling (`Sample_p`) [S23][S41, unofficial].

**Formulas:**
The phase function value is defined as [S2, S15, S28, unofficial]:
$$
p(\omega_i, \omega_o) = \frac{1}{4\pi} \frac{1 - g^2}{(1 + g^2 - 2g \cos \theta)^{\frac{3}{2}}}
$$
where $\cos \theta = \omega_i \cdot \omega_o$ is the dot product of the incoming and outgoing directions [S15, S28, unofficial]. The parameter $g$ is the average cosine of the scattering angle, defined as [S31, S37, unofficial]:
$$
g = \int_{S^2} p(\cos \theta) \cos \theta \, d\omega
$$

**Sampling Algorithm:**
To importance sample the HG phase function, the cosine of the scattering angle $\cos \theta$ is computed using the inverse cumulative distribution function (CDF) [S16, S37, unofficial].

1.  Generate two uniform random numbers $u_0, u_1 \in [0, 1]$ [S15, unofficial][S25].
2.  Compute $\cos \theta$:
    -   If $|g| < \epsilon$ (typically $\epsilon = 10^{-3}$), the distribution is effectively isotropic:
        $$ \cos \theta = 1 - 2u_0 $$
    -   Otherwise:
        $$ \text{sqr} = \frac{1 - g^2}{1 - g + 2g u_0} $$
        $$ \cos \theta = \frac{1 + g^2 - \text{sqr}^2}{2g} $$
3.  Compute $\sin \theta$:
    $$ \sin \theta = \sqrt{\max(0, 1 - \cos^2 \theta)} $$
4.  Compute the azimuthal angle:
    $$ \phi = 2\pi u_1 $$
5.  Construct an orthonormal basis $(t, b, \hat{v})$ where $\hat{v} = -\omega_i$ (or $\omega_i$, depending on convention; the scattering angle is between the vectors, so the basis aligns with the incoming direction) [S15, S16, unofficial]. A robust way to construct $t$ and $b$ from $\hat{v}$ is [S7, unofficial]:
    -   Let $w = \hat{v}$.
    -   Let $helper = (0, 1, 0)$ if $|w.x| > 0.9$, else $(1, 0, 0)$.
    -   $t = \text{normalize}(w \times helper)$.
    -   $b = w \times t$.
6.  Construct the local sampled direction:
    $$ \omega_{local} = t (\sin \theta \cos \phi) + b (\sin \theta \sin \phi) + w (\cos \theta) $$
7.  The sampled outgoing direction is $\omega_s = \omega_{local}$ (if $w = -\omega_i$) or transformed accordingly to match the global coordinate system [S15, S16, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def heney_greenstein_phase(cos_theta, g):
    """
    Evaluates the Henyey-Greenstein phase function.
    :param cos_theta: Dot product of incoming and outgoing directions.
    :param g: Asymmetry parameter (-1 < g < 1).
    :return: Phase function value.
    """
    g_sq = g * g
    denom = 1.0 + g_sq - 2.0 * g * cos_theta
    # Clamp denominator to avoid division by zero if g=1 and cos_theta=1
    denom = max(denom, 1e-6)
    return (1.0 - g_sq) / (4.0 * math.pi * (denom ** 1.5))

def sample_heney_greenstein(incoming_dir, u0, u1, g):
    """
    Samples a new direction based on the Henyey-Greenstein phase function.
    :param incoming_dir: Unit vector of incoming light/view direction.
    :param u0: First uniform random number [0, 1].
    :param u1: Second uniform random number [0, 1].
    :param g: Asymmetry parameter.
    :return: Sampled outgoing direction (unit vector).
    """
    EPSILON = 1e-3
    
    if abs(g) < EPSILON:
        cos_theta = 1.0 - 2.0 * u0
    else:
        sqr_term = (1.0 - g * g) / (1.0 - g + 2.0 * g * u0)
        cos_theta = (1.0 + g * g - sqr_term * sqr_term) / (2.0 * g)
        
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    phi = 2.0 * math.pi * u1
    
    # Construct orthonormal basis with z-axis aligned with incoming_dir
    # Helper vector to avoid cross product with parallel vectors
    if abs(incoming_dir.x) > 0.9:
        helper = (0.0, 1.0, 0.0)
    else:
        helper = (1.0, 0.0, 0.0)
        
    # Cross product helper x incoming_dir
    tx = helper[1] * incoming_dir[2] - helper[2] * incoming_dir[1]
    ty = helper[2] * incoming_dir[0] - helper[0] * incoming_dir[2]
    tz = helper[0] * incoming_dir[1] - helper[1] * incoming_dir[0]
    
    len_sq = tx*tx + ty*ty + tz*tz
    inv_len = 1.0 / math.sqrt(len_sq)
    t = (tx * inv_len, ty * inv_len, tz * inv_len)
    
    # b = incoming_dir x t
    bx = incoming_dir[1] * t[2] - incoming_dir[2] * t[1]
    by = incoming_dir[2] * t[0] - incoming_dir[0] * t[2]
    bz = incoming_dir[0] * t[1] - incoming_dir[1] * t[0]
    
    # Local direction: t * sin_theta * cos(phi) + b * sin_theta * sin(phi) + incoming_dir * cos_theta
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)
    
    sin_theta_cos_phi = sin_theta * cos_phi
    sin_theta_sin_phi = sin_theta * sin_phi
    
    out_x = t[0] * sin_theta_cos_phi + bx * sin_theta_sin_phi + incoming_dir[0] * cos_theta
    out_y = t[1] * sin_theta_cos_phi + by * sin_theta_sin_phi + incoming_dir[1] * cos_theta
    out_z = t[2] * sin_theta_cos_phi + bz * sin_theta_sin_phi + incoming_dir[2] * cos_theta
    
    return (out_x, out_y, out_z)
```

**Edge Cases and Pitfalls:**
-   **Division by Zero:** If $g \to 1$ and $\cos \theta \to 1$, the denominator approaches zero. A small epsilon clamp (e.g., $10^{-6}$) should be applied to the denominator [S20, S30, unofficial].
-   **Floating Point Precision:** When computing $\sin \theta$, ensure the argument to `sqrt` is non-negative using `max(0, ...)` to handle floating-point errors where $\cos^2 \theta$ slightly exceeds 1 [S7, S15, unofficial].
-   **Near-Isotropic Sampling:** When $|g|$ is very small, the standard sampling formula can become numerically unstable. A threshold (e.g., $10^{-3}$) should be used to switch to uniform spherical sampling [S7, S15, unofficial][S25].
-   **Physical Limitations:** The HG function cannot model physical effects like the "fog bow" or "glory" (bright spot directly opposite the sun), which are present in more accurate Mie scattering models [S1, S38, unofficial].

## Subtopics

### [Schlick Approximation](1442-schlick-approximation.md)
The Schlick Approximation is an empirical phase function that provides a faster computational alternative to the Henyey-Greenstein phase function by avoiding the need to compute a square root. It approximates the angular scattering distribution of participating media while maintaining energy conservation.

### [Multiple Octaves Phase Function](4939-multiple-octaves-phase-function.md)
The Multiple Octaves Phase Function is a composite scattering model that layers multiple Henyey-Greenstein (HG) lobes with decaying asymmetry parameters and weights to approximate complex, multi-lobed scattering distributions. It extends the single-parameter HG model by using a fixed sequence of octaves to capture both forward and backward scattering characteristics for artistic volumetric effects.

### [Low-Albedo Illumination Model for Gases](12266-low-albedo-illumination-model-for-gases.md)
The Low-Albedo Illumination Model for Gases is a rendering technique for visualizing three-dimensional gaseous volumes in Computational Fluid Dynamics (CFD) visualization. It addresses the problem of making subtle density variations visible in low-scattering media by increasing contrast and accurately displaying shadows cast by the gas. It is distinguished from its parent, the [Henyey-Greenstein Phase Function](1010-henyey-greenstein-phase-function.md), by its specific application to low-albedo scenarios and its integration of a fast, table-based volume shadowing technique. It operates alongside sibling models such as the [Schlick Approximation](1442-schlick-approximation.md), [Multiple Octaves Phase Function](4939-multiple-octaves-phase-function.md), [HG-Draine Blend Mie Approximation](10011-hg-draine-blend-mie-approximation.md), [Jendersie-d’Eon Phase Function](10716-jendersie-d-eon-phase-function.md), and [Exponential Phase Function](18395-exponential-phase-function.md).

### [Exponential Phase Function](18395-exponential-phase-function.md)
The Exponential Phase Function is a parametric model for light scattering in participating media that guarantees non-negative values by construction, solving the instability issues of standard polynomial phase functions in inverse rendering. It differs from standard polynomial phase functions by exponentiating a polynomial sum rather than using a linear combination, which avoids negative values and local minima during optimization.

### [Small Angle Approximation with Gaussian Phase Function](24371-small-angle-approximation-with-gaussian-phase-function.md)
This method approximates light transport in participating media where the phase function is sharply peaked in the forward scattering direction. It models the phase function transform as a Gaussian and uses perturbation theory with a small parameter $\mu$ to simplify the path integral, allowing for efficient evaluation of multiple scattering contributions. It sets itself apart from the parent [Henyey-Greenstein Phase Function](1010-henyey-greenstein-phase-function.md) by providing an analytical approximation for the path integral rather than just a sampling distribution, and differs from [Schlick Approximation](1442-schlick-approximation.md) by focusing on the small-angle limit rather than a general algebraic fit.

### [Mie Scattering Approximations](24389-mie-scattering-approximations.md)
Mie scattering approximations model the angular distribution of light scattered by spherical particles like water droplets in fog and clouds [G]. They address the computational cost of rigorous Lorenz-Mie theory and the lack of analytic sampling in simpler models [G]. This family focuses on approximating the sharp forward-scattering lobe using either analytic blends of simpler phase functions or precomputed textures for real-time evaluation [G].

### Volume Phase Feature Calculation
Calculation of phase features for template points, integrating the phase function over the solid angle of the template point volume to account for its finite size [S5, unofficial]. The phase value of a template point $s_i$ relative to a medium particle $p$ is $f_i = f^*(\omega, s_i - p) \cdot f^*(s_i - p, l)$, where $f^*$ is the volume phase function integrated over the solid angle $\Omega$ projected from the template point [S5, unofficial].

### Gegenbauer Phase Function
A phase function model activated when 'Define phase function using Gegenbauer formula' is selected, utilizing an additional alpha coefficient [S24]. The alpha coefficient ($a$) is an additional mathematical parameter of the anisotropy factor integrated in the Gegenbauer formula, used to find the best fit of real scattering measurements which can vary according to wavelengths [S24]. It is referenced in 'Approximate two-parameter phase function for light scattering' by L. O. Reynolds and N. J. McCormick [S24]. The Henyey-Greenstein model is a specific case of the Gegenbauer model where the alpha coefficient $a = 0.5$ [S24].

### Forward-Only Henyey-Greenstein
A variant of the HG function that integrates to unity over the forward hemisphere $[0, 1]$ [S42]. The formula is $f_{HGF}(\mu) = -\frac{(-1+g)g\sqrt{1+g^2}}{(-1+g+\sqrt{1+g^2})(1+g^2-2g\mu)^{3/2}}$ [S42]. Sampling requires computing helper variables $y = \sqrt{1+g^2}$ and $z = 4g + 2\xi^2g - 3(1+y) - (-3+g)g(-g+y)$ to determine $\mu$ via the inverse CDF [S42].

### Anisotropic Scattering
A rendering property where light scattering depends on the angle between incident and outgoing directions, making the medium look different from different viewing angles [S43, unofficial]. This is the general category to which HG belongs, with the anisotropy parameter $g$ being the primary configurable value [S43, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
-   **Evaluation:** $O(1)$ time and memory. The formula involves a few arithmetic operations and a power function [S1, S28, unofficial].
-   **Sampling:** $O(1)$ time and memory. Requires generating two random numbers and basic trigonometric/vector operations [S7, S15, unofficial].

**Measured Performance:**
-   The HG function is considered "quick to compute" and is widely used in production movie rendering and real-time applications because of its simplicity [S1, S28, unofficial].
-   It is significantly faster than rigorous Mie scattering calculations, which require complex series expansions or precomputed look-up tables [S1, S11, unofficial].

**Scaling:**
-   The computational cost does not scale with scene complexity, only with the number of scattering events evaluated [S1, unofficial].

**Strengths and Limitations:**
-   **Strengths:** Simple to implement, easy to sample, energy-conserving, and provides a good fit for many real-world media like clouds, haze, and dust [S1, unofficial][S23][S28, unofficial].
-   **Limitations:** It is an empirical approximation and cannot capture physical features like the glory or fog bow [S1, S38, unofficial]. It uses a single parameter $g$, which may not accurately represent media with complex, multi-modal scattering distributions (though this can be mitigated by combining multiple HG lobes, i.e., the Multiple Octaves Phase Function) [S1, S5, unofficial].

**When to Use:**
-   Use for general-purpose volumetric rendering of clouds, fog, smoke, and biological tissue where performance is critical and high-fidelity Mie effects are not required [S1, S28, S36, unofficial].
-   Use when a simple, single-parameter control for anisotropy is desired [S23].

**When Not to Use:**
-   Do not use if accurate simulation of optical phenomena like glories or fog bows is required [S1, unofficial].
-   Do not use for media with highly complex, multi-lobed scattering patterns unless combined with other models (e.g., Multiple Octaves) [S1, unofficial].

## Background
The Henyey-Greenstein phase function was introduced by L.C. Henyey and J.L. Greenstein in 1941 in the paper "Diffuse radiation in the galaxy," published in the *Astrophysical Journal* (Vol. 93, pp. 70-83) [S2, unofficial][S23, S33]. It was originally designed to model the scattering of light by intergalactic dust [S2, S34, unofficial]. Due to its simplicity and ease of fitting to measured data, it has been widely adopted in computer graphics for simulating various participating media, including clouds, haze, and skin [S2, S28, S36, unofficial]. It is a specific case of the more general Gegenbauer phase function where the alpha coefficient is 0.5 [S24].

## Sources
[S1] "Volume Rendering for Developers" Group Read Part 1 [2023-03-30], https://www.youtube.com/watch?v=mZzMVD4LQvk, fetched 2026-10-26 (unofficial)
[S2] From the Radiative Transfer Equation to the Volume Rendering Equation, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-summary-equations.html, fetched 2026-10-25 (unofficial)
[S3] Acquiring non-parametric scattering phase function from a single image, https://doi.org/10.1007/s41095-018-0122-z, fetched 2026-10-26
[S4] rokcej/volumetric-ray-casting, https://github.com/rokcej/volumetric-ray-casting, fetched 2026-10-26 (unofficial)
[S5] A real-time rendering method for high albedo anisotropic materials with multiple scattering, https://doi.org/10.48550/arxiv.2401.14051, fetched 2026-10-26 (unofficial)
[S6] l0exy1h/VolumetricPathTracing-public, https://github.com/l0exy1h/VolumetricPathTracing-public, fetched 2026-10-26 (unofficial)
[S7] TakTikFR/Volumetric-Path-Tracing, https://github.com/TakTikFR/Volumetric-Path-Tracing, fetched 2026-10-26 (unofficial)
[S8] Shibodd/volume_path_tracer, https://github.com/Shibodd/volume_path_tracer, fetched 2026-10-26 (unofficial)
[S9] Double- and Multiple-scattering Effects in Translucent Materials, https://doi.org/10.1109/MCG.2013.19, fetched 2026-10-26
[S10] tzhazuma/Fluid_simulation, https://github.com/tzhazuma/Fluid_simulation, fetched 2026-10-26 (unofficial)
[S11] [PDF] Optical Models for Direct Volume Rendering - Duke Computer Science, https://courses.cs.duke.edu/spring03/cps296.8/papers/max95opticalModelsForDirectVolumeRendering.pdf, fetched 2026-10-26 (unofficial)
[S12] Volumetric rendering fundamental concepts and terminology, https://computergraphics.stackexchange.com/questions/145/volumetric-rendering-fundamental-concepts-and-terminology, fetched 2026-10-27 (unofficial)
[S13] Not understanding the lighting equation for volumetric cloud rendering, https://computergraphics.stackexchange.com/questions/7497/not-understanding-the-lighting-equation-for-volumetric-cloud-rendering, fetched 2026-10-27 (unofficial)
[S14] [Graphics] Volume Rendering - GitHub Pages, https://leeyngdo.github.io/blog/computer-graphics/2024-03-28-volume-rendering/, fetched 2026-10-27 (unofficial)
[S15] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S16] Volumetric Rendering using Path Tracing, https://zydak.github.io/Clouds/index.html, fetched 2026-10-27 (unofficial)
[S17] PDF Volumetric Path Tracing, https://jugoodma.github.io/docs/740-paper.pdf, fetched 2026-10-27 (unofficial)
[S18] erickTornero/realtime-volumetric-cloudscapes, https://github.com/erickTornero/realtime-volumetric-cloudscapes, fetched 2026-10-27 (unofficial)
[S19] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
[S20] nff747/volumetric-clouds-wgsl, https://github.com/nff747/volumetric-clouds-wgsl, fetched 2026-10-27 (unofficial)
[S21] ldarnbr/volumetric-cloud-renderer, https://github.com/ldarnbr/volumetric-cloud-renderer, fetched 2026-10-27 (unofficial)
[S22] cgibson/Mr-Voxel, https://github.com/cgibson/Mr-Voxel, fetched 2026-10-27 (unofficial)
[S23] 11.2 Phase Functions - pbr-book.org, https://pbr-book.org/3ed-2018/Volume_Scattering/Phase_Functions, fetched 2026-10-27
[S24] Scattering Phase Function, https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/Optis_UG_LAB/Optis/UG_Lab/scattering_phase_function_162669.html, fetched 2026-10-28
[S25] Light Transport II: Volume Rendering / Sampling Volume Scattering, https://www.pbr-book.org/3ed-2018/Light_Transport_II_Volume_Rendering/Sampling_Volume_Scattering.html, fetched 2026-10-28
[S26] Volume Rendering Volume Rendering, https://docslib.org/doc/1400821/volume-rendering, fetched 2026-10-28 (unofficial)
[S27] Real-time dreamy Cloudscapes with Volumetric Raymarching, https://blog.maximeheckel.com/posts/real-time-cloudscapes-with-volumetric-raymarching/, fetched 2026-10-28 (unofficial)
[S28] Ray Marching: Getting it Right!, https://www.scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers//ray-marching-get-it-right.html, fetched 2026-10-28 (unofficial)
[S29] Volumetric Rendering - Computer Graphics Learning, https://cglearn.eu/pub/advanced-computer-graphics/volumetric-rendering, fetched 2026-10-28 (unofficial)
[S30] On Shaping Light: Real-Time Volumetric Lighting with Post-Processing ..., https://blog.maximeheckel.com/posts/shaping-light-volumetric-lighting-with-post-processing-and-raymarching/, fetched 2026-10-28 (unofficial)
[S31] PDF Lecture 15: Rendering Volumes, Points, and Gaussians, https://gfxcourses.stanford.edu/cs248a/winter25content/media/volumespoints/15_volumespoints.pdf, fetched 2026-10-28 (unofficial)
[S32] Volumetric Lighting (God Rays) — How It Works - Moonjump, https://moonjump.com/game-dev-mechanics-volumetric-lighting-god-rays-how-it-works/, fetched 2026-10-28 (unofficial)
[S33] Introduction to Volumetric Rendering, https://help.maxon.net/c4d/2027/en-us/Content/html/What_is_Volumetric_Rendering.html, fetched 2026-10-29
[S34] Participating media, https://imaging.cs.cmu.edu/15-468/2024_spring/lectures/lecture_12.pdf, fetched 2026-10-29 (unofficial)
[S35] Volumetric Cloud Rendering - Jack Tollenaar, https://www.jacktollenaar.top/articles/clouds.html, fetched 2026-10-29 (unofficial)
[S36] Path Traced Subsurface Scattering Model, https://www.scribd.com/document/965284472/Pixar-Path-Traced-SSS-Paper, fetched 2026-10-29 (unofficial)
[S37] Volume Rendering and Scattering Theory, https://www.scribd.com/document/912805133/02941-Slides-07-Volumes, fetched 2026-10-29 (unofficial)
[S38] ボリュームレンダリングとは？雲から爆発まで, https://www.maxon.net/ja/article/volumetric-rendering?srsltid=AYCX9vK-JecQAKHX24X4ZdtRcP9GsOjvBnGwCqB51LzXFIekQMframwI, fetched 2026-10-30 (unofficial)
[S39] Lighting And Transmittance, https://sergeneren.com/2019/04/26/lighting-and-transmittance/, fetched 2026-10-30 (unofficial)
[S40] GLSL Volumetric Rendering (The Rigorous, Harder Version) · Okdalto, https://okdalto.github.io/en/glsl-volumetric-rendering-rigorous/, fetched 2026-10-30 (unofficial)
[S41] Physically Based Rendering：体积散射 - YangWC's Blog, https://yangwc.com/2020/04/19/VolumeScattering/, fetched 2026-10-30 (unofficial)
[S42] Once‐more scattered next event estimation for volume rendering, https://doi.org/10.1111/cgf.14583, fetched 2026-10-26
[S43] PDF Volumetric Rendering of Particle, https://jysandy.github.io/Sandilya-Jandhyala-Dissertation.pdf, fetched 2026-10-29 (unofficial)
