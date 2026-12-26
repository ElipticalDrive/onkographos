# Emission-Absorption Model

Also called: Absorption and Emission Model, Absorption and Emitter Model, Absorption-emission model, Emission and Absorption Model, Max model, Max's Model, Williams and Max model

## Overview
The Emission-Absorption Model is the foundational optical model for direct volume rendering, computing the final radiance reaching the eye by integrating light emitted by a participating medium along a ray, attenuated by the medium's absorption [S1, S7, S9, unofficial]. It solves the problem of determining visible radiance from a 3D scalar field by modeling the volume as filled with small light-emitting particles that both glow and block light, while completely ignoring scattering to maintain interactivity [S2, S3, S11, unofficial]. Unlike the parent [Emission-only Model](1016-emission-only-model.md), which only adds intensity, this model accounts for occlusion, allowing the distinction of depth order along the ray [S23, unofficial]. It differs from sibling models like [Single Scattering](link) by neglecting light bouncing into the ray from other directions [S20, unofficial], and from [Multiple Scattering](link) by ignoring indirect illumination [S7, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A viewing ray $\mathcal{R}$ parameterized by distance $s$, entering the volume at $s_0$ and exiting at $D$ (or $s_n$). A scalar field $f(\mathbf{x})$ representing the volume data. Transfer functions mapping $f$ to extinction coefficient $\kappa(s)$ (or $\tau(s)$) and source term $q(s)$ (or $g(s)$) [S1, S15, unofficial]. Background radiance $I_0$ at $s_0$ [S9, unofficial].
*   **Output:** Final radiance $I(D)$ or color $C(r)$ at the camera [S1, S11, unofficial].

**Data Structures:**
The volume is typically stored as a 3D grid (voxel array) or a set of particles. For ray casting, samples are taken at discrete intervals $\Delta s$ along the ray. The specific intensity at position $s_k$ depends on the previous position $s_{k-1}$ [S2, S17, unofficial].

**Formulas:**
The continuous integral form of the volume rendering equation is [S2, S10, S14, unofficial]:
$$ I(s) = I(s_0) e^{-\tau(s_0, s)} + \int_{s_0}^{s} q(s') e^{-\tau(s', s)} ds' $$
where:
*   $I(s)$ is the radiance at position $s$.
*   $I(s_0)$ is the incoming radiance (background) at the entry point $s_0$.
*   $q(s')$ is the emission coefficient (source term) at $s'$ [S2, S14, unofficial].
*   $\tau(s_1, s_2)$ is the optical depth between $s_1$ and $s_2$, defined as $\tau(s_1, s_2) = \int_{s_1}^{s_2} \kappa(s) ds$, where $\kappa(s)$ is the extinction (absorption) coefficient [S2, S10, S17, unofficial].
*   $e^{-\tau(s', s)}$ represents the transmittance (transparency) from $s'$ to $s$ [S7, S14, unofficial].

**Discretization:**
The integral is approximated numerically using a Riemann sum by dividing the ray into $n$ segments of length $\Delta s = (D-s_0)/n$ [S8, S9, unofficial]. The iterative solution for intensity at step $k$ is [S10, S17, unofficial]:
$$ I(s_k) = I(s_{k-1}) \vartheta_k + b_k $$
where:
*   $\vartheta_k = e^{-\tau(s_{k-1}, s_k)}$ is the transparency of the segment $[s_{k-1}, s_k]$ [S10, S17, unofficial].
*   $b_k = \int_{s_{k-1}}^{s_k} q(s) e^{-\tau(s, s_k)} ds$ is the emitted brightness contribution of the segment [S10, S17, unofficial].

For constant coefficients within a segment (first-order integration), $\vartheta_k$ and $b_k$ are computed analytically [S12][S17, unofficial]. If the source term $q(s)$ and extinction $\kappa(s)$ are proportional to density $\rho(s)$ (i.e., $q(s) = q_0 \rho(s)$ and $\kappa(s) = \kappa_0 \rho(s)$), the emission term simplifies to [S10, S17, unofficial]:
$$ b_k = \frac{q_0}{\kappa_0} (1 - \vartheta_k) $$
This allows the total intensity to be computed with a single exponential per pixel if coefficients are constant [S17, unofficial].

**Parameters:**
*   $n$: Number of samples along the ray [S8, unofficial].
*   $\Delta s$: Segment length [S8, unofficial].
*   $\kappa_0, q_0$: Constants of proportionality between density and extinction/emission [S10, unofficial].
*   $\epsilon$: Small threshold for early ray termination (transparency) [S17, unofficial].

**Pseudocode:**
The following implements the back-to-front compositing algorithm, which is numerically stable and standard for this model [S17, S23, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_emission_absorption(ray_start, ray_end, num_samples, extinction_func, emission_func, background_radiance):
    """
    Renders a ray using the Emission-Absorption Model.
    
    Args:
        ray_start: Start position s0 of the ray.
        ray_end: End position D of the ray.
        num_samples: Number of discrete intervals n.
        extinction_func: Function kappa(s) returning extinction coefficient at s.
        emission_func: Function q(s) returning emission coefficient at s.
        background_radiance: I0, radiance at ray_start.
        
    Returns:
        Final radiance I(D).
    """
    delta_s = (ray_end - ray_start) / num_samples
    
    # Initialize accumulated intensity and transparency
    # I(s_n) will be the result. We iterate from back (n) to front (0).
    # However, the recursive formula I(s_k) = I(s_{k-1}) * theta_k + b_k
    # is naturally computed front-to-back. 
    # Back-to-front is often used for compositing: I = sum(b_k * product(theta_j))
    # Let's use the explicit back-to-front accumulation for stability and early termination capability.
    
    accumulated_intensity = background_radiance
    accumulated_transparency = 1.0
    
    # Iterate from the last sample (back) to the first (front)
    # Note: Indices 0 to n-1. Segment k corresponds to interval [s_k, s_{k+1}]?
    # Let's define samples at s_0, s_1, ..., s_n.
    # Segment i is from s_i to s_{i+1}.
    # Back-to-front means starting from segment n-1 (closest to eye) down to 0.
    
    for i in range(num_samples - 1, -1, -1):
        s_start = ray_start + i * delta_s
        s_end = ray_start + (i + 1) * delta_s
        
        # Calculate extinction and emission for the segment
        # Using midpoint or average for better accuracy than single point
        kappa_start = extinction_func(s_start)
        kappa_end = extinction_func(s_end)
        q_start = emission_func(s_start)
        q_end = emission_func(s_end)
        
        # Calculate transparency theta_i for this segment
        # Average extinction for the segment
        kappa_avg = (kappa_start + kappa_end) / 2.0
        theta_i = exp(-kappa_avg * delta_s)
        
        # Calculate emission term b_i
        # b_i = integral of q(s) * exp(-tau(s, s_end)) ds
        # Approximation: Trapezoidal rule or simple average
        # If q is proportional to kappa (density emitter), use simplified form
        # Here we use general approximation:
        q_avg = (q_start + q_end) / 2.0
        b_i = q_avg * delta_s * theta_i # Simplified approximation for b_i
        
        # Compositing: The light from this segment is added to the accumulated light
        # from behind it, attenuated by the current segment's transparency?
        # No, in back-to-front:
        # The light coming FROM the back (accumulated_intensity) passes THROUGH this segment (theta_i).
        # The light EMITTED BY this segment (b_i) is added directly.
        
        # Update accumulated intensity
        # I_new = I_old * theta_i + b_i
        accumulated_intensity = accumulated_intensity * theta_i + b_i
        
        # Update accumulated transparency for early termination
        accumulated_transparency = accumulated_transparency * theta_i
        
        # Early termination if the remaining transparency is negligible
        if accumulated_transparency < 1e-6:
            break
            
    return accumulated_intensity
```

**Edge Cases and Pitfalls:**
*   **Infinite Optical Depth:** If $\tau$ is infinitely large, transparency becomes 0. If $\tau$ is 0, transparency is 1 [S2, unofficial].
*   **Ordering:** Compositing requires strict ordering (back-to-front or front-to-back) because the operation is not commutative [S18, book].
*   **Aliasing:** Pre-classification and second-order integration can cause aliasing artifacts, especially when grid variables vary significantly between neighboring cells [S12].
*   **Scattering Neglect:** The model fails if scattering is significant, as it ignores in-scattering (light bouncing into the ray) [S10, S20, unofficial].
*   **Frequency Dependence:** Frequency changes due to scattering are ignored; the model assumes monochromatic or per-channel independent processing [S10, unofficial][S16].

## Subtopics

### [Absorption Term Restriction](1521-absorption-term-restriction.md)
Absorption Term Restriction is an optical model simplification that restricts the volume density model to the absorption term, removing absorption collisions from path simulation to reduce variance and the magnitude of outliers when the bounding function $\bar{\mu}$ does not tightly bound the total extinction coefficient $\mu_t(x)$. It builds on the [Emission-Absorption Model](927-emission-absorption-model.md) by disabling absorption for non-emissive media.

### [Homogeneous Media](1813-homogeneous-media.md)
Homogeneous Media is a volumetric representation where the participating medium has constant optical properties (density, absorption, scattering) throughout its entire volume. It solves the problem of analytically integrating the density along a ray segment, allowing for closed-form solutions for transmittance and density accumulation without numerical quadrature. It is distinguished from its siblings by its assumption of spatial uniformity, which enables exact integration of the density term $P(x)$.

### [Particle Model](2005-particle-model.md)
The Particle Model is a special case of the Emission-Absorption Model where the source term is defined as $g(s) = C(s) \tau(s)$, based on the assumption of identical spherical particles. It solves the volume rendering integral by simplifying it to a simple compositing equation when the color $C$ is constant along the ray. It sets itself apart from the general Emission-Absorption Model by enforcing a specific physical relationship between emission and absorption, and from the Point-Sampled Spectrum Model by assuming a continuous density field rather than discrete samples.

### [Point-Sampled Spectrum Model](3468-point-sampled-spectrum-model.md)
The Point-Sampled Spectrum Model is a discrete spectral representation method for volume rendering that approximates spectral distribution functions by dividing the spectrum into $N$ uniform bands via point-sampling at uniform intervals. It solves the problem of integrating emission and absorption along viewing rays in participating media with spectral variation, specifically supporting the Doppler effect. Unlike the [Piecewise Linear Spectrum Model](4709-piecewise-linear-spectrum-model.md), which replaces discrete binning with exact positions and intensities to tackle energy conservation and accuracy issues, this model suffers from information loss and accuracy degradation due to its fixed-band discretization.

### [Emission-Absorption Mapping](20941-emission-absorption-mapping.md)
Emission-Absorption Mapping is a strategy for mapping scalar data field values $f(\mathbf{x})$ to model parameters (emission $q$ and absorption $\kappa$) in emission-absorption models, where no scattering is taken into account. It addresses the highly non-trivial problem of translating raw volumetric data into visual properties suitable for rendering, differing from sibling methods like [Absorption Term Restriction](1521-absorption-term-restriction.md) by explicitly defining functions that determine how data intensity maps to light emission and absorption.

### Independent Source Model
A variant where the source term $g(s)$ is defined independently of the extinction coefficient $\tau(s)$, allowing for transparent glowing gas ($g$ nonzero when $\tau$ is zero) [S15, unofficial]. Unlike the particle model where interpolated $g(s)$ is quadratic on a ray segment (if $f$ is linear), an independently defined and interpolated $g(s)$ is linear [S15, unofficial].

### Coefficient Definitions
In the general radiative transfer equation, the total absorption coefficient is $\chi = \kappa + \sigma$ (where $\kappa$ is true absorption and $\sigma$ is scattering) and the total emission coefficient is $\eta = q + j$ (where $q$ is true emission and $j$ is scattering part of emission) [S17, unofficial]. The Emission-Absorption Model simplifies this by setting $\sigma=0$ and $j=0$, so $\chi=\kappa$ and $\eta=q$ [S2, S17, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The complexity is linear with respect to the number of samples $n$ along the ray and the number of pixels [S9, unofficial]. Memory usage depends on the volume data storage (e.g., $O(V)$ for a 3D grid of size $V$) and the transfer functions [S12].

**Measured Performance:**
Performance is highly dependent on hardware acceleration (GPU) and optimization techniques like early ray termination [S17, S23, unofficial]. It is significantly faster than full scattering models, enabling real-time or near-real-time interaction [S3, S11, unofficial].

**Scaling:**
Scaling to higher resolutions requires more samples $n$ or adaptive sampling to maintain quality, increasing computational cost [S9, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Computationally efficient, provides a good balance between generality and cost, suitable for interactive visualization [S7, S11, unofficial].
*   **Limitations:** Does not model scattering, refraction, or indirect illumination, which can lead to unrealistic appearances in dense or highly scattering media [S6][S10, S20, unofficial].

**When to Use:**
Use for direct volume rendering of medical and scientific data where interactivity is required and scattering effects are negligible or can be approximated via local illumination models [S8, S15, S21, unofficial].

**When Not to Use:**
Do not use when accurate simulation of light transport in scattering media (e.g., fog, clouds with multiple scattering) is required [S10, S20, unofficial].

## Background
The Emission-Absorption Model is based on Boltzmann's transport equation but completely ignores scattering [S4, unofficial]. It was introduced by Sabella [S17, S21, unofficial] and further popularized by Williams and Max [S8, S13, S23, unofficial]. It is the most widely used optical rendering model for volume rendering [S9, unofficial]. It is used in medical and scientific visualization [S8, unofficial] and underpins the standard volume rendering integral and neural radiance fields [S20, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S3] Direct Volume Rendering Data, https://www.scribd.com/document/1050958395/Direct-Volume-Rendering-Data, fetched 2026-10-25 (unofficial)
[S4] Volume Ray Casting Techniques, https://www.scribd.com/document/102700078/03-raycasting, fetched 2026-10-25 (unofficial)
[S5] Interactive Volume Rendering with Volumetric Illumination, https://doi.org/10.2312/conf/eg2012/stars/053-074, fetched 2026-10-26
[S6] Does 3D Gaussian Splatting Need Accurate Volumetric Rendering?, https://doi.org/10.1111/cgf.70032, fetched 2026-10-26
[S7] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S8] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
[S9] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S10] Volume rendering techniques for general purpose graphics hardware, https://opus4.kobv.de/opus4-fau/files/9/Dissertation.pdf, fetched 2026-10-26 (unofficial)
[S11] Volume Rendering with WebGL, https://www.willusher.io/webgl/2019/01/13/volume-rendering-with-webgl, fetched 2026-10-26 (unofficial)
[S12] The physics of volume rendering, https://arxiv.org/abs/1410.6022v1, fetched 2026-10-26
[S13] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S14] [PDF] Direct Volume Rendering | CGL @ ETHZ, https://cgl.ethz.ch/teaching/former/scivis_07/Notes/stuff/StuttgartCourse/VIS-Modules-06-Direct_Volume_Rendering.pdf, fetched 2026-10-26 (unofficial)
[S15] [PDF] Optical Models for Direct Volume Rendering - Duke Computer Science, https://courses.cs.duke.edu/spring03/cps296.8/papers/max95opticalModelsForDirectVolumeRendering.pdf, fetched 2026-10-26 (unofficial)
[S16] Volumetric Path Tracing, https://cseweb.ucsd.edu/~tzli/cse272/wi2022/homework2.pdf, fetched 2026-10-30
[S17] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S18] PDF Direct Volume Rendering, https://www.sci.utah.edu/~stevec/classes/cs5630/dvr.pdf, fetched 2026-10-27 (book)
[S19] PDF Parallel Unstructured Volume Rendering in ParaView, https://www.kennethmoreland.com/documents/ParallelVolRen.pdf, fetched 2026-10-27
[S20] Volume Rendering Integral: Definition & AI/ML Use, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/volume-rendering-integral, fetched 2026-10-28 (unofficial)
[S21] Mathematical models for volume rendering and neutron transport, https://digital.library.unt.edu/ark:/67531/metadc1274949/?q=volume rendering equation, fetched 2026-10-28 (unofficial)
[S22] Volume Visualization | University of, https://www.vis.uni-stuttgart.de/en/research/research-topics/scientific_visualization/volume-based-visualisation/, fetched 2026-10-29
[S23] Direct Volume Rendering, https://cscheid.net/writing/data_visualization/direct_volume_rendering/, fetched 2026-10-29 (unofficial)
