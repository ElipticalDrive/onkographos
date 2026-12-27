# Homogeneous Medium Transmittance

Also called: Beer's Law, Beer-Lambert Law, Beer-Lambert Transmittance, Beer's Law Transmittance, Transmittance (Beer-Lambert Law)

## Overview
Homogeneous Medium Transmittance computes the fraction of radiance that survives transmission through a participating medium with constant extinction properties, solving the problem of light attenuation along a straight path [S1, S2, S6, S7, S8, unofficial]. It is the direct solution to the first-order homogeneous linear ordinary differential equation governing radiance loss due to absorption and out-scattering in a uniform medium [S2, S11, unofficial]. Unlike [Heterogeneous Medium Transmittance](4793-heterogeneous-medium-transmittance-beer-s-law.md), which requires numerical integration of spatially varying density, this method assumes a constant extinction coefficient, allowing for a closed-form exponential calculation [S4, S6, S11, unofficial]. It serves as the foundational attenuation term for [Exponential Fog (Beer-Lambert)](3968-exponential-fog-beer-lambert.md) and is a core component of the direct transmission term in the [Radiative Transfer Equation Formulation](1194-radiative-transfer-equation-formulation.md) [S11, S13, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:**
    *   $\sigma_t$: Total extinction coefficient ($m^{-1}$), assumed constant throughout the medium [S2, S6, S11, unofficial].
    *   $d$: Geometric distance traveled through the medium ($m$) [S2, S6, S13, unofficial].
*   **Output:**
    *   $T$: Transmittance, a scalar value in $[0, 1]$ representing the fraction of incident light that reaches the exit point [S2, S6, S13, unofficial].

**Step-by-Step Method**
1.  **Calculate Optical Depth:** Compute the optical depth $\tau$ by multiplying the total extinction coefficient by the distance traveled [S2, S6, S11, unofficial].
    $$ \tau = \sigma_t \cdot d $$
2.  **Compute Transmittance:** Apply the exponential attenuation function to the optical depth [S9, unofficial].
    $$ T = e^{-\tau} = e^{-\sigma_t d} $$
3.  **Apply Attenuation:** Multiply the incoming radiance $L_{in}$ by $T$ to obtain the outgoing radiance $L_{out}$ (ignoring emission and in-scattering for the pure transmittance term) [S11, S13, unofficial].
    $$ L_{out} = T \cdot L_{in} $$

**Formulas**
The fundamental formula for transmittance $T$ over distance $d$ in a homogeneous medium is:
$$ T(d) = e^{-\sigma_t d} $$
[S2, S6, S13, unofficial]

Where:
*   $T(d)$ is the transmittance after traveling distance $d$ [S6, unofficial].
*   $\sigma_t$ is the total extinction coefficient, defined as $\sigma_t = \sigma_a + \sigma_s$ [S2, S11, unofficial].
    *   $\sigma_a$: Absorption coefficient ($m^{-1}$) [S2, S11, unofficial].
    *   $\sigma_s$: Scattering coefficient ($m^{-1}$), specifically out-scattering in the context of transmittance loss [S2, S11, unofficial].
*   $d$ is the distance between the entry and exit points along the ray [S6, S13, unofficial].

**Parameters**
*   $\sigma_t$: Total extinction coefficient, sum of absorption and scattering coefficients [S2, S11, unofficial]. In implementation demos, an absorption coefficient $\alpha$ of $0.9$ is used [S7, unofficial].
*   $d$: Distance between two points, typically assumed to be the minimum and maximum points along a given ray [S6, unofficial].

**Edge Cases and Pitfalls**
*   **Precision:** For large optical depths ($\tau \gg 1$), $T$ approaches 0. Standard floating-point precision is sufficient, but underflow to 0 is expected and correct [S13, unofficial].
*   **Boundaries:** The method assumes the medium is homogeneous over the entire distance $d$. The two points are assumed to be the minimum and maximum points along a given ray [S6, unofficial].
*   **Degenerate Input:** If $\sigma_t = 0$, $T = 1$ (no attenuation) [S2, unofficial]. If $d = 0$, $T = 1$ [S6, unofficial].
*   **Scattering Interpretation:** Out-scattering is treated as a loss from the view ray, grouped with absorption into $\sigma_t$ [S1, S5, unofficial]. In-scattering is not included in this transmittance term [S5, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def homogeneous_medium_transmittance(sigma_t: float, ray_t_max: float, ray_direction_length: float = 1.0) -> float:
    """
    Computes the transmittance of light through a homogeneous medium.
    
    Args:
        sigma_t: Total extinction coefficient (absorption + out-scattering) in m^-1.
        ray_t_max: Maximum distance along the ray.
        ray_direction_length: Length of the ray direction vector (default 1.0 for unit vectors).
        
    Returns:
        Transmittance T in [0, 1].
    """
    distance = ray_t_max * ray_direction_length
    # Clamp optical depth to avoid overflow in exp() for very large values
    optical_depth = min(sigma_t * distance, 100.0)
    return math.exp(-optical_depth)
```
[G] The clamping at 100.0 is a standard optimization to avoid computing `exp(-large_number)` which returns 0.0 anyway but may incur slight computational cost or underflow warnings in some environments.

## Subtopics

### [Exponential Fog (Beer-Lambert)](3968-exponential-fog-beer-lambert.md)
Blends object colors with a background based on viewer distance using exponential decay. Chosen for natural depth falloff and hiding clipping artifacts. Differs from linear fog by modeling physical absorption.

### [Absorption Adjustment](4020-absorption-adjustment.md)
Corrects opacity $\alpha$ for non-orthogonal viewing angles and variable plane spacing in planar smoke rendering. Chosen when rendering smoke on sliced planes.

### [Non-Exponential Free Flight Model](4593-non-exponential-free-flight-model.md)
Simulates light transport in media with positively correlated particles using a power-law transmittance. Chosen when particle clustering creates longer light paths than Beer's Law predicts.

### [Heterogeneous Medium Transmittance — Beer's Law](4793-heterogeneous-medium-transmittance-beer-s-law.md)
Generalizes transmittance to spatially varying extinction by integrating $\sigma_t$ along the ray. Chosen for complex, non-uniform volumes.

### [Maximum-Value Projection Shading Handling](6358-maximum-value-projection-shading-handling.md)
Renders volumetric data by selecting the highest scalar value along the ray. Chosen for isosurface-like visualization of scalar fields, discarding intermediate attenuation details.

### [Transmittance Calculation via Ratio Tracking](7102-transmittance-calculation-via-ratio-tracking.md)
Unbiased Monte Carlo estimator for transmittance in heterogeneous media. Chosen for unbiased path tracing where exact integration is intractable.

### [Light Decay Model](16952-light-decay-model.md)
Controls geometric attenuation of light from a source. Chosen for source emission falloff, distinct from medium absorption.

### Sun Transmittance Marching
A raymarching technique calculating sunlight transmittance to a sample point by integrating light density along a sun-directed ray. Chosen for efficient pre-computation of sun lighting in cloud volumes [S14, unofficial].
*   **Definition:** Calculates transmittance by marching towards the sun and accumulating density from a noise texture.
*   **Steps:**
1.  Initialize `lightDensity` to 0 [S14, unofficial].
2.  Loop `i` from 0 to `stepLimit` (exclusive) [S14, unofficial].
3.  Update `rayPosition` by adding `_SunDirection * stepSize` [S14, unofficial].
4.  Calculate `uvwPosition` = `(rayPosition - boxMin) / (boxMax - boxMin)` [S14, unofficial].
5.  If `uvwPosition` is within $[0, 1]^3$, accumulate `lightDensity` += `texture3D(noise, rayPosition * _CloudScale).r * stepSize` [S14, unofficial].
*   **Formula:** `Transmittance = exp(-lightDensity * _AbsorptionCoefficient)` [S14, unofficial].
*   **Parameters:** `stepSize` = 20.0, `stepLimit` = 200 [S14, unofficial].

### Beer-Lambert Extinction with Powder Sugar Effect
An empirical correction preventing unrealistic darkening of cloud centers by accounting for forward multiple-scattering. Chosen for realistic cloud shading where standard Beer's Law is too dark [S7, unofficial].
*   **Formula:** $T_{\text{effective}}(\tau) = \exp(-\tau) \cdot \max\left(1.0 - \exp(-2 \tau), 0.05\right)$ [S15, unofficial].
*   **Parameters:** `powderFactor` defaults to 1.0 [S15, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per ray segment. The calculation involves a single multiplication and an exponential function evaluation [S6, S13, unofficial].
*   **Memory Complexity:** $O(1)$. No additional memory is required beyond the input parameters [S6, unofficial].
*   **Measured Performance:** Extremely fast, suitable for real-time rendering and per-pixel shader execution [S7, S8, unofficial].
*   **Scaling:** Performance depends only on the local ray segment length and medium property [S6, unofficial].
*   **Strengths:** Physically accurate for uniform media [S2, S7, unofficial].
*   **Limitations:** Only valid for homogeneous media; does not account for in-scattering or emission; assumes straight-line propagation without refraction [S4, S11, unofficial].
*   **When to Use:** When the medium density is constant or can be approximated as constant over the ray segment; for fog, smoke, and simple volumetric occlusion [S6, S7, unofficial].
*   **When Not to Use:** When the medium has significant spatial variation in density (use [Heterogeneous Medium Transmittance](4793-heterogeneous-medium-transmittance-beer-s-law.md)); when in-scattering is significant and needs to be computed explicitly (use [Emission-Absorption Volume Rendering](4040-emission-absorption-volume-rendering.md)) [S4, S11, unofficial].

## Background
The Beer-Lambert law describes the exponential attenuation of light as it passes through a medium [S9, unofficial]. In computer graphics, it was adopted as the fundamental model for light absorption in participating media, providing a physically based alternative to ad-hoc transparency hacks [S7, S12, unofficial]. It is a special case of the Radiative Transfer Equation (RTE) where the source term (in-scattering and emission) is zero [S11, unofficial]. The law is widely used in volumetric rendering for fog, smoke, and cloud shading, often in conjunction with ray marching techniques [S7, S8, S14, unofficial].

## Sources
[S1] NiekMSoftware/bad-apple-voxel-raytracer, https://github.com/NiekMSoftware/bad-apple-voxel-raytracer, fetched 2026-10-24 (unofficial)
[S2] From the Radiative Transfer Equation to the Volume Rendering Equation, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-summary-equations.html, fetched 2026-10-25 (unofficial)
[S3] Temporal Anti-Aliasing for Real-Time Froxel-Based Volumetric Rendering - Advances in volumetric temporal anti-aliasing for real-time ren dering of participating media, https://openalex.org/W7218067689, fetched 2026-11-01 (unofficial)
[S4] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)
[S5] Volumetric rendering fundamental concepts and terminology, https://computergraphics.stackexchange.com/questions/145/volumetric-rendering-fundamental-concepts-and-terminology, fetched 2026-10-27 (unofficial)
[S6] PDF Volumetric Path Tracing, https://jugoodma.github.io/docs/740-paper.pdf, fetched 2026-10-27 (unofficial)
[S7] Real-time dreamy Cloudscapes with Volumetric Raymarching, https://blog.maximeheckel.com/posts/real-time-cloudscapes-with-volumetric-raymarching/, fetched 2026-10-28 (unofficial)
[S8] On Shaping Light: Real-Time Volumetric Lighting with Post-Processing ..., https://blog.maximeheckel.com/posts/shaping-light-volumetric-lighting-with-post-processing-and-raymarching/, fetched 2026-10-28 (unofficial)
[S9] Volumetric Lighting (God Rays) — How It Works - Moonjump, https://moonjump.com/game-dev-mechanics-volumetric-lighting-god-rays-how-it-works/, fetched 2026-10-28 (unofficial)
[S10] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S11] Volume Rendering and Scattering Theory, https://www.scribd.com/document/912805133/02941-Slides-07-Volumes, fetched 2026-10-29 (unofficial)
[S12] 体渲染简明教程 - BimAnt, https://bimant.com/blog/volume-rendering-brief-intro/, fetched 2026-10-30 (unofficial)
[S13] Physically Based Rendering：体积散射 - YangWC's Blog, https://yangwc.com/2020/04/19/VolumeScattering/, fetched 2026-10-30 (unofficial)
[S14] ldarnbr/volumetric-cloud-renderer, https://github.com/ldarnbr/volumetric-cloud-renderer, fetched 2026-10-27 (unofficial)
[S15] nff747/volumetric-clouds-wgsl, https://github.com/nff747/volumetric-clouds-wgsl, fetched 2026-10-27 (unofficial)
