# Absorption-only model

Also called: Pure absorption, Absorption Model, Absorption-only Volume Rendering

## Overview
The absorption-only model renders a participating medium composed of cold, perfectly black particles that absorb all intercepted light without scattering or emitting [S1, unofficial][S4, book][S6]. It solves for light intensity attenuation along a ray, producing images that resemble X-ray projections or clouds of black smoke obscuring a background [S4, book][S7, unofficial]. Unlike the [Emission-only Model](1016-emission-only-model.md) which adds radiance, or the full [Emission-Absorption Volume Rendering](4040-emission-absorption-volume-rendering.md) which includes scattering, this model considers only the loss of energy, making it the simplest optical model for direct volume rendering [S3, S6].

## How it works
**Inputs:**
*   A scalar field $f(\mathbf{x})$ representing volume density or material properties, sampled on a grid (e.g., voxels) [S1, S5, unofficial].
*   A transfer function mapping scalar values $f$ to the extinction coefficient $\tau$ [S1, unofficial][S6].
*   A camera ray defined by origin $\mathbf{p}$ and direction $\boldsymbol{\omega}$ [S2, unofficial][S3].
*   Background radiance $L_{bg}$ or surface emission $L_e$ at the ray exit point [S3][S7, unofficial].

**Outputs:**
*   Final radiance $L$ at the camera for the given ray [S3][S7, unofficial].

**Data Structures:**
*   **Scalar Field:** A 3D array of floats representing $f(\mathbf{x})$. Interpolation (e.g., trilinear) is used to evaluate $f$ at arbitrary positions [S1, S5, unofficial].
*   **Extinction Coefficient:** A scalar value $\tau$ (units $m^{-1}$) derived from $f$ [S1, S5, unofficial].

**Formulas:**
The change in radiance $L$ over a differential path length $dt$ is governed by the absorption coefficient $\sigma_a$ (equivalent to $\tau$ in this context) [S2, unofficial][S3]:
$$ \frac{dL}{dt} = -\sigma_a L $$
The solution for radiance at distance $s$ along the ray, given initial intensity $I_0$ (or $L_{bg}$) at $s=0$, is:
$$ I(s) = I_0 \exp\left(-\int_0^s \tau(t) \, dt\right) $$
where $\tau(t)$ is the extinction coefficient at position $t$ [S1, unofficial][S4, book][S7, unofficial]. The term $T(s) = \exp\left(-\int_0^s \tau(t) \, dt\right)$ is the transparency [S1, S7, unofficial].

The opacity $\alpha$ of a voxel of side $l$ viewed parallel to an edge is:
$$ \alpha = 1 - \exp\left(-\int_0^l \tau(t) \, dt\right) $$
If $\tau$ is constant inside the voxel, this simplifies to:
$$ \alpha = 1 - \exp(-\tau l) $$
For small voxels, $\alpha$ can be approximated as $\min(1, \tau l)$ [S1, unofficial][S6].

**Parameters:**
*   $\sigma_a$ (Absorption coefficient): Units $m^{-1}$. Defined as the product of particle number density $\rho$ and projected area $A$ ($\sigma_a = \rho A$) [S2, S5, unofficial].
*   $\tau$ (Extinction coefficient): Often used interchangeably with $\sigma_a$ in this model [S1, S5, unofficial].
*   $I_0$: Initial light intensity or background radiance [S7, unofficial].

**Steps:**
1.  **Sample Ray:** Generate a primary camera ray for the screen position [S3].
2.  **Intersect Scene:** Determine if the ray intersects any scene geometry. Let $t_{hit}$ be the distance to the intersection point [S3].
3.  **Evaluate Extinction:**
    *   If the medium is homogeneous, $\tau$ is constant.
    *   If the medium is heterogeneous, sample the scalar field $f(\mathbf{x})$ along the ray from $t=0$ to $t=t_{hit}$ and map $f$ to $\tau$ using a transfer function [S1, S5, unofficial].
4.  **Compute Transmittance:** Calculate the total transmittance $T$ from the camera to the hit point:
    $$ T = \exp\left(-\int_0^{t_{hit}} \tau(t) \, dt\right) $$
    For homogeneous media, $T = \exp(-\sigma_a t_{hit})$ [S3].
5.  **Retrieve Background Radiance:**
    *   If the ray hits a surface, retrieve the surface emission radiance $L_e$ at the hit point. If the surface is not a light source, $L_e = 0$ [S3].
    *   If the ray misses all geometry, $L_e$ is typically 0 (assuming no environment map) or the background color [S3][S7, unofficial].
6.  **Compute Final Radiance:**
    $$ L = T \cdot L_e $$
    [S3][S7, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_absorption_only(screen_pos, camera, scene, sigma_a, transfer_function):
    """
    Renders a single pixel using the absorption-only model.
    
    Args:
        screen_pos: 2D coordinates of the pixel.
        camera: Camera object with sample_primary method.
        scene: Scene object with intersect method.
        sigma_a: Absorption coefficient (float). For homogeneous media.
                 For heterogeneous, this is ignored in favor of transfer_function.
        transfer_function: Function mapping scalar f to extinction coefficient tau.
                           Used if sigma_a is not constant or if heterogeneous.
    
    Returns:
        Final radiance L for the pixel.
    """
    # 1. Sample primary camera ray
    camera_ray = sample_primary(camera, screen_pos)
    
    # 2. Intersect ray with scene
    isect = intersect(scene, camera_ray)
    
    if isect:
        # Distance to hit point
        t_hit = isect.distance
        
        # 3. Compute Transmittance
        # For homogeneous medium:
        transmittance = exp(-sigma_a * t_hit)
        
        # For heterogeneous medium, integrate tau(t) along the ray:
        # integral_tau = 0
        # t = 0
        # while t < t_hit:
        #     pos = camera_ray.origin + camera_ray.direction * t
        #     f_val = sample_scalar_field(pos) # Interpolate from volume grid
        #     tau = transfer_function(f_val)
        #     integral_tau += tau * step_size
        #     t += step_size
        # transmittance = exp(-integral_tau)
        
        # 4. Get Background Radiance (Le)
        Le = 0.0
        if is_light_source(isect):
            Le = isect.emission_radiance
            
        # 5. Return attenuated radiance
        return transmittance * Le
    else:
        # No intersection: return 0 (assuming no environment map)
        return 0.0
```

**Edge Cases and Pitfalls:**
*   **Opacity vs. Extinction:** Do not confuse the extinction coefficient $\tau$ with voxel opacity $\alpha$. $\alpha$ depends on the path length through the voxel. If a voxel is scaled or viewed diagonally, the path length differs from the side length $l$, making $\alpha = 1 - \exp(-\tau l)$ invalid if $\tau$ is treated as constant opacity [S1, unofficial][S6].
*   **Thresholding:** For thresholded opaque volumes, if $f > K$, $\tau$ can be set to $\infty$, resulting in $\alpha = 1$ (fully opaque). This allows rendering via z-buffer or painter's algorithm without integration [S1, unofficial][S6].
*   **Precision:** The exponential function can be computed once per pixel. For performance, a gamma correction table lookup can be used if the range of transmittance is limited [S1, unofficial][S6].

## Subtopics

### [X-ray simulation via ray integration](1445-x-ray-simulation-via-ray-integration.md)
Approximates volume rendering by ignoring emission/scattering, accumulating only absorption to produce X-ray-like images. Distinguishes itself by using the Beer-Lambert law on continuous density fields (e.g., Hounsfield Units) rather than discrete particle counts.

### [Prism Model](3153-prism-model.md)
A surface-based model that simulates volumetric absorption on triangle meshes by approximating depth based on orientation. It replaces physical particle density with geometric approximation (density $\propto$ 1/area).

### [Absorption Attenuation](7104-absorption-attenuation.md)
Models the exponential decay of light intensity based solely on the absorption coefficient, computing the reduction of radiance as light travels through the medium.

### [Absorbing Particle Rendering](9665-absorbing-particle-rendering.md)
Simulates a medium of perfectly black particles that absorb all intercepted light. Resembles black smoke or X-ray imagery, integrating discrete particle counts rather than continuous fields.

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of samples along the ray. For homogeneous media, it is $O(1)$ per pixel after intersection [S3][S7, unofficial].
*   **Memory Complexity:** $O(V)$ for the volume data structure, where $V$ is the number of voxels. No additional memory for scattering buffers [S1, unofficial][S3].
*   **Performance:** Very fast compared to scattering models. The exponential function is the most expensive operation, but can be optimized with table lookups [S1, unofficial][S6].
*   **Strengths:** Simple to implement; computationally efficient; effective for visualizing density distributions (e.g., bone in medical imaging, X-rays) [S1, unofficial][S4, book][S7, unofficial].
*   **Limitations:** Cannot render volumetric effects like fog, smoke, or fire which require emission or scattering; does not account for shadows cast by the volume onto itself or other objects [S4, book][S7, unofficial].
*   **When to use:** When visualizing internal density structures (e.g., CT scans) or when performance is critical and volumetric lighting effects are not required [S4, book][S7, unofficial].
*   **When not to use:** For realistic rendering of participating media like clouds, smoke, or flames, which require emission and/or scattering [S4, book][S7, unofficial].

## Background
The absorption-only model is the simplest participating medium model, derived from the physics of light attenuation [S1, unofficial][S4, book]. It assumes cold, perfectly black particles that absorb all intercepted light without scattering or emitting [S1, unofficial][S6]. The mathematical foundation is based on the Beer-Lambert law, describing the exponential decay of intensity [S3][S7, unofficial]. Early medical visualizations used this model to render bone or dense tissues by thresholding scalar fields [S1, unofficial][S6]. Fourier methods (Malzbender, Totsuka/Levoy) have been used to accelerate the integration of the extinction coefficient using the projection slice theorem [S1, unofficial][S6].

## Sources
[S1] Optical Models for Direct Volume Rendering, https://courses.cs.duke.edu/spring03/cps296.8/papers/max95opticalModelsForDirectVolumeRendering.pdf, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering, https://leeyngdo.github.io/blog/computer-graphics/2024-03-28-volume-rendering/, fetched 2026-10-27 (unofficial)
[S3] Volumetric Path Tracing, https://cseweb.ucsd.edu/~tzli/cse272/wi2023/homework2.pdf, fetched 2026-10-30
[S4] Direct Volume Rendering, https://www.sci.utah.edu/~stevec/classes/cs5630/dvr.pdf, fetched 2026-10-27 (book)
[S5] Optical Models for Direct Volume Rendering, https://docslib.org/doc/3914352/optical-models-for-direct-volume-rendering, fetched 2026-10-27 (unofficial)
[S6] Optical models for direct volume rendering, https://www.academia.edu/49467168/Optical_models_for_direct_volume_rendering, fetched 2026-10-27
[S7] Mathematical models for volume rendering and neutron transport, https://digital.library.unt.edu/ark:/67531/metadc1274949/?q=volume rendering equation, fetched 2026-10-28 (unofficial)
[S8] Direct_Volume_Rendering.md, https://github.com/pyvista/pyvista/files/9562449/Direct_Volume_Rendering.md, fetched 2026-10-29
