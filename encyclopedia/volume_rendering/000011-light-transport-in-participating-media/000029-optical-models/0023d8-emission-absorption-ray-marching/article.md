# Emission-Absorption Ray Marching

Also called: EmissionAbsorption, EAM Render

## Overview
Emission-Absorption Ray Marching is a deterministic volume rendering technique that computes the final radiance along a viewing ray by integrating both the attenuation of background light (absorption/extinction) and the addition of self-illuminated light (emission) from the participating medium [S2, S5, unofficial][S8]. Unlike the [Absorption-only model](839-absorption-only-model.md), which only occludes background light, or the [Emission-only Model](1016-emission-only-model.md), which adds unbounded glow, this method combines both effects to produce physically plausible results where glowing particles are also occluded by those in front of them [S8, S10]. It differs from [Single Scattering Models](15290-single-scattering-models.md) by neglecting in-scattering from other directions, assuming the medium's color comes solely from its own emission and the transmitted background [S5, unofficial][S8].

## How it works
**Inputs and Outputs**
*   **Input:** A ray defined by origin $\mathbf{o}$ and direction $\boldsymbol{\omega}$; a volumetric data structure (texture or grid) providing density $\rho$ and/or extinction coefficient $\sigma_t$ at any position; an emission function $g(\mathbf{p})$ or transfer function mapping density to emission; background radiance $L_b$; and rendering parameters (step size, thresholds) [S5, unofficial].
*   **Output:** Final pixel color $L_o$ (RGB) with alpha 1.0 [S2, unofficial].

**Data Structures**
*   **Volume Texture:** Typically a 3D texture (e.g., `sampler3D` or `sampler2D` with slice packing) storing density or optical properties [S5, S6, unofficial]. [S5, unofficial] specifies a 16x16x256 slice packing format.
*   **Accumulators:** Per-ray variables for current accumulated color $L_{acc}$, accumulated opacity $\alpha_{acc}$, and current transmission $T_{acc}$ (or probability $P$) [S2, S5, unofficial].
*   **Method Configuration:** Parameters such as `step_size` (default 0.5 [S4, unofficial] or 0.016 [S5, unofficial]), `max_steps` (default 2000 [S4, unofficial]), `density_threshold` (0.001 [S5, unofficial]), and `P_threshold` (0.001 [S5, unofficial]).

**Mathematical Formulation**
The continuous change in radiance $I(s)$ along a path $s$ is governed by the differential equation [S8, S9, S10]:
$$ \frac{dI}{ds} = g(s) - \tau(s) I(s) $$
where:
*   $g(s)$ is the emission source term (radiance added per unit length) [S8, S9].
*   $\tau(s)$ is the extinction coefficient (absorption + out-scattering) [S8, S9, S10].
*   $I(s)$ is the radiance at distance $s$ [S8, S9, S10].

The analytical solution for radiance $I(D)$ at distance $D$ (eye position) from the volume entry point ($s=0$) is [S8, S9]:
$$ I(D) = I_0 e^{-\int_0^D \tau(t) dt} + \int_0^D g(s) e^{-\int_s^D \tau(t) dt} ds $$
where $I_0$ is the background radiance entering the volume [S9, S10].

**Discrete Implementation (Back-to-Front Compositing) [S9, S10]**
The integral is approximated using a Riemann sum via back-to-front ray marching (from viewer to light source/background) [S9, S10]. This order is preferred for computational efficiency as it allows early ray termination when opacity saturates [S9, S10].
Let the ray be sampled at $n$ steps with step size $\Delta t$ [S9]. For each sample $i$ (from back to front, $i=1$ to $n$):
1.  Compute sample opacity $\alpha_i = 1 - e^{-\tau_i \Delta t}$ [S3, unofficial][S9].
2.  The term $e^{-\int \tau dt}$ is discretized as the product of transparencies: $e^{-\int_0^D \tau(t) dt} \approx \prod_{i=1}^n (1 - \alpha_i)$ [S9].

The discrete formula for final intensity is [S9, S10]:
$$ I(D) = I_0 \prod_{i=1}^n (1 - \alpha_i) + \sum_{i=1}^n g_i \prod_{j=i+1}^n (1 - \alpha_j) $$
*Note: The source [S10] contains a typo in the summation product index ($\prod_{j=1+1}^n (1 - \alpha_i)$), but the logical implementation for back-to-front compositing requires the product of transparencies of samples *after* the current sample $i$ (closer to the viewer) to represent the occlusion of sample $i$'s emission by front particles [S9].*

**Algorithm Steps**
1.  **Initialize:** Set accumulated color $L_{acc} = 0$, accumulated opacity $\alpha_{acc} = 0$, and transmission $T_{acc} = 1$ (or $P=1$) [S2, S5, unofficial].
2.  **Ray Bounds:** Calculate intersection of the ray with the volume bounding box to determine start $t_{start}$ and end $t_{end}$ [S5, unofficial].
3.  **Loop:** Iterate from $t = t_{end}$ down to $t_{start}$ (back-to-front) [S9, S10].
    *   Sample density/extinction $\tau$ and emission $g$ at current position $\mathbf{p} = \mathbf{o} + t\boldsymbol{\omega}$ [S5, unofficial][S8].
    *   Compute opacity $\alpha = 1 - e^{-\tau \Delta t}$ [S3, unofficial].
    *   Update accumulated transmission: $T_{acc} = T_{acc} \times (1 - \alpha)$ [S3, unofficial][S9].
    *   Add emission contribution: $L_{acc} = L_{acc} + g \times T_{acc} \times \Delta t$ [S9, S10]. (Note: [S5, unofficial] uses a simplified linear accumulation `color += density * 20.0 * dt * P * 0.06` which approximates this).
    *   Update accumulated opacity: $\alpha_{acc} = \alpha_{acc} + (1 - \alpha_{acc}) \times \alpha$ [S2, unofficial].
    *   **Early Termination:** If $\alpha_{acc} > 0.98$ (or 0.99) or $T_{acc} < 0.001$, break loop [S2, S5, unofficial].
4.  **Final Compositing:** Add background contribution: $L_{final} = L_{acc} + I_0 \times T_{acc}$ [S3, unofficial][S9].
5.  **Output:** Return final color with alpha 1: `oColor = vec4(accumulator.rgb, 1)` [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def sample_volume(pos):
    """Stub for volumetric texture lookup. Returns density at pos."""
    return 0.5

def compute_extinction(density):
    """Converts density to extinction coefficient. Scale depends on transfer function."""
    return density * 1.0

def compute_emission(density):
    """Converts density to emission source term. Scale depends on transfer function."""
    return (density * 1.0, density * 1.0, density * 1.0)

def emission_absorption_ray_march(ray_origin, ray_direction, 
                                  step_size=0.016, max_steps=500, 
                                  density_threshold=0.001, p_threshold=0.001,
                                  background_color=(0.0, 0.0, 0.0)):
    # 1. Initialize accumulators
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    transmission = 1.0
    
    # 2. Determine ray bounds (simplified for AABB [0,1]^3 or explicit box)
    # In practice, compute t1, t2 for box intersection. 
    # Here we assume a loop limit and step for brevity, 
    # but a robust implementation calculates t_start and t_end.
    t = 0.0
    # Random offset for jittering to reduce banding [S2, unofficial]
    t += random.random() * step_size 
    
    # 3. Marching loop
    for i in range(max_steps):
        # Advance position
        current_pos = (ray_origin[0] + ray_direction[0] * t,
                       ray_origin[1] + ray_direction[1] * t,
                       ray_origin[2] + ray_direction[2] * t)
        
        # Sample volume properties
        density = sample_volume(current_pos)
        
        # Skip if density is negligible
        if density < density_threshold:
            t += step_size
            continue
            
        # Compute optical properties
        tau = compute_extinction(density) 
        g = compute_emission(density)
        
        # Compute opacity for this step
        alpha = 1.0 - math.exp(-tau * step_size)
        
        # Update transmission (product of transparencies)
        transmission *= (1.0 - alpha)
        
        # Add emission contribution: g * transmission * dt
        accumulated_color[0] += g[0] * transmission * step_size
        accumulated_color[1] += g[1] * transmission * step_size
        accumulated_color[2] += g[2] * transmission * step_size
        
        # Update accumulated opacity
        accumulated_opacity += (1.0 - accumulated_opacity) * alpha
        
        # Early termination checks
        if accumulated_opacity > 0.98 or transmission < p_threshold:
            break
            
        t += step_size
        
    # 4. Composite background
    final_color = (accumulated_color[0] + background_color[0] * transmission,
                   accumulated_color[1] + background_color[1] * transmission,
                   accumulated_color[2] + background_color[2] * transmission)
                   
    return final_color, accumulated_opacity
```

## Subtopics

### [Volumetric Liquid Rendering](4017-volumetric-liquid-rendering.md)
Simulates scattering effects of a participating medium (liquid) enclosed by boundary surfaces, typically illuminated from below and masked by depth. It extends the parent method by handling boundary interactions and specific liquid illumination models.

### [Alpha Ray Marching](6842-alpha-ray-marching.md)
Computes opacity, transmission, and blend weights without accumulating final color. Used for auxiliary losses or intermediate states. Unlike the parent method, it produces raw transparency metrics rather than composited images.

### [Energy-based Volume Rendering (Energy Engine)](8218-energy-based-volume-rendering-energy-engine.md)
A deterministic technique that separates absorption/scattering (primary field) and emission (secondary field) into distinct ray buffers, processed by a connectivity-based ray tracer. It differs from the parent by maintaining separate accumulation paths for primary optical depth and secondary emission energy.

### [Neural Plasma Field Ray Casting with LUT Emissivity](16818-neural-plasma-field-ray-casting-with-lut-emissivity.md)
Casts rays through a neural plasma field to compute emissivity via a precomputed Look-Up Table (LUT). It solves the problem of synthesizing coronal images from neural network predictions, bridging implicit fields and physical radiative transfer by converting log-density/temperature to physical emissivity, unlike the parent's fixed analytic models.

### Emission-only Volume Rendering
A variant where the medium adds light by emission but neglects absorption (transparent glowing particles) [S8]. It integrates the source term $g(s)$ along the ray [S8]. A key pitfall is that accumulated intensity has no upper bound due to lack of attenuation, potentially exceeding the output device's range [S8].

### Discrete Implementation (Back-to-Front Compositing)
A discrete computation method where light reaching the viewer is the sum of background absorption and particle emission occluded by front particles [S10]. It is computed by shooting rays from viewer to light source and chaining calls, which is more computationally efficient than front-to-back [S10].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples per ray $n$ and the number of pixels $N$. Total time $O(N \cdot n)$. Early termination based on opacity thresholds can significantly reduce average $n$ for opaque regions [G].
*   **Memory Complexity:** $O(V)$ for the volume data structure, where $V$ is the number of voxels/texels. Per-ray memory is constant $O(1)$ for accumulators [G].
*   **Performance:** Deterministic and stable. Performance depends heavily on the density of the medium and the effectiveness of early termination [G].
*   **Strengths:** Physically plausible for glowing, absorbing media (e.g., flames, smoke, tenuous gases); simple to implement; supports early ray termination [S8, S9].
*   **Limitations:** Neglects in-scattering, which can lead to dark shadows or lack of volumetric detail in dense media; sensitive to step size (aliasing if too large, slow if too small); emission-only variant has unbounded intensity [S8, S10].
*   **When to use:** Rendering self-illuminating participating media like fire, smoke, or biological tissue with fluorescence where scattering is negligible or approximated by emission [G].
*   **When not to use:** Rendering dense fog or clouds where in-scattering is dominant (use [Single Scattering Models](15290-single-scattering-models.md) or full RTE solvers) [G].

## Background
The method is derived from the Radiative Transfer Equation (RTE) and the Beer-Lambert law [S1, S3, unofficial][S8]. The optical model combining emission and absorption was formalized by Max [S8], who described the differential equation $dI/ds = g(s) - \tau(s)I(s)$ and its integrating factor solution. The discrete back-to-front compositing implementation is widely taught in direct volume rendering courses, such as those by Shen Han-Wei [S9, S10]. Modern implementations appear in WebGL and GPU-based renderers [S2, S5, S6, unofficial].

## Sources
[S1] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S2] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
[S3] Xharlie/pointnerf, https://github.com/Xharlie/pointnerf, fetched 2026-10-26 (unofficial)
[S4] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S5] tkris007/webGL-volume-rendering, https://github.com/tkris007/webGL-volume-rendering, fetched 2026-10-27 (unofficial)
[S6] Smoke Simulator/Volumetric Renderer, https://www.yiningkarlli.com/projects/smoke.html, fetched 2026-10-27 (unofficial)
[S7] ldarnbr/volumetric-cloud-renderer, https://github.com/ldarnbr/volumetric-cloud-renderer, fetched 2026-10-27 (unofficial)
[S8] Optical models for direct volume rendering (PDF) - Academia.edu, https://www.academia.edu/49467168/Optical_models_for_direct_volume_rendering, fetched 2026-10-27
[S9] Direct_Volume_Rendering.md, https://github.com/pyvista/pyvista/files/9562449/Direct_Volume_Rendering.md, fetched 2026-10-29
[S10] Direct_Volume_Rendering.pdf, https://github.com/pyvista/pyvista/files/9562451/Direct_Volume_Rendering.pdf, fetched 2026-10-29
