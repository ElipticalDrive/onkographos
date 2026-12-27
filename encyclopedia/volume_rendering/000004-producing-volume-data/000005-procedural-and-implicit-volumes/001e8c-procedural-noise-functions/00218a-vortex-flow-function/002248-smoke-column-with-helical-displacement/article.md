# Smoke Column with Helical Displacement


## Overview
Creates a single column of rising smoke by deforming a vertical cylinder, simulating natural dispersion, turbulence, and swirling motion [S1, unofficial]. It differs from its parent [Vortex Flow Function](2538-vortex-flow-function.md) by explicitly combining a height-dependent density falloff and turbulence increase with a vertical helical displacement field to bend and swirl the column, rather than relying solely on rotational flow around a static axis [S1, unofficial].

## How it works
**Inputs:**
- Point position $P = (x, y, z)$ in world or local space [G].
- Cylinder axis direction (typically $Z$ or $Y$) [G].
- Cylinder base radius $R_0$ [G].
- Column height $H$ [G].
- Time parameter $t$ (for animation) [G].
- Helix tightness $k$ and rotation speed $\omega$ [G].
- Procedural noise function $N(x, y, z, t)$ [G].

**Outputs:**
- Density value $\rho$ at point $P$ [G].

**Data Structures:**
- Stateless procedural evaluation; no auxiliary data structures or grids required [G].

**Steps:**
1. **Height Normalization:** Compute normalized height $h = z / H$. If $z < 0$ or $z > H$, return $\rho = 0$ [G].
2. **Helical Displacement:** Apply a vertical helix to displace the point's horizontal coordinates before calculating the distance from the center of the cylinder [S1, unofficial]. Compute radial distance $r = \sqrt{x^2 + y^2}$ and azimuth $\phi = \operatorname{atan2}(y, x)$. Calculate angular offset $\Delta\theta = k \cdot h + \omega \cdot t$. The displaced azimuth is $\phi' = \phi + \Delta\theta$. Because rotation around the cylinder axis preserves radial distance, the distance from the center is $d = r$ [G].
3. **Turbulence:** Increase turbulence as a function of height to simulate air currents [S1, unofficial]. Scale the noise evaluation $N(x, y, z, t)$ by $h$ and add it to the radial distance to simulate turbulent dispersion [G].
4. **Density Calculation:** Decrease density as a function of height to simulate dispersion [S1, unofficial]. Compute $\rho = (1 - h) \cdot \exp\left(-\frac{d_{\text{eff}}^2}{2 R_0^2}\right)$, where $d_{\text{eff}} = r + h \cdot N(x, y, z, t)$ [G].
5. **Boundary Handling:** Points outside the vertical bounds or with negative height return zero density [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def smoke_column_density(P, R0, H, k, omega, t, noise_func):
    x, y, z = P
    if z < 0 or z > H:
        return 0.0
    h = z / H
    r = math.sqrt(x * x + y * y)
    phi = math.atan2(y, x)
    delta_theta = k * h + omega * t
    # Rotation preserves radial distance from the cylinder axis
    d = r
    # Turbulence increases with height to simulate air currents
    noise_val = noise_func(x, y, z, t)
    d_effective = d + h * noise_val
    # Density decreases with height to simulate dispersion
    height_falloff = 1.0 - h
    radial_falloff = math.exp(-(d_effective * d_effective) / (2 * R0 * R0))
    return height_falloff * radial_falloff
```

**Parameters:**
- $R_0$: Base radius. Typical value: Not given in the sources.
- $H$: Column height. Typical value: Not given in the sources.
- $k$: Helix tightness. Typical value: Not given in the sources.
- $\omega$: Rotation speed. Typical value: Not given in the sources.
- Noise function: Procedural noise (e.g., Perlin or simplex noise). Typical value: Not given in the sources [G].

**Pitfalls:**
- Precision at the cylinder axis ($r=0$): `atan2` handles the singularity robustly without division by zero [G].
- Density falloff: Ensure the radial Gaussian width scales appropriately with $R_0$ to avoid overly sharp or diffuse edges [G].

## Subtopics

### [Procedural Flame Density & Color Shader](3033-procedural-flame-density-color-shader.md)
Computes the density and color of a procedural flame volume by deforming a base helical flow path with height-scaled turbulence and applying spatial attenuation ramps. It builds on [Smoke Column with Helical Displacement](2743-smoke-column-with-helical-displacement.md) by adding complex shaping via sine waves and a lookup table, while explicitly handling vertical fading and minimum density thresholds to create a realistic fire appearance. It differs from its parent by introducing a multi-stage attenuation process (horizontal and vertical) and a direct density-to-color mapping that shifts from yellow to red based on density values.

### Synapse Volume Construction
Construction of volumetric emission objects (synapses) connecting an inner sphere to an outer sphere, simulating light-emitting plasma [S2, unofficial]. It defines the base geometry as a straight line from the inner sphere to the outer sphere representing a plasma strand (synapse) taking the shortest distance path [S2, unofficial]. It adds seven layered randomization factors to each synapse: A. Circular randomization function offsetting end points [S2, unofficial]. B. Curve amplitude offset using sinusoidal curves to simulate randomization of the synapse path [S2, unofficial]. C. Width offset to simulate varying intensity and thickness of the synapse along the length [S2, unofficial]. D. Gaussian distribution and color gradients between Electric Blue and Neon Pink along the length of the synapse [S2, unofficial]. E. Endpoint artefacts created by exponential expansion of the synapse when closer to the ends to show surface diffusion effect [S2, unofficial]. F. Surface illumination along the outer sphere to simulate sub-surface emission from the plasma globe [S2, unofficial]. Parameters include 82 instances of the synapse object and a color gradient between Electric Blue and Neon Pink [S2, unofficial].

### Gradient Driven Displacement
A displacement technique requiring a monochrome texture map [S3]. The displacement amount is the texture's brightness at each point [S3]. Each point of the fluid is shifted along the gradient of the Surface channel, meaning each point in space could have a different displacement direction [S3]. Suitable for smoke and fire [S3]. The parameter `displ2` specifies the displacement technique, with 'Gradient driven' being one option [S3].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, as it is a procedural function [G].
- **Memory Complexity:** $O(1)$, no data structures required [G].
- **Performance:** Fast to evaluate; noise and trigonometric operations add minor overhead compared to simple radial falloffs [G].
- **Strengths:** Simple to implement, produces realistic swirling smoke columns, easily animatable via time parameter [G].
- **Limitations:** Lacks complex internal structures (e.g., eddies) unless enhanced with noise. The helical displacement may not accurately simulate all types of turbulent flow [G].
- **When to use:** When a simple, animated smoke column with swirling motion is needed [G].
- **When not to use:** When complex, non-helical turbulence or detailed internal structures are required [G].

## Background
Described in procedural modeling of gases and fluids [S1, unofficial]. The method is similar to steam rising procedures but adapted for smoke with added helical displacement for bending and swirling [S1, unofficial]. It is used in computer graphics for simulating smoke columns in animations and visual effects [G].

## Sources
[S1] Procedural Modeling, Animation, and Rendering of Gases, Fluids, and Textures, https://www.researchgate.net/profile/David-Ebert-4/publication/2786953_Procedural_Modeling_Animation_and_Rendering_of_Gases_Fluids_and_Textures/links/00b7d51a73e42a3c4e000000/Procedural-Modeling-Animation-and-Rendering-of-Gases-Fluids-and-Textures.pdf, fetched 2026-10-31 (unofficial)
[S2] Home, https://graphics.cg.uni-saarland.de/competition/cg1-2018/original/groupR_web/, fetched 2026-10-28 (unofficial)
[S3] FireSmoke Rendering - Phoenix for 3ds Max, https://documentation.chaos.com/space/PHX4MAX/124396558, fetched 2026-10-27
