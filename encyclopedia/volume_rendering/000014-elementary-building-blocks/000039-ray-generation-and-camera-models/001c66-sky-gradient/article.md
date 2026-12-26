# Sky Gradient

Also called: Aurora Rendering, Aurora curtains, Horizon-Zenith Gradient, Neon Sky, Sky gradient texture, Synthwave Sky Gradient, getSky

## Overview
Sky Gradient generates a dynamic sky background for raymarched scenes by interpolating between a horizon color and a zenith color based on the ray's vertical component [S1, S3, S4, unofficial]. It computes the sky color analytically from the view direction without requiring dome meshes or external texture assets [S4, S6, unofficial]. Unlike [Background Rendering](5042-background-rendering.md), which uses sampled textures or volumetric accumulation on spheres, Sky Gradient evaluates the sky color directly from the ray direction [S4, unofficial].

## How it works
**Inputs and Outputs**
- Input: Ray direction $\mathbf{d}$, Horizon color $\mathbf{C}_{horizon}$, Zenith color $\mathbf{C}_{zenith}$, and optional parameters for transition shape and ground glow [S1, S3, S4, unofficial].
- Output: Sky color $\mathbf{C}_{sky}$ [S1, S3, S4, unofficial].

**Data Structures**
No persistent data structures are required; the method is stateless and computed per-ray [G].

**Steps**
1.  **Normalize Direction**: Normalize the view direction $\mathbf{d}$ to unit length [S1, S3, S4, unofficial].
2.  **Compute Interpolation Factor**: Calculate a factor $t \in [0, 1]$ representing the blend between horizon and zenith [S1, S3, S4, unofficial]. Two standard variants exist:
    -   *Smoothstep Variant*: Softens the transition near the horizon [S1, unofficial].
        $$ t = \text{smoothstep}(0.0, 0.7, \mathbf{d}_y) $$
    -   *Linear Clamp Variant*: Maps the vertical component linearly from the full range $[-1, 1]$ to $[0, 1]$ [S3, S4, unofficial].
        $$ t = \text{clamp}(0.5 \cdot (\mathbf{d}_y + 1.0), 0.0, 1.0) $$
3.  **Apply Power Curve**: Raise $t$ to a power $p$ to adjust the blending curve [S4, unofficial].
    $$ t_{final} = t^p $$
    Typical power: $p = 0.55$ [S4, unofficial].
4.  **Interpolate Colors**: Compute the base sky color [S1, S3, S4, unofficial].
    $$ \mathbf{C}_{base} = \mathbf{C}_{horizon} \cdot (1.0 - t_{final}) + \mathbf{C}_{zenith} \cdot t_{final} $$
5.  **Add Ground Glow**: Enhance the horizon with a glow effect using the absolute vertical component [S4, unofficial].
    $$ \mathbf{C}_{glow} = \mathbf{C}_{horizon} \cdot I_{glow} \cdot (1.0 - |\mathbf{d}_y|)^{p_{glow}} $$
    Typical values: Intensity $I_{glow} = 0.4$, Power $p_{glow} = 6.0$ [S4, unofficial].
6.  **Final Color**:
    $$ \mathbf{C}_{sky} = \mathbf{C}_{base} + \mathbf{C}_{glow} $$
    [S4, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l) if l > 0.0 else (0.0, 0.0, 0.0)

def mix(a, b, t):
    return (a[0]*(1.0-t) + b[0]*t, a[1]*(1.0-t) + b[1]*t, a[2]*(1.0-t) + b[2]*t)

def clamp(x, mn, mx):
    return max(mn, min(mx, x))

def smoothstep(edge0, edge1, x):
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def compute_sky_gradient(d, horizon, zenith, use_smoothstep=True, power=1.0, glow_intensity=0.0, glow_power=6.0):
    d = normalize(d)
    y = d[1]
    if use_smoothstep:
        t = smoothstep(0.0, 0.7, y)
    else:
        t = clamp(0.5 * (y + 1.0), 0.0, 1.0)
    t_final = t ** power
    c_base = mix(horizon, zenith, t_final)
    c_glow = (0.0, 0.0, 0.0)
    if glow_intensity > 0.0:
        glow_factor = (1.0 - abs(y)) ** glow_power
        c_glow = (horizon[0]*glow_intensity*glow_factor, horizon[1]*glow_intensity*glow_factor, horizon[2]*glow_intensity*glow_factor)
    return (c_base[0]+c_glow[0], c_base[1]+c_glow[1], c_base[2]+c_glow[2])
```

**Parameters**
-   $\mathbf{C}_{horizon}$: RGB color at the horizon. Typical: $(0.80, 0.90, 1.0)$ [S1, unofficial] or $(0.55, 0.06, 0.32)$ [S4, unofficial].
-   $\mathbf{C}_{zenith}$: RGB color at the zenith. Typical: $(0.35, 0.60, 0.95)$ [S1, unofficial] or $(0.02, 0.01, 0.05)$ [S4, unofficial].
-   Transition Bounds: $(0.0, 0.7)$ for smoothstep [S1, unofficial].
-   Mix Power: $0.55$ [S4, unofficial].
-   Ground Glow Power: $6.0$, Intensity: $0.4$ [S4, unofficial].
-   Note: Source [S3, unofficial] uses a 0–255 range with bottom $(255, 100, 80)$ and top $(10, 20, 60)$.

**Edge Cases and Pitfalls**
-   **Normalization Required**: The method explicitly requires a normalized direction vector; skipping normalization distorts the vertical component mapping [S1, S3, S4, unofficial].
-   **Coordinate System**: The sign of the vertical component $\mathbf{d}_y$ depends on the camera's up vector [G].
-   **Variant Mapping**: In the linear clamp method, $\mathbf{d}_y=-1$ maps to horizon and $\mathbf{d}_y=1$ to zenith [S3, S4, unofficial]. In the smoothstep variant with bounds $(0.0, 0.7)$, values $\mathbf{d}_y \le 0$ yield horizon and $\mathbf{d}_y \ge 0.7$ yield zenith [S1, unofficial].

## Subtopics

### Sky Background with Fog Fade
Displays a sky background that fades into the horizon, controlled by a Fog slider [S5]. Real fog must be explicitly enabled for the sky background to interact correctly with volumetric scattering [S5].

### Analytic IBL
A runtime component that renders the sky background as a full-screen view-direction evaluation (no dome mesh) and derives analytic environment lighting (irradiance and specular) from Spherical Gaussian (SG) lobes [S6, unofficial]. It computes closed-form specular $L(R, roughness)$ using HLSL [S6, unofficial]. Per-layer/per-channel weights are exposed as ParamBlock entries, live via `SET_RENDERABLE_PARAM`, and are behavior-drivable [S6, unofficial]. If `promoteToLight` is set, it emits an analytic light at the lobe axis [S6, unofficial]. Unlike texture pipelines, this allows lighting-only lobes (invented fill/bounce lights with no visible source) and appearance-only features (stars that are drawn but non-lighting) [S6, unofficial].

## Operating characteristics
-   **Time Complexity**: $O(1)$ per ray [G].
-   **Memory Complexity**: $O(1)$ per ray [G].
-   **Performance**: Computation consists of a few arithmetic operations and trigonometric functions [G].
-   **Strengths**: Deterministic output for identical inputs [S4, unofficial].
-   **Limitations**: Cannot represent complex sky features like clouds or sun disks without additional shaders [S1, S4, unofficial].
-   **When to Use**: Simple environments or stylized graphics where performance is prioritized [G].

## Background
Sky Gradient is a common technique in real-time graphics and raymarching for generating sky backgrounds [S1, S2, S3, S4, unofficial]. It is often used in voxel engines and procedural rendering contexts where simplicity and performance are prioritized over photorealism [S1, S2, S3, S4, unofficial]. The method is closely related to "Aurora" effects, where sine waves are applied to the view direction to create curtain-like patterns, though the basic gradient is a simpler linear or smoothstep interpolation [S2, unofficial]. It is also a foundational component in Analytic IBL systems, where the sky color is derived from Spherical Gaussian lobes [S6, unofficial].

## Sources
[S1] Delyc/rayMarched-volumetric-rendering, https://github.com/Delyc/rayMarched-volumetric-rendering, fetched 2026-10-26 (unofficial)
[S2] DanielWLiu07/voxel-engine, https://github.com/DanielWLiu07/voxel-engine, fetched 2026-10-26 (unofficial)
[S3] TakTikFR/Volumetric-Path-Tracing, https://github.com/TakTikFR/Volumetric-Path-Tracing, fetched 2026-10-26 (unofficial)
[S4] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
[S5] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
[S6] Spherical-Gaussian sky + authorable environment lighting (umbrella), https://github.com/brooteskan/wozzits/issues/220, fetched 2026-10-28 (unofficial)
