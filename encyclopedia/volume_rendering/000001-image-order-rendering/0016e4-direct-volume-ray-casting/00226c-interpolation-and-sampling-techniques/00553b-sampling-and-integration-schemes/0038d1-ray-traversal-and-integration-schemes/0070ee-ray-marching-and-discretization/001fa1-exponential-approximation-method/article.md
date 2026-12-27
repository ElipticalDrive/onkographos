# Exponential Approximation Method

Also called: EAM, EAMGenerate, EAMRender, EAMRenderer, Exponential Attenuation Model

## Overview
The Exponential Approximation Method (EAM) is a direct volume ray casting technique that approximates the continuous light attenuation integral using discrete steps and an exponential transmittance model [S1, S2, unofficial]. It differs from standard linear alpha compositing by scaling sampled alpha values by a step-size-dependent correction factor, allowing larger steps while approximating exponential decay [S1, S2, unofficial]. It terminates early when accumulated alpha exceeds 0.99 [S2, unofficial]. It builds on [Ray Marching and Discretization](2788-ray-marching-and-discretization.md) and is closely related to [Front-to-Back Volume Rendering](2350-front-to-back-volume-rendering.md), [Fixed Step Ray Marching](3136-fixed-step-ray-marching.md), and Volume Ray Casting.

## How it works
**Inputs and Outputs**
*   **Input:** A 3D volume texture (scalar density field), a transfer function (mapping density to color and opacity), camera ray endpoints `vRayFrom` and `vRayTo`, intersection interval `tbounds`, and rendering parameters `uStepSize`, `uAlphaCorrection` (or `uExtinction`), `uOffset` [S1, S2, unofficial].
*   **Output:** A 2D image pixel (RGBA color) [S1, S2, unofficial].

**Data Structures**
*   **Volume Texture:** A 3D texture object storing scalar density values, sampled at the red channel (`.r`) [S1, unofficial].
*   **Transfer Function:** A 1D or 2D texture mapping density values to RGBA color, sampled at `vec2(val, 0.5)` [S1, unofficial].
*   **Ray Parameters:**
    *   `vRayFrom`, `vRayTo`: Unprojected ray endpoints in volume space [S1, S2, unofficial].
    *   `tbounds`: Intersection interval $[t_{min}, t_{max}]$ of the ray with the unit cube [S1, unofficial].
    *   `uStepSize`: Normalized step size in the range $[0, 1]$ representing the fraction of the total ray length per step [S1, unofficial].
    *   `uAlphaCorrection` / `uExtinction`: Correction factor applied to alpha [S1, S2, unofficial]. Source [S1, unofficial] uses `uAlphaCorrection`. Source [S2, unofficial] uses `uExtinction` [S1, S2, unofficial].
    *   `uOffset`: Initial offset parameter used in [S2, unofficial] [S2, unofficial].

**Numbered Steps**
1.  **Unproject and Intersect:** Unproject the screen coordinate to obtain the ray endpoints `vRayFrom` and `vRayTo` [S1, S2, unofficial]. Intersect the ray with the unit cube [S1, S2, unofficial]. If no intersection is found ($t_{min} \ge t_{max}$), output black [S1, S2, unofficial].
2.  **Initialize Ray Segment:** Compute the start and end points of the ray segment within the volume: $\text{ray\_from} = \text{mix}(vRayFrom, vRayTo, t_{min})$ and $\text{ray\_to} = \text{mix}(vRayFrom, vRayTo, t_{max})$ [S1, unofficial]. Compute the physical length of the ray segment: $L = \text{distance}(\text{ray\_from}, \text{ray\_to})$ [S1, unofficial]. Compute the step length in world units: $\text{rayStepLength} = L \times uStepSize$ [S1, unofficial].
3.  **Initialize Accumulator and Progress:** Initialize the accumulator $\text{acc}$ to $(0, 0, 0, 0)$ [S1, S2, unofficial]. Initialize the normalized progress parameter $t$. In [S1, unofficial], $t$ starts at $0.0$. In [S2, unofficial], $t$ starts at $uStepSize \times uOffset$ [S1, S2, unofficial].
4.  **Ray Marching Loop:** While $t < 1.0$ and $\text{acc}.a < 0.99$:
    1.  Compute position: $\text{pos} = \text{mix}(\text{ray\_from}, \text{ray\_to}, t)$ [S1, S2, unofficial].
    2.  Sample volume: $\text{val} = \text{texture}(uVolume, \text{pos}).r$ [S1, S2, unofficial].
    3.  Sample transfer function: $\text{colorSample} = \text{texture}(uTransferFunction, \text{vec2}(\text{val}, 0.5))$ [S1, S2, unofficial].
    4.  Compute effective alpha: $\alpha = \text{colorSample}.a \times \text{rayStepLength} \times uAlphaCorrection$ (or `uExtinction` in [S2, unofficial]) [S1, S2, unofficial].
    5.  Scale color and alpha: $\text{colorSample}.rgb \times= \alpha$ and $\text{colorSample}.a \times= \alpha$ [S1, S2, unofficial].
    6.  Composite using front-to-back: $\text{acc}.rgb += (1.0 - \text{acc}.a) \times \text{colorSample}.rgb$ and $\text{acc}.a += (1.0 - \text{acc}.a) \times \text{colorSample}.a$ [S1, S2, unofficial].
    7.  Increment progress: $t += uStepSize$ [S1, S2, unofficial].
5.  **Post-Processing:** If $\text{acc}.a > 1.0$, divide $\text{acc}.rgb$ by $\text{acc}.a$ to correct over-saturation [S1, S2, unofficial]. Output $\text{acc}.rgb$ with alpha $1.0$ [S1, S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_exponential_approximation(v_ray_from, v_ray_to, tbounds, u_step_size, u_alpha_correction, u_offset, volume_texture, transfer_function):
    # 1. Check intersection with unit cube
    if tbounds[0] >= tbounds[1]:
        return vec4(0.0, 0.0, 0.0, 0.0)

    # 2. Compute ray segment endpoints and step length
    ray_from = mix(v_ray_from, v_ray_to, tbounds[0])
    ray_to = mix(v_ray_from, v_ray_to, tbounds[1])
    ray_length = distance(ray_from, ray_to)
    ray_step_length = ray_length * u_step_size

    # 3. Initialize accumulator and progress
    accumulator = vec4(0.0, 0.0, 0.0, 0.0)
    t = 0.0  # S1 uses 0.0; S2 uses u_step_size * u_offset [S1, S2, unofficial]

    # 4. Ray marching loop
    while t < 1.0 and accumulator.a < 0.99:
        pos = mix(ray_from, ray_to, t)
        val = volume_texture.sample(pos).r
        color_sample = transfer_function.sample(vec2(val, 0.5))

        alpha = color_sample.a * ray_step_length * u_alpha_correction
        color_sample.rgb *= alpha
        color_sample.a *= alpha

        accumulator.rgb += (1.0 - accumulator.a) * color_sample.rgb
        accumulator.a += (1.0 - accumulator.a) * color_sample.a

        t += u_step_size

    # 5. Post-processing
    if accumulator.a > 1.0:
        accumulator.rgb /= accumulator.a
    return vec4(accumulator.rgb, 1.0)
```

**Parameters**
*   `uStepSize`: Normalized step size in the range $[0, 1]$ [S1, unofficial].
*   `uAlphaCorrection` / `uExtinction`: Correction factor applied to alpha [S1, S2, unofficial]. In [S1, unofficial] it is `uAlphaCorrection`. In [S2, unofficial] it is `uExtinction` [S1, S2, unofficial].
*   `uOffset`: Initial offset parameter used in [S2, unofficial] [S2, unofficial].

**Edge Cases and Pitfalls**
*   **No Intersection:** If the ray does not intersect the volume cube, the method outputs black [S1, S2, unofficial].
*   **Over-saturation:** If the step size or correction factor is too high, `accumulator.a` can exceed 1.0, requiring RGB normalization [S1, S2, unofficial].
*   **Early Termination:** The loop stops when `accumulator.a` exceeds 0.99 [S1, S2, unofficial].
*   **Precision:** Not given in the sources.

## Operating characteristics
Not given in the sources.

## Background
The Exponential Approximation Method is a practical approach to direct volume rendering based on the principle of alpha compositing with an approximation of the transmittance integral [S1, S2, unofficial]. It is implemented in open-source projects such as `rokcej/volumetric-ray-casting` and `terier/vpt` [S1, S2, unofficial]. The specific implementation details (e.g., `uAlphaCorrection` vs `uExtinction` and initial $t$ offset) vary between projects, but the core algorithm remains consistent [S1, S2, unofficial].

## Sources
[S1] rokcej/volumetric-ray-casting, https://github.com/rokcej/volumetric-ray-casting, fetched 2026-10-26 (unofficial)
[S2] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
