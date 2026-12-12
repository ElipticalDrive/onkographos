# Dynamic Luminance Information (DLI) Smoke Animation

Also called: DLI compositing method, Illusive smoke animation

## Overview
Dynamic Luminance Information (DLI) Smoke Animation is a technique for creating the illusion of volumetric smoke animation by compositing a time-varying 2D luminance layer onto a static Computer Graphics (CG) base image [S1]. It solves the problem of high computational cost associated with frame-by-frame volume rendering of participating media [S1]. Unlike standard Direct Volume Ray Casting [19-direct-volume-ray-casting.md], which requires full integration for every frame due to medium movement, DLI renders a single static base image and overlays a procedurally generated noise texture, significantly shortening creation time while preserving perceptual quality [S1].

## How it works
The method operates in two main phases: base image generation and DLI compositing.

**Inputs and Outputs**
*   **Inputs:** CG scene geometry and lighting parameters, reference extinction coefficient $\sigma_0$, target extinction coefficient $\sigma_0'$, frame number $f$, and number of octaves $O$ [S1].
*   **Outputs:** A final animated image sequence where smoke appears to move over the static CG scene [S1].

**Data Structures**
*   **Base Image:** A 2D grid of RGB color values, rendered without participating media effects [S1].
*   **DLI Layer:** A 2D grid of values where each pixel stores a luminance value between 0 and 1 [S1]. This layer is generated per frame.

**Steps**
1.  **Render Base Image:** Render a single still image of the CG scene without considering the smoke medium using Multiplexed Metropolis Light Transport (MMLT) [S1].
2.  **Calculate Ratio:** Compute the ratio $r$ of the reference extinction coefficient to the target extinction coefficient:
    $$ r = \frac{\sigma_0}{\sigma_0'} $$
    This ratio determines the scaling factor for the luminance layer [S1].
3.  **Generate Noise:** Generate a Perlin noise image using the vertical and horizontal coordinates of the reference image ($x, y$) as spatial arguments and the frame number ($f$) as the time argument, with $O$ octaves [S1].
4.  **Apply Corrections:** Apply gamma correction and depth correction to the generated noise image [S1].
5.  **Composite:** Overlay the corrected DLI layer onto the base image. The luminance $L$ of the DLI is determined from the ratio $r$ [S1].

**Formulas**
*   Ratio: $r = \frac{\sigma_0}{\sigma_0'}$, where $\sigma_0$ is the reference extinction coefficient and $\sigma_0'$ is the target extinction coefficient [S1].
*   Luminance: $L$ is derived from $r$ to scale the DLI layer [S1].

**Parameters**
*   $x, y$: Vertical and horizontal coordinates of the reference image, used as spatial arguments for Perlin noise [S1].
*   $f$: Frame number of the DLI, used as the time argument for Perlin noise [S1].
*   $O$: Number of octaves in the octave Perlin noise [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_dli_smoke_animation(scene, sigma_0, sigma_0_prime, num_frames, octaves):
    # Step 1: Render base image without medium using MMLT
    # [S1] MMLT algorithm details are not provided in the sources
    base_image = render_mmlt(scene)
    base_depth = get_depth_buffer(base_image) # [G] Standard renderer depth pass

    ratio = sigma_0 / sigma_0_prime # Step 2: Calculate ratio r

    frames = []
    for f in range(num_frames):
        # Step 3: Generate Perlin noise DLI layer
        dli_layer = generate_octave_perlin_noise(
            width=base_image.width,
            height=base_image.height,
            time_arg=f,
            octaves=octaves
        )

        # Step 4: Apply corrections
        dli_layer = apply_gamma_correction(dli_layer) # [G] Standard gamma correction
        dli_layer = apply_depth_correction(dli_layer, base_depth) # [G] Depth-based scaling

        # Scale luminance by ratio r
        dli_layer = dli_layer * ratio

        # Step 5: Composite
        final_frame = composite(base_image, dli_layer) # [G] Additive blending
        frames.append(final_frame)
    return frames

def render_mmlt(scene):
    # [S1] Renders CG scene using Multiplexed Metropolis Light Transport without participating media
    pass

def get_depth_buffer(image):
    # [G] Extracts depth buffer from rendered image
    pass

def generate_octave_perlin_noise(width, height, time_arg, octaves):
    noise_image = [[0.0] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            noise_image[y][x] = perlin_noise(x, y, time_arg, octaves)
    return noise_image

def perlin_noise(x, y, t, octaves):
    # [G] Standard octave Perlin noise
    value = 0.0
    amp = 1.0
    freq = 1.0
    for _ in range(octaves):
        value += amp * _perlin_sample(x * freq, y * freq, t * freq)
        amp *= 0.5
        freq *= 2.0
    return value

def _perlin_sample(x, y, t):
    # [G] Standard Perlin noise gradient evaluation
    return (hash(x) + hash(y) + hash(t)) % 1.0

def apply_gamma_correction(image):
    # [G] Applies gamma correction (gamma=2.2)
    return [[max(0.0, min(1.0, v ** 0.4545)) for v in row] for row in image]

def apply_depth_correction(image, depth_buffer):
    # [G] Scales luminance by depth to simulate volumetric attenuation
    return [[v * (1.0 / (d + 1.0)) for v, d in zip(row, depth_row)] for row, depth_row in zip(image, depth_buffer)]

def composite(base, dli):
    # [G] Overlays DLI luminance onto base image
    return [[base[y][x] + dli[y][x] for x in range(len(base[0]))] for y in range(len(base))]
```

**Edge Cases and Pitfalls**
*   **Depth Correction:** Requires access to the depth buffer of the base image; if unavailable, depth correction cannot be applied, potentially reducing realism [S1].

## Operating characteristics
*   **Time Complexity:** Rendering time is dominated by the single MMLT base image render [S1]. DLI layer generation scales with image dimensions and frame count, but is significantly faster than full volume rendering per frame [S1].
*   **Memory Complexity:** Requires storing the base image, depth buffer, and current DLI layer [S1].
*   **Performance:** Significantly reduces creation time compared to frame-by-frame volume rendering [S1].
*   **Strengths:** Low computational cost; preserves perceptual quality of smoke movement; suitable for CG animations [S1].
*   **Limitations:** Does not account for dynamic lighting interactions with moving smoke; relies on a static base image, limiting camera movement [S1].
*   **When to Use:** When creating CG animations with volumetric smoke where real-time or near-real-time rendering is required [S1].
*   **When Not to Use:** When accurate physical interaction between smoke and dynamic lighting is required [S1].

## Background
The method was proposed to address the high computational cost of volume rendering for smoke animations [S1]. It builds on the concept of "HenGenTou," which projects DLI onto real-world still images, but extends it to Computer Graphics (CG) still images [S1]. The technique uses Multiplexed Metropolis Light Transport (MMLT) for the base image, combining Markov chain Monte Carlo methods with multi-focused sampling to efficiently construct light paths [S1].

## Sources
[S1] Visual Expression of Volumetric Smoke Animation by Dynamic Luminance Information, https://doi.org/10.12792/icisip2019.023, fetched 2026-10-28
