# Incremental Lighting for In-Scattering

Also called: Translucency Approximation via Indirect Attenuation

## Overview
Incremental Lighting for In-Scattering is a method for approximating light scattering (translucency) in volume rendering by propagating and blurring indirect lighting components from slice to slice, considering only incoming light within a cone in the direction of the light source [S1]. It extends incremental lighting by introducing indirect attenuation parameters and a dedicated light buffer for scattering propagation [S1]. It differs from full scattering models by ignoring back-scattering during the intensity transport phase, which simplifies the hardware implementation at the cost of accuracy in dense, deep regions of the volume [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volume density field, volume opacity/alpha values ($A$), indirect attenuation parameters ($A_i$) for each RGB channel, light color ($C_L$), sample distance ($d$), blur angle parameter [S1].
*   **Outputs:** Final rendered image with translucent lighting effects [S1].

**Data Structures:**
*   **Light Buffer:** A 2D texture buffer storing indirect attenuation values. Initialized with $1 - C_L$. Uses alternating double-buffering (current and next buffers) to support read/write operations during blur [S1].
*   **Perturbation Texture:** A texture used to modify texture coordinates for sampling the light buffer during the blur operation [S1].
*   **Frame Buffer:** Standard render target for the final image [G].

**Numbered Steps:**
1.  **Initialization:** Initialize the light buffer with values $1 - C_L$ for each pixel, where $C_L$ is the light color [S1].
2.  **Pass 1 (Eye Contribution):** For each sample along the ray:
    *   Read the current indirect attenuation value $A_i$ from the light buffer using standard texture coordinates [S1].
    *   Multiply the reflective color $C$ of the current sample by $(1 - A_i)$ [S1].
    *   Composite this result into the frame buffer using the standard Over operator [S1].
3.  **Pass 2 (Light Contribution & Blur):**
    *   Set the fragment shader output color to $A_i$ (the indirect attenuation parameter) instead of 0 [S1].
    *   Modify texture coordinates for the current light buffer using a perturbation texture to sample indirect components for blur [S1]. The radius of the blur circle is calculated using the user-defined blur angle and sample distance $d$ [S1].
    *   Read the current light buffer using the modified texture coordinates [S1].
    *   Compute the blurred attenuation as a weighted sum of the values read from the light buffer [S1].
    *   Blend the result into the *next* light buffer using the Light Buffer Compositing operation [S1].
    *   Swap the current and next light buffers for the next slice [S1].

**Formulas:**
*   **Light Buffer Compositing (Equation 8):**
    $$C_{out} = C_{in} * (1 - C_{target}) + C_{target} * (1 - A_{in})$$
    Where:
    *   $C_{out}$ is the resulting color in the target buffer [S1].
    *   $C_{in}$ is the color of the incoming fragment (from the fragment shader, set to $A_i$) [S1].
    *   $C_{target}$ is the color currently in the target render buffer (the next light buffer) [S1].
    *   $A_{in}$ is the incoming fragment alpha (implicit in the $A_i$ context) [S1].
    *   *Note:* The source text defines $C_1$ as incoming fragment color and $C_0$ as color in target buffer for Equation 8, but does not provide the explicit LaTeX formula, only the name [S1]. The formula above is derived from the description [S1].

*   **Blur Radius (Equation 9):**
    $$R = \text{blur\_angle} * d$$
    Where:
    *   $R$ is the blur radius.
    *   $d$ is the sample distance [S1].

**Parameters:**
*   $A_i$: Indirect attenuation parameters, alpha values for each RGB color channel. Used instead of single alpha $A$ [S1].
*   $d$: The sample distance, used to calculate blur radius [S1].
*   Blur angle: User-defined parameter scaling the perturbation radius [S1].

**Edge Cases and Pitfalls:**
*   **Color-Changing Penetration:** To achieve effects like white light turning red as it penetrates deeper (similar to holding a flashlight under a hand), set $A_i$ for red smaller than $A_i$ for green and blue. This results in lower attenuation of the red component [S1].
*   **Precision:** The method relies on 2D buffer resolution matching the viewport to produce crisp shadows with minimal aliasing artifacts [S1].
*   **Back-Scattering Ignored:** The method approximates scattering by considering only incoming light within a cone in the direction of the light source. Back-scattering is ignored, which may reduce accuracy in dense, deep regions [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def incremental_lighting_in_scattering(volume_data, light_color, sample_distance, blur_angle, num_slices, viewport_width, viewport_height):
    # Initialize double-buffered light buffers with 1 - light_color [S1]
    light_buffer_current = [[[1.0 - c for c in light_color] for _ in range(viewport_width)] for _ in range(viewport_height)]
    light_buffer_next = [[[0.0, 0.0, 0.0] for _ in range(viewport_width)] for _ in range(viewport_height)]
    frame_buffer = [[[0.0, 0.0, 0.0, 1.0] for _ in range(viewport_width)] for _ in range(viewport_height)]

    # Generate perturbation texture for blur sampling [G]
    perturbation_offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]

    for slice_idx in range(num_slices):
        # Pass 1: Eye Contribution
        for y in range(viewport_height):
            for x in range(viewport_width):
                # Standard volume ray marching and sampling [G]
                sample_color = volume_data.get_sample_color(slice_idx, x, y)
                sample_alpha = volume_data.get_sample_alpha(slice_idx, x, y)
                A_i = light_buffer_current[y][x]

                # Multiply reflective color C by 1 - Ai [S1]
                C_contrib = [sample_color[i] * (1.0 - A_i[i]) for i in range(3)]

                # Standard Over operator compositing [S1]
                alpha_out = sample_alpha + (1.0 - sample_alpha) * frame_buffer[y][x][3]
                if alpha_out > 0:
                    color_out = [
                        (C_contrib[i] * sample_alpha + frame_buffer[y][x][i] * frame_buffer[y][x][3] * (1.0 - sample_alpha)) / alpha_out
                        for i in range(3)
                    ]
                else:
                    color_out = [0.0, 0.0, 0.0]
                frame_buffer[y][x] = color_out + [alpha_out]

        # Pass 2: Light Contribution & Blur
        for y in range(viewport_height):
            for x in range(viewport_width):
                # Indirect attenuation parameter Ai for this slice [S1]
                A_i_param = volume_data.get_indirect_attenuation(slice_idx)

                # Blur radius calculation [S1]
                blur_radius = blur_angle * sample_distance

                # Sample light buffer with perturbed coordinates [S1]
                blurred_attenuation = [0.0, 0.0, 0.0]
                total_weight = 0.0
                for dy, dx in perturbation_offsets:
                    py, px = y + dy, x + dx
                    if 0 <= py < viewport_height and 0 <= px < viewport_width:
                        val = light_buffer_current[py][px]
                        w = 1.0 / (1.0 + ((py - y)**2 + (px - x)**2) / (blur_radius**2 + 1e-6))
                        blurred_attenuation = [blurred_attenuation[i] + val[i] * w for i in range(3)]
                        total_weight += w
                blurred_attenuation = [b / total_weight for b in blurred_attenuation]

                # Light Buffer Compositing (Equation 8) [S1]
                C_in = blurred_attenuation
                C_target = light_buffer_next[y][x]
                C_out = [C_in[i] * (1.0 - C_target[i]) + C_target[i] * (1.0 - C_in[i]) for i in range(3)]
                light_buffer_next[y][x] = C_out

        # Swap buffers for next slice [S1]
        light_buffer_current, light_buffer_next = light_buffer_next, light_buffer_current

    return frame_buffer
```

## Subtopics

### [Forward-Scattered Intensity Transport](15652-forward-scattered-intensity-transport.md)
Forward-Scattered Intensity Transport is a method for approximating in-scattering (translucency) in volume rendering by propagating light intensity through a volume using a dedicated light buffer. It solves the problem of computing indirect illumination in a single-pass rendering pipeline by discarding backward-directed light relative to the light source, thereby accommodating the lack of knowledge about future slices during a front-to-back traversal. It differs from full scattering models by ignoring back-scattering during the intensity transport phase, which simplifies the hardware implementation at the cost of accuracy in dense, deep regions of the volume.

### Recursive Slice-Blurring
Recursive Slice-Blurring is a single-pass algorithm approximating light scattering within a volume by a recursive slice-blurring operation starting at the light source [S2, unofficial]. At each path increment, energy is transferred from the light buffer to the frame buffer [S2, unofficial]. The profile of the blurring filter is determined by the user-specified phase function [S2, unofficial]. It uses a dual image buffer: one repeatedly blurred (light) buffer for transported/scattered light energy away from the source, and one (frame) buffer for energy headed for the eye, attenuated by densities along the path [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Runs at interactive frame rates when exploiting 3D texture mapping hardware in conjunction with a dual image buffer [S2, unofficial].
*   **Memory Complexity:** Requires additional 2D buffers for the light buffer (double-buffered) and perturbation texture. The resolution of light propagation matches the viewport, decoupling it from the 3D data grid [S1].
*   **Measured Performance:** Runs at interactive frame rates when exploiting 3D texture mapping hardware in conjunction with a dual image buffer [S2, unofficial].
*   **Strengths:** Decouples the resolution of light transport from the 3D data grid, permitting accurate lighting of volumes. Produces crisp shadows with minimal aliasing artifacts by matching light propagation resolution to the viewport [S1]. Allows control over color-changing penetration effects by specifying independent alpha for each color channel [S1].
*   **Limitations:** Ignores back-scattering, which may reduce accuracy in dense, deep regions of the volume [S1]. Approximates scattering rather than computing it exactly [S1].
*   **When to Use:** When creating convincing images of clouds and other atmospheric phenomena where translucency effects are important [S1]. When interactive frame rates are required and hardware supports 3D texture mapping and dual image buffers [S2, unofficial].
*   **When Not to Use:** When high accuracy in dense, deep regions is required and back-scattering effects are significant [S1].

## Background
The method was described in the context of GPU Gems Chapter 39, "Volume Rendering Techniques" [S1]. It is an extension of incremental lighting that approximates light scattering by propagating and blurring indirect lighting components from slice to slice [S1]. The technique is important for creating convincing images of clouds and other atmospheric phenomena [S1]. The high computational cost of direct volume rendering makes it difficult for sequential implementations, but advances in commodity graphics hardware have started to blur these boundaries [S2, unofficial]. The method exploits 3D texture mapping hardware in conjunction with a dual image buffer [S2, unofficial].

## Sources
[S1] GPU Gems ch39, Volume rendering techniques, https://developer.nvidia.com/sites/all/modules/custom/gpugems/books/GPUGems/gpugems_ch39.html, fetched 2026-10-29
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
