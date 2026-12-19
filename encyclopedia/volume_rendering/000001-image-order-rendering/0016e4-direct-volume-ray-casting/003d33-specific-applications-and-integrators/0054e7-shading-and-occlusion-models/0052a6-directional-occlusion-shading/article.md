# Directional Occlusion Shading

Also called: DOS, Directional Occlusion, Directional Occlusion Shading Model, Schott et al, Slice-based directional occlusion shading, VolAO

## Overview
Directional Occlusion Shading (DOS) is a slice-based technique that integrates soft shadowing effects and first-order scattering into direct volume rendering by exploiting a backward-peaked cone phase function [S1, S5]. It provides perceptual depth cues similar to ambient occlusion for both solid and transparent surface-like features without requiring precomputation, allowing for interactive editing of transfer functions and clipping planes [S5]. Unlike standard ambient occlusion which considers the full sphere, DOS restricts occlusion calculation to a view-oriented cone, and unlike half-angle slicing, it does not adapt the slicing axis to the light position, binding the light source to the camera position [S1][S4, unofficial][S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset (scalar or multivariate), a transfer function mapping data values to color and opacity ($\sigma_a, \sigma_s$), an aperture angle $\theta \in [0, \pi/2)$, and an inter-slice distance $d$ [S5].
*   **Output:** A final color buffer (Eye buffer) and an occlusion factor buffer [S5].

**Data Structures:**
*   **Volume Texture:** 3D texture storing the scalar/multivariate data [G].
*   **Eye Buffer:** Floating-point buffer (typically 16-bit precision) storing the accumulated radiance $L$ and opacity $\alpha$ for the current slice [S5].
*   **Occlusion Buffers:** Two floating-point buffers (Current and Next) storing the fractional visibility (occlusion factor) $V$. These are swapped after each slice [S5].
*   **Sample Grid:** A uniform grid of sample positions on a disk, defined by resolution $N \times N$ (e.g., 2x2, 4x4, 8x8) [S5][S6, unofficial].

**Formulas:**
The model is derived from the Radiative Transport Equation (RTE) [S5].
1.  **Transmittance:** $T(\vec{x}_a, \vec{x}_b) = e^{-\tau(\vec{x}_a, \vec{x}_b)}$, where optical thickness $\tau(\vec{x}_a, \vec{x}_b) = \int_{\vec{x}_a}^{\vec{x}_b} \sigma_t(\vec{x}) d\vec{x}$ and $\sigma_t = \sigma_a + \sigma_s$ [S5].
2.  **Phase Function:** A backward-peaked cone phase function $\Phi_\theta(\vec{\omega}, \vec{\omega}_i)$ defines the occlusion cone, where $\vec{\omega}$ is the viewing direction and $\vec{\omega}_i$ are incoming directions [S5]:
    $$
    \Phi_\theta(\vec{\omega}, \vec{\omega}_i) = \begin{cases} \frac{1}{2\pi(1-\cos \theta)} & \text{if } \langle \vec{\omega}, \vec{\omega}_i \rangle > \cos(\theta) \\ 0 & \text{otherwise} \end{cases}
    $$
3.  **In-scattered Radiance Approximation:** The medium does not emit light ($L_e = 0$) [S5]. In-scattered radiance $L_i$ is approximated as the product of constant ambient radiance $L_a$ and fractional visibility $V$ [S5]:
    $$
    L_i(\vec{x}', \vec{\omega}) = L_a V(\vec{x}', \vec{\omega})
    $$
4.  **Fractional Visibility:** $V$ is the integral of transmittance over the cone directions [S5]:
    $$
    V(\vec{x}', \vec{\omega}) = \int_{4\pi} T(\vec{x}', \vec{x}_{0,i}) \Phi_\theta(\vec{\omega}, \vec{\omega}_i) d\vec{\omega}_i
    $$
    where $\vec{x}_{0,i}$ is the point where the ray leaves the volume in direction $\vec{\omega}_i$ [S5].
5.  **Final Radiance:** The rendered radiance $L$ combines attenuated background radiance $L_b$ (where $L_b=1$) and medium radiance $L_m$ [S5]:
    $$
    L(\vec{x}, \vec{\omega}) = T(\vec{x}, \vec{x}_0) L_b(\vec{x}_0, \vec{\omega}) + \int_{\vec{x}}^{\vec{x}_0} T(\vec{x}, \vec{x}') \sigma_s(\vec{x}') L_i(\vec{x}', \vec{\omega}) d\vec{x}'
    $$

**Algorithm Steps:**
The method uses a slice-based rendering approach, processing view-aligned slices from front to back [S5].

1.  **Initialize:** Set up the Eye buffer and two Occlusion buffers (Current, Next) with zeros [S5]. Initialize the sample grid positions $\vec{p}$ on a unit disk [S5].
2.  **For each slice $k$ (from front to back):**
    a.  **Compute Extinction:** Determine the total extinction coefficient $\sigma_t$ at the current slice position from the transfer function [S6, unofficial].
    b.  **Update Occlusion Buffer (Pass 1):** Render the current slice geometry to update the *Next* occlusion buffer [S5].
        i.  For each fragment (voxel) in the slice, calculate the occlusion extent radius $r = d \tan(\theta)$, where $d$ is the inter-slice distance [S5].
        ii. Compute a correction factor $\vec{c}$ in the vertex shader to handle perspective distortion. This uses the projection matrix $P$ and the view-space z-coordinate [S5].
        iii. For each sample position $\vec{p}$ in the grid:
            1.  Project the fragment's clip-space position to NDC $\vec{x}_{yd}$ [S5].
            2.  Calculate the NDC sample position: $\vec{p}_d = \vec{x}_{yd} + \vec{c} \otimes \vec{p}$, where $\otimes$ is component-wise multiplication [S5].
            3.  Convert to texture coordinates: $\vec{p}_t = 0.5 * \vec{p}_d + [0.5, 0.5]^T$ [S5].
            4.  Read the value $V_{prev}$ from the *Current* occlusion buffer at $\vec{p}_t$ [S5].
            5.  Attenuate $V_{prev}$ by transmittance using the approximate distance $d$ [S5].
            6.  Accumulate the attenuated values [S6, unofficial].
        iv. Write the average of the accumulated samples to the *Next* occlusion buffer [S6, unofficial].
    c.  **Render Eye Buffer (Pass 2):** Render the current slice to the Eye buffer [S5].
        i.  Read the occlusion factor $V$ from the *Next* occlusion buffer (computed in step b) for the current fragment [S5].
        ii. Calculate the in-scattered radiance contribution: $L_{scatter} = \sigma_s \cdot L_a \cdot V \cdot d$ (approximation for small $d$) [S5][S6, unofficial].
        iii. Perform front-to-back compositing:
            $$
            C_{out} = C_{in} + (1 - \alpha_{in}) \cdot (C_{slice} + L_{scatter}) \cdot \alpha_{slice}
            $$
            $$
            \alpha_{out} = \alpha_{in} + (1 - \alpha_{in}) \cdot \alpha_{slice}
            $$
            where $C_{slice}$ is the color from the transfer function and $L_{scatter}$ is the DOS shading term [S5].
    d.  **Swap Buffers:** Swap the *Current* and *Next* occlusion buffers for the next slice iteration [S5].
3.  **Finalize:** Copy the Eye buffer to the frame buffer, converting from floating-point to fixed-point if necessary [S5].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def directional_occlusion_shading(slices, transfer_function, aperture_angle, inter_slice_distance, grid_resolution, viewport_width, viewport_height):
    # Constants
    L_a = 1.0  # Constant ambient radiance [S5]
    cos_theta = math.cos(aperture_angle)
    phase_norm = 1.0 / (2.0 * math.pi * (1.0 - cos_theta))

    # Buffers: Eye buffer and two Occlusion buffers (Current, Next) [S5]
    eye_buffer = [[(0.0, 0.0)] * viewport_width for _ in range(viewport_height)]
    occlusion_current = [[0.0] * viewport_width for _ in range(viewport_height)]
    occlusion_next = [[0.0] * viewport_width for _ in range(viewport_height)]

    # Precompute sample grid on a unit disk [S5]
    sample_grid = []
    for i in range(grid_resolution):
        for j in range(grid_resolution):
            angle = 2.0 * math.pi * i / grid_resolution
            radius = math.sqrt((i + 0.5) / grid_resolution)
            sample_grid.append((radius * math.cos(angle), radius * math.sin(angle)))

    # Iterate over view-aligned slices from front to back [S5]
    for slice_data in slices:
        # Pass 1: Update Occlusion Buffer (Next) [S5]
        for frag in slice_data.fragments:
            sigma_t = transfer_function.get_extinction(frag.position)
            occlusion_extent = inter_slice_distance * math.tan(aperture_angle)
            
            # Correction factor for perspective distortion [S5]
            c = (1.0 / frag.clip_z, 1.0 / frag.clip_z)

            accumulated_visibility = 0.0
            sample_count = 0

            for p in sample_grid:
                # NDC sample position [S5]
                p_d = (frag.ndc_x + c[0] * p[0], frag.ndc_y + c[1] * p[1])
                
                # Texture coordinates [S5]
                p_t = (0.5 * p_d[0] + 0.5, 0.5 * p_d[1] + 0.5)
                
                # Read previous occlusion buffer [S5]
                v_prev = occlusion_current[int(p_t[1] * viewport_height)][int(p_t[0] * viewport_width)]
                
                # Attenuate by transmittance using approximate distance d [S5]
                transmittance = math.exp(-sigma_t * inter_slice_distance)
                v_att = v_prev * transmittance
                
                accumulated_visibility += v_att
                sample_count += 1

            # Average [S6, unofficial]
            v_next = accumulated_visibility / sample_count
            occlusion_next[int(frag.y)][int(frag.x)] = v_next

        # Pass 2: Render Eye Buffer [S5]
        for frag in slice_data.fragments:
            # Read occlusion factor from Next buffer [S5]
            v = occlusion_next[int(frag.y)][int(frag.x)]
            
            # Calculate scattering contribution [S5]
            sigma_s = transfer_function.get_scattering(frag.position)
            l_scatter = sigma_s * L_a * v * inter_slice_distance
            
            # Get slice color and opacity [S5]
            c_slice, alpha_slice = transfer_function.map(frag.position)
            
            # Front-to-back compositing [S5]
            c_in, alpha_in = eye_buffer[int(frag.y)][int(frag.x)]
            
            c_out = c_in + (1.0 - alpha_in) * (c_slice + l_scatter) * alpha_slice
            alpha_out = alpha_in + (1.0 - alpha_in) * alpha_slice
            
            eye_buffer[int(frag.y)][int(frag.x)] = (c_out, alpha_out)

        # Swap Buffers [S5]
        occlusion_current, occlusion_next = occlusion_next, occlusion_current

    return eye_buffer
```

**Parameters:**
*   **Aperture Angle ($\theta$):** Controls the influence of features at different distances. Range $[0, \pi/2)$. Typical value: $80^\circ$ [S5].
*   **Inter-slice Distance ($d$):** Distance between view-aligned slices. Typical value: $0.001$ [S5].
*   **Grid Resolution:** $N \times N$ samples for occlusion calculation (e.g., 2x2, 4x4, 8x8). Trades off performance for visual quality [S6, unofficial].
*   **Sampling Rate:** In some implementations (e.g., [S3]), a parameter controlling rendering quality (0.3, 0.5, 1.0) [S3].

**Edge Cases and Pitfalls:**
*   **Perspective Distortion:** The cone base size varies with z-coordinate in screen space. This is handled by computing the correction factor $\vec{c}$ in the vertex shader using the projection matrix and view-space z [S5].
*   **Inter-frame Artifacts:** Camera movement can cause artifacts. Mitigated by using a symmetric uniform grid for sample positions aligned with occlusion buffer axes [S5].
*   **Undefined OpenGL Behavior:** Reading and writing to the same layered render target (MRT) is undefined by the OpenGL spec but works in practice if reads/writes do not reference the same layer [S5].
*   **Light Position:** The method assumes the light source is at the camera position. It does not support arbitrary light positions without modification (e.g., Multidirectional Occlusion Shading) [S1][S4, unofficial].

## Subtopics

### [Extinction Optimized Shading](14805-extinction-optimized-shading.md)
Extinction Optimized Shading is a feature of Directional Occlusion Shading that highlights interior structures occluded by others by calculating optimized extinction coefficients using a closed-form solution based on the transfer function's importance function. It sets itself apart from the standard directional occlusion mode by simplifying transfer function design to setting low or high importance, thereby revealing internal structures better than standard occlusion shading. It updates the volume of extinction coefficients only when transfer functions are changed, rather than every frame.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** The method is interactive. Performance depends on the number of slices, grid resolution, and sampling rate [S6, unofficial][S3].
    *   On a 256x256x160 MRI brain scan (1000 slices), DOS (4x4 grid) achieves 3.7 FPS, while Diffuse shading achieves 13.3 FPS [S6, unofficial].
    *   On a 128x256x256 CT head scan (1485 slices), DOS (8x8) achieves 1.6 FPS [S6, unofficial].
    *   On a Brain MRI dataset (4x240x240x155), DOS achieves 14 FPS at sampling rate 0.3, 11 FPS at 0.5, and 4 FPS at 1.0 [S3].
    *   Extinction optimization reduces performance: 8 FPS at 0.3, 4 FPS at 0.5, and 1 FPS at 1.0 [S3].
*   **Memory:** Low memory footprint, requiring only two additional occlusion buffers (floating-point) in addition to the standard eye buffer [S1, S5].

**Strengths and Limitations:**
*   **Strengths:** Provides plausible depth cues for semi-transparent and solid features without precomputation. Interactive editing of transfer functions and clipping planes is supported [S5]. MRT (Multiple Render Targets) implementation increases performance by 44-99% compared to Single Render Target (SRT) for low sample counts [S5].
*   **Limitations:** Bound to the slice-based rendering paradigm. Supports only a single light source at the camera position. Only accounts for first-order scattering [S1][S4, unofficial]. Performance degrades with high grid resolutions or large datasets [S6, unofficial].

**When to Use:**
*   Use when interactive exploration of complex volumetric data with depth cues is required, and precomputation is not feasible [S5].
*   Use when the light direction is aligned with the view direction [S4, unofficial].
*   Do not use when arbitrary light positions are required (use Multidirectional Occlusion Shading instead) or when full global illumination is needed [S1].

## Background
Directional Occlusion Shading was introduced by Mathias Schott, Vincent Pegoraro, Charles Hansen, Kévin Boulanger, and Kadi Bouatouch in 2009 at the Eurographics/ IEEE-VGTC Symposium on Visualization [S5]. It was published in the Journal of Computer Graphics Forum (Eurographics) in 2009 [S5]. The method was developed to provide perceptual cues similar to ambient occlusion for interactive direct volume rendering without the high computational cost of precomputed AO methods [S5].

## Sources
[S1] Interactive Volume Rendering with Volumetric Illumination, https://doi.org/10.2312/conf/eg2012/stars/053-074, fetched 2026-10-26
[S2] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S3] Continuous Indexed Points for Multivariate Volume Visualization, https://doi.org/10.26599/cvm.2025.9450496, fetched 2026-10-26
[S4] PDF A Comparison of Volumetric Illumination Methods by Considering their ..., https://ep.liu.se/ecp/094/005/ecp13094005.pdf, fetched 2026-10-28 (unofficial)
[S5] PDF A Directional Occlusion Shading Model for Interactive Direct Volume ..., https://cgl.ethz.ch/teaching/scivis_common/Literature/Schott2009.pdf, fetched 2026-10-29
[S6] PDF Microsoft PowerPoint - DirectionalOcclusionShading VolAO, https://my.eng.utah.edu/~cs5610/lectures/DirectionalOcclusionShading%20VolAO.pdf, fetched 2026-10-29 (unofficial)
