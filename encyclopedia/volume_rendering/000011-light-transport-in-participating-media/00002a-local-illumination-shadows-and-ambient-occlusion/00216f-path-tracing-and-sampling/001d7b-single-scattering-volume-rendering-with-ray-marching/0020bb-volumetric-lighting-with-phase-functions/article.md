# Volumetric Lighting with Phase Functions

Also called: Secondary Raymarching for Volumetric Lighting, Volumetric Lighting and Phase Functions

## Overview
This method illuminates participating media by computing single-scattering contributions from a light source (typically the sun) along the view ray [S1, unofficial]. It solves the problem of realistic light shafts and edge highlights in volumetric scenes by combining solar attenuation with directional scattering [S1, unofficial]. It sets itself apart from basic absorption-only rendering by introducing phase functions to model how light direction changes upon scattering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position, view ray direction, light direction (sun), density field samples along the view ray, asymmetry parameter $g$ [S1, unofficial].
*   **Outputs:** Scattered radiance contribution for the current pixel [S1, unofficial].

**Data Structures:**
*   **Density Field:** A 3D texture or procedural noise function (e.g., Perlin-Worley) returning density $\rho$ at world coordinates [S1, unofficial].
*   **Ray Step:** A vector representing the step size and direction for marching toward the light [S1, unofficial].

**Steps:**
1.  **Density Check:** Sample the density $\rho$ at the current view ray position. If $\rho > 0$, proceed to secondary raymarching [S1, unofficial].
2.  **Secondary Raymarching:** March a short ray from the current position toward the light source. This ray typically consists of 4 to 6 steps [S1, unofficial].
3.  **Integrate Optical Thickness:** Along the secondary ray, accumulate the optical thickness $d$ by summing the product of density and step length [S1, unofficial].
4.  **Calculate Solar Attenuation:** Compute the transmittance $T$ using Beer's Law:
    $$ T = \exp(-d) $$
    where $T$ is the solar attenuation and $d$ is the integrated light-path density [S1, unofficial].
5.  **Compute Phase Function:** Calculate the scattering probability $P(\theta)$ based on the angle $\theta$ between the view ray direction ($\vec{v}$) and the light direction ($\vec{l}$):
    $$ P(\theta) = \frac{1 - g^2}{4\pi (1 + g^2 - 2g\cos\theta)^{1.5}} $$
    where $g$ is the asymmetry parameter and $\cos\theta = \vec{v} \cdot \vec{l}$ [S1, unofficial].
6.  **Combine:** Multiply the solar attenuation $T$ by the phase function $P(\theta)$ to get the scattered radiance contribution [S1, unofficial].

**Parameters:**
*   **$g$ (Asymmetry Parameter):** Controls the directionality of scattering [S1, unofficial].
    *   Forward-scattering lobe: $g \approx 0.8$ [S1, unofficial].
    *   Mild backward-scattering lobe: $g \approx -0.2$ [S1, unofficial].
    *   Combining these lobes creates edge highlights and silver linings [S1, unofficial].
*   **Secondary Steps:** Typically 4 to 6 steps [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_volumetric_lighting(view_pos, view_dir, light_dir, g_forward, g_backward, step_length):
    PI = math.pi
    # Step 1: Density check
    density = get_density(view_pos)  # Density sampling depends on scene [G]
    if density <= 0.0:
        return 0.0

    # Step 2 & 3: Secondary Raymarching to integrate optical thickness
    num_steps = 5  # Typically 4 to 6 steps [S1, unofficial]
    optical_thickness = 0.0
    for i in range(num_steps):
        light_pos = (view_pos[0] + light_dir[0] * (i + 1) * step_length,
                     view_pos[1] + light_dir[1] * (i + 1) * step_length,
                     view_pos[2] + light_dir[2] * (i + 1) * step_length)
        light_density = get_density(light_pos)  # Density sampling depends on scene [G]
        optical_thickness += light_density * step_length

    # Step 4: Solar Attenuation (Beer's Law)
    transmittance = math.exp(-optical_thickness)

    # Step 5: Phase Function
    cos_theta = view_dir[0]*light_dir[0] + view_dir[1]*light_dir[1] + view_dir[2]*light_dir[2]
    cos_theta = max(-1.0, min(1.0, cos_theta))
    
    # Forward scattering lobe
    p_forward = (1 - g_forward**2) / (4 * PI * (1 + g_forward**2 - 2 * g_forward * cos_theta)**1.5)
    
    # Backward scattering lobe
    p_backward = (1 - g_backward**2) / (4 * PI * (1 + g_backward**2 - 2 * g_backward * cos_theta)**1.5)
    
    # Combine lobes (weights not specified in sources [G])
    phase = (p_forward + p_backward) / 2.0

    # Step 6: Combine
    return transmittance * phase
```

**Edge Cases and Pitfalls:**
*   **Precision:** Ensure $\cos\theta$ is clamped to $[-1, 1]$ to prevent domain errors in the phase function calculation [G].
*   **Boundary:** The secondary ray must not exceed the volume bounds or scene limits [G].
*   **Degenerate Input:** If density is zero, no secondary marching is performed, avoiding unnecessary computation [S1, unofficial].

## Subtopics

### [Volumetric Scattering via Ray Marching (Single Light)](11370-volumetric-scattering-via-ray-marching-single-light.md)
Simulates light shafts by marching from camera to light, integrating single-scattering contributions. It is implemented as a post-processing compute shader technique that reconstructs world positions from a depth buffer and marches rays up to a maximum distance `scatteringZFar`. Choose this when implementing real-time god rays in a post-processing pipeline.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of secondary steps (typically 4–6) per view ray sample [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Computationally intensive due to raymarching. Optimizations like quarter-resolution raymarching and bilateral upsampling are recommended to maintain frame rates [S1, unofficial].
*   **Strengths:** Realistic edge highlights and silver linings [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** Use when density exceeds zero to compute single-scattering contributions from a light source [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
The technique appears in real-time volumetric cloud rendering implementations using OpenGL and procedural noise [S1, unofficial]. It combines secondary raymarching with the Henyey-Greenstein phase function to simulate light interaction with clouds [S1, unofficial].

## Sources
[S1] Volumetric Clouds with 3D Perlin-Worley Noise in OpenGL, https://salivity.github.io/opengl/article/volumetric-clouds-with-3-d-perlin-worley-noise-in-open-gl, fetched 2026-10-29 (unofficial)
