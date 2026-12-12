# Distance Color Blending

Also called: Color-Based Depth Cueing, Depth-Cued Colors, Exponential fog, Fogging

## Overview
Distance Color Blending is a volume rendering shading technique that enhances depth perception by simulating atmospheric aerial perspective, blending voxel colors toward a background hue as their distance from the camera increases [S1, S9][S10, unofficial]. It solves the problem of ambiguous depth ordering in dense volumetric data by modulating intensity and chroma based on normalized ray depth, allowing foreground structures to remain distinct while distant elements fade into a haze [S1, S9].

## How it works
**Inputs and Outputs:**
*   **Input:** The current sample position $\mathbf{p}$, the camera position $\mathbf{c}$, the volume's distance range $[d_{min}, d_{max}]$, the original voxel color $c_v$ (from transfer function or integration), and the background/fog color $c_b$ [S1].
*   **Output:** The depth-cued color $c_d$.

**Data Structures:**
No specific complex data structures are required beyond standard volume textures and scalar/vector variables for position and color [G]. The method relies on scalar distance calculations [G].

**Parameters:**
*   $k_{ds}$: Controls the magnitude/size of the blending effect. Typical value: $1.0$ [S9][S10, unofficial].
*   $k_{de}$: Controls the rate of application (exponent) of the color blending. Typical value: $0.5$ [S9][S10, unofficial].
*   $c_b$: Background color. If $c_b = (a, a, a)$, only intensity dimming occurs [S9][S10, unofficial]. If $c_b$ is blue-shifted ($c > a, b$), it introduces a cool shift in distant regions [S9][S10, unofficial].
*   $d_0, d_1$: Start and end distances for linear blending variants [S14, unofficial].
*   $k$: Exponential decay constant (e.g., $0.0035$ or $10^{-7}$ depending on unit scaling) [S6, S7, unofficial].

**Steps:**
1.  **Calculate Distance:** Compute the Euclidean distance from the sample position $\mathbf{p}$ to the camera position $\mathbf{c}$: [S1][S9]
    $$ d = \|\mathbf{p} - \mathbf{c}\| $$
2.  **Normalize Depth:** Determine the fractional depth $d_v$ through the volume. This is normalized against the volume's total distance range $[d_{min}, d_{max}]$ [S1][S9].
    $$ d_v = \frac{d - d_{min}}{d_{max} - d_{min}} $$
    *Note: Some implementations use absolute distance $d$ directly in exponential formulas [S6, S7, unofficial].*
3.  **Compute Blending Factor:** Calculate the blending factor $B$ based on the depth. [S9][S10, S11, unofficial]
    *   **Exponential (Standard):** [S9][S10, S11, unofficial]
        $$ B = k_{ds} \cdot d_v^{k_{de}} $$
    *   **Exponential (Alternative):** [S6, S7, S14, unofficial]
        $$ B = 1 - \exp(-k \cdot d^3) \quad \text{or} \quad 1 - \exp(-k \cdot d^2) $$
    *   **Linear:** [S14, unofficial]
        $$ B = \begin{cases} 0 & \text{if } d \leq d_0 \\ \frac{d - d_0}{d_1 - d_0} & \text{if } d_0 < d < d_1 \\ 1 & \text{if } d \geq d_1 \end{cases} $$
4.  **Blend Colors:** Combine the original voxel color $c_v$ with the background color $c_b$ using the factor $B$. [S9][S10, S11, S14, unofficial]
    $$ c_d = (1 - B) c_v + B c_b $$
    *Note: In some formulations, $k_{d1}$ and $k_{d3}$ are used to separately weight intensity dimming and color hue shifting [S4].*

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def distance_color_blending(p, camera_pos, vol_dist_min, vol_dist_max, 
                            c_v, c_b, k_ds=1.0, k_de=0.5):
    """
    Computes distance color blending for a volume sample.
    Uses exponential blending based on normalized depth.
    """
    # 1. Calculate distance from camera
    dx = p[0] - camera_pos[0]
    dy = p[1] - camera_pos[1]
    dz = p[2] - camera_pos[2]
    dist_cam = (dx*dx + dy*dy + dz*dz)**0.5
    
    # 2. Normalize distance to [0, 1] range of the volume
    range_dist = vol_dist_max - vol_dist_min
    if range_dist == 0:
        normalized_dist = 0.0
    else:
        normalized_dist = (dist_cam - vol_dist_min) / range_dist
        
    # Clamp to [0, 1] to handle boundary cases
    normalized_dist = max(0.0, min(1.0, normalized_dist))
    
    # 3. Calculate blending factor B
    blending_factor = k_ds * (normalized_dist ** k_de)
    
    # Clamp blending factor to [0, 1] to prevent color inversion or saturation
    blending_factor = max(0.0, min(1.0, blending_factor))
    
    # 4. Blend colors: c_d = (1 - B) * c_v + B * c_b
    c_d = c_v + blending_factor * (c_b - c_v)
    
    return c_d
```

**Edge Cases and Pitfalls:**
*   **Hard Transfer Functions:** Using hard transfer functions can hide information in regions; distance color blending avoids this by modulating existing colors rather than masking them [S9].
*   **Boundary Conditions:** Ensure normalized depth is clamped to $[0, 1]$ to prevent negative blending factors or factors $>1$ which would invert colors or saturate incorrectly [G].

## Subtopics

### [Exponential Depth Cueing](3708-exponential-depth-cueing.md)
Exponential Depth Cueing is a shading technique that simulates atmospheric fog to enhance depth perception in volume rendering by dimming distant voxels. It solves the problem of foreground/background distinction in dense volumetric data by applying a non-linear transparency falloff based on normalized depth. Unlike linear cueing, it uses an exponential function to control how rapidly objects recede into darkness, allowing for more natural aerial perspective effects. See [Exponential Depth Cueing](3708-exponential-depth-cueing.md).

### [Linear Depth Cueing](3713-linear-depth-cueing.md)
Linear Depth Cueing is a technique to simulate atmospheric attenuation by blending the colors of distant objects with a background color to indicate distance and enhance depth perception. It differs from [Exponential Depth Cueing](3708-exponential-depth-cueing.md) by using a linear interpolation factor based on depth rather than an exponential decay function. See [Linear Depth Cueing](3713-linear-depth-cueing.md).

### Pseudo Chromadepth
Pseudo Chromadepth is a color modification technique based on the eye's lens refracting colored light at different angles to enhance depth perception in angiography images [S15, unofficial]. It assigns reddish tones to closer objects and blueish tones to further ones, creating a pseudo-stereoscopic effect [S15, unofficial]. This is a specific variant of chroma-depth often implemented within the same shader as aerial perspective by changing the transfer function colors [S1].

## Operating characteristics
**Time and Memory Complexity:**
The time complexity depends only on the resolution of the input image [S14, unofficial]. It is independent of the number of light sources and geometry complexity [S14, unofficial]. The memory overhead is minimal, requiring only scalar storage for distance and color variables [G].

**Measured Performance:**
Specific implementations using `smoothstep` or exponential functions are efficient on GPUs [S5, S7, unofficial].

**Scaling:**
Scales linearly with the number of samples [G]. The visual effect scales well with resolution, maintaining depth cues regardless of pixel density [S14, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Enhances depth perception without requiring complex lighting calculations or shadow maps [S9][S10, unofficial]. It is computationally inexpensive and easy to implement in fragment shaders [S1][S5, unofficial]. It effectively hides distant artifacts or lower-quality LOD geometry [S14, unofficial].
*   **Limitations:** It is an empirical technique and does not simulate physical light scattering accurately [S14, unofficial]. It may obscure fine details in distant regions if the blending factor is too high [S9].

**When to Use:**
Use when depth perception is critical (e.g., medical visualization, complex anatomical structures) [S1, S9]. Use when rendering dense volumes where edge enhancement alone is insufficient [S1].

**When Not to Use:**
Avoid when physically accurate atmospheric scattering is required [S14, unofficial]. Avoid if the background color conflicts with the semantic meaning of the data (e.g., if blue represents a specific tissue type) [S10, unofficial].

## Background
Distance Color Blending, also known as depth cueing or aerial perspective, has roots in artistic techniques used for centuries to simulate depth [S9][S10, unofficial]. In computer graphics, it was documented by Segal and Akeley in the specification of the first version of OpenGL [S14, unofficial]. It has been widely adopted in volume rendering to improve the interpretation of 3D structures, particularly in medical imaging (e.g., angiography, CT scans) where distinguishing overlapping structures is difficult [S1][S15, unofficial]. Variants like Chroma-depth were developed to encode depth directly into color hues [S1].

## Sources
[S1] PRISM: An open source framework for the interactive design of GPU volume rendering shaders., https://doi.org/10.1371/journal.pone.0193636, fetched 2026-10-26
[S2] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S3] Real-Time Advection and Volumetric Illumination for the Visualization of 3D Unsteady Flow, https://doi.org/10.2312/vissym/eurovis05/013-020, fetched 2026-10-30
[S4] Enhanced volumetric visualization for real time 4D intraoperative ophthalmic swept-source OCT, https://doi.org/10.1364/boe.7.001815, fetched 2026-11-08
[S5] evjapont-hash/CubeWorld-Canyon, https://github.com/evjapont-hash/CubeWorld-Canyon, fetched 2026-10-26 (unofficial)
[S6] kushchevd/RayMarching, https://github.com/kushchevd/RayMarching, fetched 2026-10-26 (unofficial)
[S7] MohammadHossinzehi/sdf-raymarcher, https://github.com/MohammadHossinzehi/sdf-raymarcher, fetched 2026-10-26 (unofficial)
[S8] Non-Photorealistic Volume Visualization, https://www.cg.tuwien.ac.at/courses/Seminar/SS2003/Ergebnisse/LangerCarolineArtnerMartin_NPVR.pdf, fetched 2026-10-26 (unofficial)
[S9] PDF Volume illustration: nonphotorealistic rendering of volume models ..., https://www.csee.umbc.edu/~rheingan/pubs/volillus.tvcg01.pdf, fetched 2026-10-27
[S10] Non-Photorealistic Rendering of Volume Models, https://www.cs.umbc.edu/~rheingan/pubs/volillus00.pdf, fetched 2026-10-27 (unofficial)
[S11] Non-Photorealistic Rendering of Volume Models, https://userpages.cs.umbc.edu/ebert/npr/volillus.pdf, fetched 2026-10-27 (unofficial)
[S12] Generalized Framework and Algorithms for Illustrative Visualization of Time-Varying Data on Unstructured Meshes, https://digital.library.unt.edu/ark:/67531/metadc838861/?q=illustrative volume rendering, fetched 2026-10-28 (unofficial)
[S13] Hardware-based view-independent cell projection, https://www.semanticscholar.org/paper/Hardware-based-view-independent-cell-projection-Weiler-Kraus/36615d19709bce724437ec3257e43a1916f7de26, fetched 2026-10-29
[S14] PDF Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
[S15] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
