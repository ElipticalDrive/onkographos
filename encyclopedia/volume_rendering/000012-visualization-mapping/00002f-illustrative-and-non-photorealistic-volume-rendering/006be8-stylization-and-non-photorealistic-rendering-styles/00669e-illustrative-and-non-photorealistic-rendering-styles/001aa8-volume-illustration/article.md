# Volume Illustration

Also called: Ebert and Rheingans volume illustration, Non-photorealistic Volume Rendering, Traditional Volume Illustration Paradigm

## Overview
Volume Illustration is a non-photorealistic volume rendering (NPR) method that augments a physics-based direct volume rendering (DVR) pipeline with stylization techniques to enhance the perception of structure, shape, orientation, and depth [S1, unofficial][S5]. It solves the problem of ambiguous internal structure in traditional volume renderings by using local volumetric properties (such as gradients) to detect features and modulate opacity and color, producing graphical illustrations suitable for textbooks and scientific articles [S2, unofficial][S5]. Unlike surface-based NPR where features are well-defined boundaries, Volume Illustration determines feature areas through continuous analysis of local volumetric properties, requiring less manual tuning of transfer functions than traditional classification-based methods [S5].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset $V(x,y,z)$, a viewing direction $\vec{v}$, and a light direction $\vec{l}$.
*   **Output:** A 2D non-photorealistic image.

**Data Structures:**
The method relies on pre-computed volumetric textures to store properties required for feature detection and shading [S3, unofficial][S5]:
1.  **Scalar Texture:** Stores the raw data value $s$ at each voxel [S3, unofficial].
2.  **Gradient Magnitude Texture:** Stores $|\nabla s|$, used to detect boundaries and silhouettes [S3, unofficial].
3.  **Gradient Direction Texture:** Stores the normalized gradient vector $\vec{n} = \frac{\nabla s}{|\nabla s|}$ [S3, unofficial].
4.  **Color Palette Texture:** A 1D or 2D texture mapping scalar values or feature types to illustrative colors [S3, unofficial].

**Rendering Pipeline Steps:**
The rendering is typically performed in two passes using hardware multi-texturing [S3, unofficial]:

1.  **Pre-computation:**
    *   Compute the gradient $\nabla s$ for each voxel using finite differences [G].
    *   Compute the gradient magnitude $|\nabla s|$ and normalize the direction $\vec{n}$ [G].
    *   Store these in separate 3D textures [S3, unofficial].

2.  **Pass 1: Tone-Shaded Volume:**
    *   Perform standard volume ray-marching or splatting [G].
    *   For each sample point along the ray, retrieve the scalar value $s$, gradient magnitude $g = |\nabla s|$, and gradient direction $\vec{n}$ from the textures [S3, unofficial].
    *   Calculate the view direction $\vec{v}$ and light direction $\vec{l}$ for the sample [S5].
    *   **Feature Detection:** Identify features based on $g$ and the angle between $\vec{n}$ and $\vec{v}$ (silhouettes occur when $\vec{n} \cdot \vec{v} \approx 0$) [S4, S5].
    *   **Modulation:** Apply NPR transformations to the color and opacity [S2, unofficial].
        *   *Boundary Enhancement:* Increase opacity or brightness where $g$ is high [S5].
        *   *Silhouettes:* Enhance edges where the gradient is perpendicular to the view [S5].
        *   *Tone Shading:* Modulate brightness based on $\vec{n} \cdot \vec{l}$ to convey shape [S5].
    *   Composite the results using standard front-to-back alpha blending [G].

3.  **Pass 2: Silhouette and Specular Contributions:**
    *   A second pass renders specific effects like specular highlights or distinct silhouette lines, using four texture units per pass to combine volumetric textures with color palettes [S3, unofficial].

**Formulas:**
*   **Gradient Calculation:** $\nabla s(x,y,z) = \left[ \frac{\partial s}{\partial x}, \frac{\partial s}{\partial y}, \frac{\partial s}{\partial z} \right]$ [S5].
*   **Silhouette Condition:** A point is on a silhouette if $\vec{n} \cdot \vec{v} \approx 0$ [S5].
*   **Modulation Function:** The final color $C_{final}$ and opacity $\alpha_{final}$ are derived from base values $C_{base}, \alpha_{base}$ via functions $f_{color}$ and $f_{opacity}$ dependent on $s, g, \vec{n}, \vec{v}, \vec{l}$ [S2, unofficial][S5].
    $$ C_{final} = f_{color}(C_{base}, s, g, \vec{n} \cdot \vec{l}) $$
    $$ \alpha_{final} = f_{opacity}(\alpha_{base}, g, \vec{n} \cdot \vec{v}) $$

**Parameters:**
*   **Gradient Thresholds:** Thresholds for $g$ to distinguish boundaries from noise [S2, unofficial].
*   **Silhouette Sensitivity:** Tolerance for $\vec{n} \cdot \vec{v}$ to define a silhouette [S5].
*   **Lighting Model:** Phong or atmospheric illumination parameters [S5].

**Edge Cases and Pitfalls:**
*   **Parameter Tuning:** Local implementations require significant parameter tuning dependent on the exact voxel intensity values and noise levels of the specific dataset [S2, unofficial].
*   **Noise:** Gradient calculations are sensitive to noise, potentially creating false features [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_illustration_ray(ray_origin, ray_direction, step_size, volume_dims, 
                            scalar_tex, grad_mag_tex, grad_dir_tex, palette_tex, 
                            light_dir, gradient_threshold, silhouette_threshold, silhouette_boost):
    # Initialize front-to-back accumulator
    color_accum = [0.0, 0.0, 0.0, 0.0]
    alpha_accum = 0.0
    
    # Calculate maximum steps based on volume extent along ray
    max_steps = int(max(volume_dims) / step_size)
    t = 0.0
    
    for _ in range(max_steps):
        # Check if current position is inside volume bounds
        pos = ray_origin + ray_direction * t
        if not (0 <= pos[0] < volume_dims[0] and 0 <= pos[1] < volume_dims[1] and 0 <= pos[2] < volume_dims[2]):
            break
                
        # 1. Retrieve volumetric properties
        s = scalar_tex.sample(pos)
        g = grad_mag_tex.sample(pos)
        n = grad_dir_tex.sample(pos)
        
        # 2. Compute geometric relationships
        v = normalize(-ray_direction)
        l = normalize(light_dir - pos)
        
        n_dot_v = dot(n, v)
        n_dot_l = dot(n, l)
        
        # 3. Feature Detection and Modulation
        # Base color and opacity from standard transfer function lookup [G]
        base_color, base_alpha = transfer_function_lookup(s)
        
        # Feature Enhancement: Boundary/Silhouette
        feature_factor = 0.0
        if g > gradient_threshold:
            feature_factor += 1.0
        if abs(n_dot_v) < silhouette_threshold:
            feature_factor += 1.0
            
        # Modulate opacity
        modulated_alpha = base_alpha * (1.0 + feature_factor * silhouette_boost)
        
        # Modulate color (Tone Shading)
        shading_color = palette_tex.sample(clamp(n_dot_l, 0.0, 1.0))
        silhouette_color = palette_tex.sample(clamp(1.0 - abs(n_dot_v), 0.0, 1.0))
        modulated_color = mix(shading_color, silhouette_color, clamp(feature_factor, 0.0, 1.0))
        
        # 4. Standard Volume Compositing (Front-to-Back)
        if modulated_alpha > 0.0:
            alpha_out = modulated_alpha * (1.0 - alpha_accum)
            color_out = modulated_color * alpha_out
            
            color_accum = [color_accum[i] + color_out[i] for i in range(4)]
            alpha_accum = alpha_accum + alpha_out
            
            if alpha_accum >= 1.0:
                break
                    
        t += step_size
        
    return color_accum, alpha_accum
```

## Subtopics

### [Interest-Based NPR Toolkit](1158-interest-based-npr-toolkit.md)
A flexible framework within the Volume Illustration pipeline that generates 2D non-photorealistic illustrations by associating user-defined interest labels with subsets of rendering techniques. It allows variable detail levels per segment, where different labels trigger different artistic styles simultaneously. Unlike physics-based rendering, it prioritizes communicative abstraction and artistic vision over physical accuracy.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples per ray and the number of rays (pixels) [G].
*   **Memory Complexity:** Requires additional 3D textures for gradient magnitude and direction [S3, unofficial].
*   **Performance:** Hardware-accelerated implementations using multi-texturing can achieve interactive frame rates for moderate resolution volumes (e.g., $256 \times 256 \times 128$) [S5].
*   **Strengths:** Enhances structural perception significantly better than standard DVR; requires less manual tuning of transfer functions than traditional methods; produces publication-quality illustrations [S2, unofficial][S5].
*   **Limitations:** Requires pre-computation of gradients; parameter tuning is dataset-specific and can be tedious; noise in data can lead to false feature detection [S2, unofficial][S4].
*   **When to use:** When the goal is to clearly communicate internal structure and depth relationships in scientific or educational contexts [S2, unofficial][S5].
*   **When not to use:** Not given in the sources.

## Background
Volume Illustration was introduced by Penny Rheingans and David Ebert in 2000 (Vis '00) and published in detail in TVCG in July 2001 [S1, S6, unofficial]. It was developed to address the limitations of both physics-based rendering (which can be ambiguous) and classification-based rendering (which requires expert tuning) by combining the familiarity of physics-approximated illumination with the expressive power of NPR techniques [S1, unofficial][S5]. The method draws inspiration from pen-and-ink illustration styles such as stippling, hatching, and silhouettes [S1, unofficial]. Subsequent work accelerated these techniques using fragment shading hardware [S4].

## Sources
[S1] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S2] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S3] [PDF] Non-Photorealistic Volume Visualization, https://www.cg.tuwien.ac.at/courses/Seminar/SS2003/Ergebnisse/LangerCarolineArtnerMartin_NPVR.pdf, fetched 2026-10-26 (unofficial)
[S4] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
[S5] PDF Volume illustration: nonphotorealistic rendering of volume models ..., https://www.csee.umbc.edu/~rheingan/pubs/volillus.tvcg01.pdf, fetched 2026-10-27
[S6] PDF Transfer Functions for Direct Volume Rendering, https://www.cs.purdue.edu/homes/xmt/classes/slides/CS530/Transfer_Functions.pdf, fetched 2026-10-28 (unofficial)
