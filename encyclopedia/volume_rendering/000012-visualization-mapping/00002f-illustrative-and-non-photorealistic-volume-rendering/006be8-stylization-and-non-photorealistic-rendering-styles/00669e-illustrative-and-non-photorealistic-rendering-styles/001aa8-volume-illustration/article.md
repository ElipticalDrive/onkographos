# Volume Illustration

Also called: Ebert and Rheingans volume illustration, Non-photorealistic Volume Rendering, Traditional Volume Illustration Paradigm

## Overview
Volume Illustration is a non-photorealistic rendering (NPR) framework that augments physics-based direct volume rendering with artistic techniques to enhance the perception of structure, shape, and depth in volumetric data [S1, unofficial][S5]. Unlike traditional physics-based rendering which prioritizes physical accuracy, or surface-based NPR which relies on well-defined geometric boundaries, Volume Illustration determines features through the analysis of local volumetric properties (such as gradients) that vary continuously in 3D space [S5]. It sets itself apart by transforming transfer function specification into spatial feature detection, allowing for the simultaneous application of feature enhancement (e.g., silhouettes, sketch lines) and depth/orientation cues (e.g., tone shading, halos) without requiring extensive manual tuning of classification functions [S2, unofficial][S5].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset $V(x,y,z)$, a viewing direction $\vec{v}$, and light source information (position, intensity) [S5].
*   **Output:** A 2D non-photorealistic image where voxels contribute to the final color and opacity based on illustrative transformations [S2, unofficial].

**Data Structures:**
The method typically utilizes a rendering pipeline that processes voxels along view rays [G]. To support hardware acceleration, the data is often stored in separate volumetric textures [S3, unofficial]:
1.  **Scalar Data Texture:** Stores the raw volume sample values $s$ [S3, unofficial].
2.  **Gradient Magnitude Texture:** Stores $|\nabla s|$, used for feature detection (boundaries, silhouettes) [S3, unofficial][S5].
3.  **Gradient Direction Texture:** Stores the normalized gradient vector $\nabla s / |\nabla s|$ [S3, unofficial].
4.  **Color Palettes:** Lookup tables or textures that map volumetric properties to illustrative colors and opacities. These can be manipulated over time based on viewing parameters without changing the underlying data [S3, unofficial].

**Numbered Steps:**

1.  **Preprocessing (Gradient Calculation):**
    Compute the gradient magnitude and direction for each voxel. The gradient magnitude $|\nabla s|$ is critical for identifying features such as boundaries and silhouettes [S5].
    $$ |\nabla s| = \sqrt{\left(\frac{\partial s}{\partial x}\right)^2 + \left(\frac{\partial s}{\partial y}\right)^2 + \left(\frac{\partial s}{\partial z}\right)^2} $$
    [S5]

2.  **Classification and Feature Detection:**
    Apply classification functions to the voxel sample value $s$ to determine initial color and opacity [S2, unofficial]. Simultaneously, detect features using the gradient magnitude and view direction [S4]. Features are defined by local volumetric characteristics rather than just sample value, reducing the need for manual tuning [S5].
    *   **Silhouettes:** Detected when the gradient direction is perpendicular to the view direction [S5].
    *   **Boundaries:** Detected by high gradient magnitude [S5].

3.  **Illustrative Transformations (Modulation):**
    Subject the resulting colors and opacities to transformations encapsulating specific NPR techniques [S2, unofficial]. These transformations use parameters including sample location, sample value, gradient, minimal change direction, view direction, and light information [S2, unofficial][S5].
    *   **Feature Enhancement:** Increase opacity and modify color at identified features. Techniques include boundary enhancement, silhouettes, fading, and sketch lines [S2, unofficial][S4].
    *   **Depth/Orientation Cues:** Apply techniques such as distance color blending, feature halos, and tone shading to convey depth and orientation [S2, unofficial][S5].

4.  **Physics-Based Illumination:**
    Compute illumination using a physics-approximated model (e.g., atmospheric illumination or Phong illumination with linear accumulation) [S5]. This provides the familiar lighting cues of standard volume rendering [S1, unofficial].

5.  **Compositing:**
    Perform the standard volume compositing step (e.g., front-to-back alpha blending) [S2, unofficial]. All voxels in the volume still contribute to the final image; the NPR techniques modulate the color and opacity values before or during this accumulation [S2, unofficial].

**Pseudocode:**
The following pseudocode illustrates the core logic of the Volume Illustration pipeline, assuming a fragment shader implementation where per-voxel properties are available [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raycast_volume_illustration(volume_tex, grad_mag_tex, grad_dir_tex, 
                                view_dir, light_dir, step_size, 
                                silhouette_thresh, boundary_thresh, 
                                silhouette_color, boundary_color, 
                                ambient_light, diffuse_weight):
    """
    Renders a single ray for Volume Illustration using front-to-back compositing.
    """
    # Initialize compositing buffers
    acc_color = vec3(0.0)
    acc_opacity = 0.0
    ray_pos = camera_origin
    ray_dir = normalize(view_dir)
    
    # Precompute light vector for Phong shading
    light_vec = normalize(light_dir - ray_pos)
    
    for t in range(0, max_depth, step_size):
        # 1. Sample textures
        s = volume_tex.sample(ray_pos)
        g_mag = grad_mag_tex.sample(ray_pos)
        g_dir = grad_dir_tex.sample(ray_pos)
        
        # 2. Base classification (user-defined mappings)
        base_color = transfer_function_color(s)
        base_opacity = transfer_function_opacity(s)
        
        # 3. Feature detection
        is_silhouette = dot(g_dir, -ray_dir) < silhouette_thresh
        is_boundary = g_mag > boundary_thresh
        
        # 4. Illustrative modulation
        mod_color = base_color
        mod_opacity = base_opacity
        
        if is_silhouette:
            mod_color = mix(base_color, silhouette_color, 0.8)
            mod_opacity = base_opacity * 1.5
        elif is_boundary:
            mod_color = mix(base_color, boundary_color, 0.6)
            mod_opacity = base_opacity * 1.2
            
        # 5. Lighting (Phong approximation using gradient as normal)
        normal = normalize(g_dir)
        diffuse = max(dot(normal, light_vec), 0.0)
        lighting = ambient_light + diffuse * diffuse_weight
        
        mod_color = mod_color * lighting
        
        # 6. Front-to-back compositing (unchanged from standard DVR)
        alpha = mod_opacity * step_size
        acc_color = acc_color + mod_color * alpha * (1.0 - acc_opacity)
        acc_opacity = acc_opacity + alpha * (1.0 - acc_opacity)
        
        if acc_opacity >= 1.0:
            break
            
        ray_pos += ray_dir * step_size
        
    return vec4(acc_color, acc_opacity)

# Helper definitions
def transfer_function_color(s):
    # User-defined mapping from scalar value to RGB color
    return vec3(0.5) # Placeholder for actual TF implementation

def transfer_function_opacity(s):
    # User-defined mapping from scalar value to opacity
    return 0.1 # Placeholder for actual TF implementation

def mix(a, b, t):
    # Linear interpolation
    return a * (1.0 - t) + b * t
```

**Parameters:**
*   **Silhouette Threshold:** Determines the angular deviation from perpendicularity to classify a surface as a silhouette. Not given in the sources.
*   **Boundary Threshold:** The gradient magnitude value above which a voxel is considered a boundary. Depends heavily on the dataset's intensity range [S2, unofficial].
*   **Opacity Boosts:** Multipliers for opacity at silhouettes and boundaries. Not given in the sources.
*   **Lighting Model:** Typically Phong or atmospheric illumination [S5].

**Edge Cases and Pitfalls:**
*   **Parameter Tuning:** Local implementations require significant parameter tuning before effective images emerge. Tunable parameters often depend heavily on exact voxel intensity values, requiring prior knowledge of the dataset [S2, unofficial].
*   **Feature Definition:** Unlike surface-based NPR, volumetric features are not well-defined and vary continuously. Incorrect gradient calculations can lead to noisy or misleading feature detection [S5].

## Subtopics

### [Interest-Based NPR Toolkit](1158-interest-based-npr-toolkit.md)
A flexible framework within the Volume Illustration pipeline that generates 2D non-photorealistic illustrations by associating user-defined interest labels with subsets of rendering techniques. It allows variable detail levels per segment, where different labels trigger different artistic styles simultaneously. Unlike physics-based rendering, it prioritizes communicative abstraction and artistic vision over physical accuracy.

## Operating characteristics
*   **Time Complexity:** The method adds computational overhead to standard direct volume rendering due to additional texture lookups (scalar data, gradient magnitude, gradient direction) and multi-texturing operations [S3, unofficial]. Hardware acceleration using multi-texturing and fragment shading can mitigate this [S3, unofficial][S4].
*   **Memory Complexity:** Requires storage for additional volumetric textures (gradient magnitude and direction) in addition to the scalar data [S3, unofficial].
*   **Measured Performance:** Tested on a human abdominal CT dataset of $256 \times 256 \times 128$ voxels [S5]. Interactive performance is achievable with hardware acceleration [S4].
*   **Strengths:** Produces graphical illustrations suitable for textbooks and scientific articles that are often more revealing than traditional volume renderings (e.g., revealing internal structure via boundary enhancement) [S2, unofficial]. Requires less manual tuning than designing a good classification function [S5].
*   **Limitations:** Local implementations require extensive parameter tuning dependent on the specific dataset [S2, unofficial]. The continuous nature of volumetric features makes them harder to define precisely than surface features [S5].
*   **When to Use:** When the goal is to create illustrative, educational, or artistic visualizations that emphasize structure and depth over physical accuracy [G].
*   **When Not to Use:** When strict physical accuracy is required, or when the dataset has low contrast making gradient-based feature detection unreliable [G].

## Background
Volume Illustration was introduced by Penny Rheingans and David Ebert in 2000 (Vis ’00) and published in TVCG in July 2001 [S1, S6, unofficial]. It combines the familiarity of physics-approximated illumination with the ability to enhance important features using non-photorealistic rendering techniques [S1, unofficial]. The approach was developed to address the difficulty of understanding the structure of tissues and organs in standard volume renderings, such as abdominal CT scans [S5]. Popular styles derived from this paradigm include stippling, hatching, and silhouettes, drawing inspiration from the pen-and-ink family of illustration [S1, unofficial]. Subsequent work accelerated these methods using shading hardware [S4] and extended the framework with interest-based toolkits [S1, unofficial].

## Sources
[S1] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S2] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S3] [PDF] Non-Photorealistic Volume Visualization, https://www.cg.tuwien.ac.at/courses/Seminar/SS2003/Ergebnisse/LangerCarolineArtnerMartin_NPVR.pdf, fetched 2026-10-26 (unofficial)
[S4] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
[S5] PDF Volume illustration: nonphotorealistic rendering of volume models ..., https://www.csee.umbc.edu/~rheingan/pubs/volillus.tvcg01.pdf, fetched 2026-10-27
[S6] PDF Transfer Functions for Direct Volume Rendering, https://www.cs.purdue.edu/homes/xmt/classes/slides/CS530/Transfer_Functions.pdf, fetched 2026-10-28 (unofficial)
