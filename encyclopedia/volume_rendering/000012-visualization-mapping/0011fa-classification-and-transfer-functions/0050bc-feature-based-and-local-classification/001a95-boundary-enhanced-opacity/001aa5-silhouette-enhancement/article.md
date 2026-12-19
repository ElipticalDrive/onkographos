# Silhouette Enhancement

Also called: Oriented Feature Enhancement, Orthogonal gradient opacity modulation, SilhouetteEnhancementVolumeStyle, View-Vector Silhouette

## Overview
Silhouette Enhancement is a feature-based classification technique that emphasizes object boundaries in volume rendering by increasing the opacity of voxels where the local gradient vector is orthogonal to the view direction [S1][S2][S8, unofficial]. It solves the problem of ambiguous spatial relationships in semi-transparent volumes by drawing strong outlines that convey surface shape and relative depth [S4, unofficial][S5, unofficial]. Unlike [Boundary-Enhanced Opacity](795-boundary-enhanced-opacity.md), which scales opacity based solely on gradient magnitude, Silhouette Enhancement specifically targets the orientation of the boundary relative to the camera [S3, unofficial][S6].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume data $V$, base opacity transfer function $\alpha_g$, view direction vector $V_{dir}$ (normalized), and optional pre-computed surface normal texture $N$ [S1][S2][S8, unofficial].
*   **Output:** Enhanced opacity $\alpha_s$ (and optionally modified color) for each sample along the ray [S1][S8, unofficial].

**Data Structures:**
*   **Surface Normals ($N$):** A 3D texture storing the gradient direction for each voxel [S3, unofficial]. It must have at least 3 components (RGB or XYZ) and match the dimensions of the source data [S3, unofficial][S6].
*   **View Direction ($V_{dir}$):** A normalized 3D vector representing the direction from the sample point to the camera [S2][S8, unofficial].

**Parameters:**
*   $k_{sc}$: Controls scaling of non-silhouette regions and baseline opacity. Typical value: 0.9 [S7][S8, unofficial].
*   $k_{ss}$: Controls the amount of silhouette enhancement. Typical value: 50 [S7][S8, unofficial].
*   $k_{se}$: Controls the sharpness of the silhouette curve. Typical value: 0.25 [S8, unofficial].
*   $k_{f1}$: Scaling factor for opacity increase (alternative formulation). Typical value: 0.5 [S2].
*   $k_{f2}$: Non-linear tuning exponent (alternative formulation). Typical value: 0.4 [S2].
*   $silhouetteFactor$: Intensity of darkening/enhancement. Range [0, 1]. Default: 0.5 [S3, unofficial].

**Steps:**
1.  **Compute Gradient:** Calculate the volume gradient $\nabla f$ at the current sample point $r_i$ [S1]. Normalize it to obtain the surface normal approximation $\nabla f_n = \frac{\nabla f}{\|\nabla f\|}$ [S1][S8, unofficial].
2.  **Compute Silhouette Term:** Calculate the dot product between the normalized gradient $\nabla f_n$ and the view direction $V_{dir}$ [S5, unofficial]. The silhouette strength is determined by how perpendicular the gradient is to the view [S5, unofficial].
3.  **Modulate Opacity:** Apply one of the following formulas to compute the enhanced opacity $\alpha_s$ (or $o_s$) from the base opacity $\alpha_g$ (or $o_v$):
    *   *Formulation A (Exponential Scaling) [S2]:*
        $$ \alpha_{gf}(r_i) = \alpha_g(r_i) \left[ 1 + k_{f1} (1 - |\nabla f_n(r_i) \cdot V_{dir}|)^{k_{f2}} \right] $$
    *   *Formulation B (Power Law Modulation) [S7][S8, unofficial][S9, unofficial]:*
        $$ o_s = o_v \left( k_{sc} + k_{ss} (1 - |\nabla f_n \cdot V_{dir}|)^{k_{se}} \right) $$
        *Note: Source [S9, unofficial] text contains a typo using cross product notation in the formula description but dot product in the text explanation; the standard interpretation for silhouette detection is the dot product magnitude as shown in [S7][S8, unofficial] and the text description of [S9, unofficial] [S9, unofficial].*
    *   *Formulation C (X3D Style) [S3, unofficial]:*
        $$ O_g = O_v \times (1 - |n \cdot V|) \times silhouetteFactor $$
        This formulation is often used for edge coloring/darkening rather than pure opacity increase [S3, unofficial].
4.  **Handle Missing Normals:** If the surface normal texture is empty or dimension-mismatched, the implementation shall automatically determine the surface normal using algorithmic means (e.g., central differences) or interpolate/average adjacent voxels [S3, unofficial].
5.  **Composite:** Use $\alpha_s$ in the standard volume rendering integration equation [G]. Note that increasing opacity at silhouettes causes them to reach the opacity threshold faster, resulting in a darker appearance due to less transmission of underlying emission [S2][S8, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def silhouette_enhance(base_opacity, gradient, view_direction, k_sc, k_ss, k_se):
    """
    Computes silhouette-enhanced opacity using the power-law modulation structure [S7][S8, unofficial].
    
    Args:
        base_opacity (float): Original opacity alpha_g or o_v.
        gradient (vec3): Unnormalized volume gradient.
        view_direction (vec3): Normalized view vector V_dir.
        k_sc (float): Scaling factor for non-silhouette regions.
        k_ss (float): Amount of silhouette enhancement.
        k_se (float): Sharpness of the silhouette curve [S8, unofficial].
        
    Returns:
        float: Enhanced opacity o_s.
    """
    # Step 1: Normalize gradient to approximate surface normal
    gradient_magnitude = length(gradient)
    
    # Guard against zero gradient (interior of homogeneous region)
    if gradient_magnitude < 1e-6:
        return base_opacity
        
    normal = gradient / gradient_magnitude
    
    # Step 2: Compute silhouette factor
    # Dot product is 0 when perpendicular (silhouette), 1 when parallel
    dot_product = dot(normal, view_direction)
    abs_dot = abs(dot_product)
    
    # Perpendicularity term: 1 when dot is 0 (perpendicular)
    perpendicularity = 1.0 - abs_dot
    
    # Step 3: Apply power law modulation [S7][S8, unofficial]
    # Formula: o_s = o_v * (k_sc + k_ss * (1 - |n . V|)^k_se)
    term = k_sc + k_ss * (perpendicularity ** k_se)
    
    enhanced_opacity = base_opacity * term
    
    return enhanced_opacity
```

**Edge Cases and Pitfalls:**
*   **Zero Gradient:** In homogeneous regions, the gradient is zero [G]. The normal cannot be computed. The implementation must return the base opacity or handle the division by zero [G].
*   **Opacity Thresholding:** Increasing opacity at silhouettes makes them appear darker because the compositing function reaches the opacity threshold faster, reducing the accumulated emission from behind [S2][S8, unofficial]. This is a feature, not a bug, for sketch-like effects [S7][S8, unofficial].
*   **Normal Texture Mismatch:** If the provided normal texture dimensions do not match the source data, interpolation or averaging is required [S3, unofficial].
*   **Anterior Segment Imaging:** In specific medical applications (e.g., cornea visualization), the silhouette enhancement contribution ($k_{f1}$ or $k_{ss}$) may need to be reduced (e.g., by a factor of 10) to maintain transparency of anterior structures [S2].
*   **Data Noise:** Noisy data requires pre-filtering to prevent artifact propagation into the silhouette lines [S2].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per sample, where $N$ is the number of samples per ray [G]. The additional cost is the normalization of the gradient and a dot product, which is negligible compared to the transfer function lookup and integration [G].
*   **Memory Complexity:** $O(V)$ if pre-computing and storing surface normals in a 3D texture, where $V$ is the volume size [G]. If computed on-the-fly, no extra memory is needed beyond the gradient computation buffer [S3, unofficial][S6].
*   **Performance:** Hardware-acceleratable and suitable for real-time interactive exploration [S10].
*   **Strengths:** Significantly improves depth perception and shape recognition in semi-transparent volumes [S4, unofficial][S5, unofficial]. Effective for creating illustrative "sketch" styles [S7][S8, unofficial].
*   **Limitations:** Can obscure internal structures if the enhancement is too strong. Noisy data requires pre-filtering to prevent artifact propagation into the silhouette lines [S2].
*   **When to Use:** When spatial relationships between overlapping semi-transparent objects are ambiguous, or when an illustrative/sketch-like aesthetic is desired [S4, unofficial][S8, unofficial].
*   **When Not to Use:** When silhouette darkening artifacts interfere with diagnostic clarity, the enhancement contribution must be reduced (e.g., by a factor of 10 for anterior segments) [S2].

## Background
Silhouette enhancement in volume rendering was introduced by Ebert and Rheingans in 2000, extending surface illustration techniques (such as those by Salisbury and Interrante) to volumetric data [S1][S8, unofficial]. The technique is inspired by the artistic practice of silhouette drawing, where the outline of an object is the primary cue for shape recognition [S1]. It has since been incorporated into various visualization toolkits and standards, including the X3D standard (`SilhouetteEnhancementVolumeStyle`) [S3, unofficial] and medical imaging pipelines for intraoperative OCT [S2]. It is frequently applied alongside [Boundary-Enhanced Opacity](795-boundary-enhanced-opacity.md) to combine boundary detection with orientation-based emphasis [S8, unofficial].

## Sources
[S1] Volume illustration for medicine and flows, https://doi.org/10.1145/1185657.1185694, fetched 2026-10-28
[S2] Enhanced volumetric visualization for real time 4D intraoperative ophthalmic swept-source OCT, https://doi.org/10.1364/boe.7.001815, fetched 2026-11-08
[S3] DTIC ADA469447: Development of an Amendment to X3D to Create a Standard Specification of Medical Image Volume Rendering, Segmentation, and Registration, https://archive.org/details/DTIC_ADA469447, fetched 2026-10-26 (unofficial)
[S4] [PDF] Non-Photorealistic Volume Visualization, https://www.cg.tuwien.ac.at/courses/Seminar/SS2003/Ergebnisse/LangerCarolineArtnerMartin_NPVR.pdf, fetched 2026-10-26 (unofficial)
[S5] Illustrative Visualization for Medicine and Science, https://doi.org/10.2312/egt.20061068, fetched 2026-10-26 (unofficial)
[S6] Interactive Multi-volume Visualization, https://doi.org/10.1007/3-540-46080-2_11, fetched 2026-10-26
[S7] PDF Volume illustration: nonphotorealistic rendering of volume models ..., https://www.csee.umbc.edu/~rheingan/pubs/volillus.tvcg01.pdf, fetched 2026-10-27
[S8] Non-Photorealistic Rendering of Volume Models, https://www.cs.umbc.edu/~rheingan/pubs/volillus00.pdf, fetched 2026-10-27 (unofficial)
[S9] Non-Photorealistic Rendering of Volume Models, https://userpages.cs.umbc.edu/ebert/npr/volillus.pdf, fetched 2026-10-27 (unofficial)
[S10] PDF Visualization of Multidimensional, Multivariate Volume Data Using ..., https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/pg-086_stompel_a_NEW.pdf, fetched 2026-10-28
