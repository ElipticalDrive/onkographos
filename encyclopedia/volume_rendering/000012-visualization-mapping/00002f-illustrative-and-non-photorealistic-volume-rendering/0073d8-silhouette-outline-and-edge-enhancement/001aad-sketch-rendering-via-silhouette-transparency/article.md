# Sketch Rendering via Silhouette Transparency

Also called: Volume Sketching, Volumetric Sketch Lines

## Overview
This method creates a sketch-like appearance by rendering volume features as lines or edges, making non-silhouette regions transparent and applying shadows based on the original volume's opacity [S1][S2, unofficial]. It differs from standard illustrative rendering by aggressively modulating opacity based on silhouette strength to abstract continuous volumetric data into discrete, sketch-like outlines, rather than preserving the full volumetric density structure [S1][S2, unofficial].

## How it works
**Inputs:**
*   Volume scalar field, view direction, light direction, sketch color (e.g., white or black), original volume opacity $\alpha_{orig}$ computed from the transfer function, parameters $k_{sc}$, $k_{ss}$, $k_{se}$ [S1][S2, unofficial].

**Outputs:**
*   Final fragment color and opacity [S1][S2, unofficial].

**Data Structures:**
*   Not given in the sources.

**Steps:**
1.  **Compute Silhouette Enhancement Factor:** Modulate opacity based on the alignment between the view direction and the volume gradient normal. Features oriented toward the viewer have decreased opacity, while features near silhouette edges retain high opacity [S1][S2, unofficial]. The exact mathematical formulation is not provided in the sources [G].
2.  **Determine Sketch Opacity:** Map the enhancement factor to the final opacity. Regions with low enhancement become transparent (opacity near 0), while regions with high enhancement remain opaque [S2, unofficial].
3.  **Set Sketch Color:** Assign the base fragment color to the specified sketch color [S2, unofficial].
4.  **Calculate Shadows:** Compute shadowing using the *original* volume opacity $\alpha_{orig}$, not the modulated sketch opacity, to provide shading to the sketch lines [S1][S2, unofficial].
5.  **Composite Final Color:** Combine the sketch color, modulated opacity, and shadow term using front-to-back compositing [G].

**Parameters:**
*   $k_{sc} = 0.9$, $k_{ss} = 50$, $k_{se} = 0.25$ [S1][S2, unofficial].

**Edge Cases:**
*   Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sketch_render_ray(ray_origin, ray_dir, step_size, num_steps, volume_data, k_sc, k_ss, k_se, sketch_color):
    results = []
    T = 1.0
    C_acc = [0.0, 0.0, 0.0]
    for i in range(num_steps):
        pos = ray_origin + ray_dir * (i * step_size)
        grad_n = normalize(volume_data.gradient(pos))
        alpha_orig = volume_data.opacity(pos)

        # Silhouette factor: decreases opacity for features facing viewer [G]
        dot_val = max(0.0, dot(grad_n, ray_dir))
        E_sil = exp(-k_ss * (dot_val - k_sc)**2)**k_se
        alpha_final = E_sil

        # Shadow calculation based on original opacity [G]
        shadow = 1.0 - alpha_orig

        # Front-to-back compositing
        alpha_contrib = alpha_final * T * shadow
        C_acc = [C_acc[j] + sketch_color[j] * alpha_contrib for j in range(3)]
        T = T * (1.0 - alpha_contrib)

        results.append([C_acc[0], C_acc[1], C_acc[2], 1.0 - T])
    return results
```

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Strengths:** Effectively emphasizes feature orientation and creates clear, stylized outlines of complex internal structures, such as the liver honeycomb and kidney interior [S1][S2, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** When a sketch-like appearance is desired by making non-volumetric silhouettes transparent and shading them based on original volume opacity [S2, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The technique originates from research on non-photorealistic rendering of volume models [S1][S2, unofficial]. It was developed to visualize complex internal structures in medical volumes by abstracting them into sketch-like forms that highlight boundaries and orientation [S1][S2, unofficial].

## Sources
[S1] Volume illustration: nonphotorealistic rendering of volume models, https://www.csee.umbc.edu/~rheingan/pubs/volillus.tvcg01.pdf, fetched 2026-10-27
[S2] Non-Photorealistic Rendering of Volume Models, https://userpages.cs.umbc.edu/ebert/npr/volillus.pdf, fetched 2026-10-27 (unofficial)
