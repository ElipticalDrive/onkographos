# Beta Decomposition

Also called: Geometry Decomposition, Lighting Decomposition

## Overview
Beta Decomposition is a post-training analysis technique that separates a Deformable Beta Splatting scene into distinct geometric frequency bands and diffuse/specular lighting components by leveraging the Beta Kernel's parameterization [S1]. It enables the isolation of low-frequency solid geometry from high-frequency textures, and the separation of static diffuse color from view-dependent specular highlights, capabilities not available in standard Gaussian Splatting [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained Deformable Beta Splatting scene consisting of a set of primitives $\mathcal{P}$, each defined by its position, Beta Kernel parameters $\alpha_i, \beta_i$, and Spherical Harmonics (SH) coefficients for view-dependent color [S1].
*   **Output:** Two decomposed scene representations: one containing only the geometric structure (geometry decomposition) and one containing only the lighting effects (lighting decomposition) [S1].

**Data Structures:**
The primitive data structure includes:
*   $\alpha_i, \beta_i$: Beta Kernel shape parameters, where $\beta_i$ intrinsically controls the geometry frequency representation [S1].
*   $\mathbf{c}_{i,0}$: Zero-degree SH coefficient representing the base color or diffuse component [S1].
*   $\mathbf{c}_{i,k}$: Non-zero degree SH coefficients representing specular and view-dependent details [S1].

**Steps:**
1.  **Geometry Decomposition:**
    *   Evaluate the $\beta_i$ parameter for each primitive [S1].
    *   Calculate the mean $\beta$ value across all primitives: $\bar{\beta} = \frac{1}{N} \sum_{i=1}^{N} \beta_i$ [S1].
    *   Define a threshold $\tau = \bar{\beta}$ [S1].
    *   Split primitives into two sets:
        *   **Low-frequency (Geometry):** $P_{\text{geo}} = \{ i \mid \beta_i < \tau \}$, representing fundamental geometric structures [S1].
        *   **High-frequency (Texture):** $P_{\text{tex}} = \{ i \mid \beta_i \ge \tau \}$, representing fine surface variations and textures [S1].
    *   To render the geometry-only view, render only primitives in $P_{\text{geo}}$ using their original parameters but ignoring view-dependent lighting variations (using only diffuse color) [S1].
2.  **Lighting Decomposition:**
    *   **Diffuse Component:** Extract the base color $\mathbf{c}_{i,0}$ for all primitives [S1]. Render the scene using only these zero-degree SH coefficients, effectively removing view-dependent effects [S1].
    *   **Specular Component:** Isolate the specular term by using only the non-zero degree SH coefficients ($\mathbf{c}_{i,k}$ for $k > 0$) for rendering [S1]. The base color $\mathbf{c}_{i,0}$ is set to zero or ignored [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def beta_decomposition(primitives):
    """
    Decomposes a Deformable Beta Splatting scene into geometry and lighting components.
    
    Args:
        primitives: List of primitive dictionaries, each with keys:
            - 'beta': float, the Beta Kernel parameter controlling geometry frequency.
            - 'c0': float, zero-degree SH coefficient (diffuse base color).
            - 'c_sh': list, higher-degree SH coefficients (specular/view-dependent).
            
    Returns:
        geo_primitives: List of primitives for geometry-only rendering.
        spec_primitives: List of primitives for specular-only rendering.
    """
    # Step 1: Geometry Decomposition
    # Calculate mean beta to determine threshold
    mean_beta = sum(p['beta'] for p in primitives) / len(primitives)
    
    geo_primitives = [p for p in primitives if p['beta'] < mean_beta]
        
    # Step 2: Lighting Decomposition
    spec_primitives = []
    for p in primitives:
        # Create a modified primitive for specular rendering
        spec_p = {'beta': p['beta'], 'c0': 0.0, 'c_sh': p['c_sh']}
        spec_primitives.append(spec_p)
        
    return geo_primitives, spec_primitives
```

**Parameters:**
*   **Threshold ($\tau$):** The mean $\beta$ value is the default threshold [S1].
*   **SH Degree:** Zero-degree coefficients are used for diffuse color, while non-zero degree coefficients are used for specular effects [S1].

**Edge Cases and Pitfalls:**
*   **Mirror-like Reflections:** Spherical Beta Functions struggle to accurately model mirror-like reflections and anisotropic specular highlights [S1].
*   **Distant Backgrounds:** The frustum model causes Beta Kernels to incorrectly optimize flat geometries for distant backgrounds, distorting the overall $\beta$ geometry distribution [S1].
*   **Popping Artifacts:** Rasterization-based depth approximation during sorting can cause popping artifacts [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Enables artistic control and analysis of scene components (geometry vs. texture, diffuse vs. specular) which is difficult with standard Gaussian Splatting [S1].
*   **Limitations:** The decomposition relies on the quality of the Beta Kernel parameterization [G]. The method is specific to Deformable Beta Splatting and does not apply to other splatting methods [G].

## Background
Beta Decomposition was introduced as part of the Deformable Beta Splatting (DBS) framework [S1]. DBS advances real-time radiance field rendering by using deformable Beta Kernels for adaptive geometry representation and Spherical Betas for view-dependent color [S1]. The decomposition capability arises from the dual role of the Beta Kernel in encoding both volumetric splatting and view-dependent color information [S1].

## Sources
[S1] Deformable Beta Splatting, https://doi.org/10.1145/3721238.3730716, fetched 2026-11-08
