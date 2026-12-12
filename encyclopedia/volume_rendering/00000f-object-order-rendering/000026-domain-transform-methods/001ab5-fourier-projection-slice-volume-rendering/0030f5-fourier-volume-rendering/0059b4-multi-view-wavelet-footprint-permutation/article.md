# Multi-view Wavelet Footprint Permutation

Also called: Multi-view arrangement, Multiview Rendering, Multiview Rendering via Wavelet Symmetry, Tensor-product multiview, Triple view rendering

## Overview
Multi-view Wavelet Footprint Permutation is a rendering technique that generates images from multiple viewing directions simultaneously by exploiting the symmetry of 3D tensor-product wavelets, allowing footprint reuse without computational overhead for splat computation [S1, unofficial]. It solves the problem of missing depth cues and occlusion information inherent in single-view X-ray-like splatting by presenting the volume from different directions in a single window [S1, unofficial]. Unlike calculating footprints for each view independently, this method reuses footprints via permutations, reducing computation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume data represented by wavelet coefficients; camera parameters $\alpha$ and $\beta$ defining viewing angles; a set of 8 precomputed footprint textures for View 1 generated via the Fourier Projection-Slice (FPS) theorem [S1, unofficial].
*   **Output:** Three simultaneous rendered views (View 1, View 2, View 3) presented in a single window [S1, unofficial].

**Data Structures:**
1.  **Lookup Table for Permutations and Negations:** A table mapping basis function indices (0-7) to permutation indices and intensity negation factors for each view [S1, unofficial]. The basis functions are types 0 to 7, corresponding to tensor products of 1D basis functions $\phi$ (scaling) and $\psi$ (wavelet) along x, y, and z directions [S1, unofficial].
    *   Structure: Array of 3 entries (one per view). Each entry contains:
        *   `permutation`: Array of 8 integers (indices 0-7).
        *   `negations`: Array of 8 integers (+1 or -1).
2.  **Footprint Textures:** 8 textures (Tex0 to Tex7) representing the 2D splat footprints of the 8 basis functions for View 1, calculated using the FPS theorem [S1, unofficial].

**Lookup Table Definition:**
The specific permutations and negations for the three views are defined as follows [S1, unofficial]:

| View | Permutations (indices 0-7) | Negations (indices 0-7) |
| :--- | :--- | :--- |
| View 1 | `[0, 1, 2, 3, 4, 5, 6, 7]` | `[1, 1, 1, 1, 1, 1, 1, 1]` |
| View 2 | `[0, 1, 4, 5, 2, 3, 6, 7]` | `[1, 1, 1, -1, -1, 1, 1, -1]` |
| View 3 | `[0, 4, 2, 6, 1, 5, 3, 7]` | `[1, 1, 1, 1, 1, -1, -1, -1]` |

**Numbered Steps:**

1.  **Generate Lookup Table:** Create the lookup table for basis function types 0 to 7 to ensure correct footprint calculation [S1, unofficial]. The table maps each basis function index $i \in [0, 7]$ to a permutation index $p_i$ and a negation factor $n_i$ for each view [S1, unofficial].
2.  **Calculate View 1 Textures:** For View 1, calculate 8 textures (Tex0 to Tex7) for the basis functions using the Fourier Projection-Slice (FPS) theorem [S1, unofficial]. These textures represent the 2D footprints of the 3D basis functions projected onto the View 1 plane [S1, unofficial].
3.  **Determine View 2 Footprints:** For View 2, reuse the footprints calculated for View 1 [S1, unofficial]. The footprint for the basis function is equal for View 1 and View 2 due to symmetry [S1, unofficial]. However, the coefficients must be permuted and negated according to the View 2 lookup table [S1, unofficial]. Specifically, apply the permutation `[0, 1, 4, 5, 2, 3, 6, 7]` to the basis function indices and multiply intensities by the negation vector `[1, 1, 1, -1, -1, 1, 1, -1]` [S1, unofficial].
4.  **Determine View 3 Footprints:** For View 3, use the footprint of the function (texture 4) of View 1 for certain basis functions, applying specific permutations [S1, unofficial]. Apply the permutation `[0, 4, 2, 6, 1, 5, 3, 7]` to the basis function indices and multiply intensities by the negation vector `[1, 1, 1, 1, 1, -1, -1, -1]` [S1, unofficial].
5.  **Apply Permutations and Negations:** For each view, iterate through the 8 basis functions [S1, unofficial]. For basis function $i$, retrieve the permutation index $p_i$ and negation factor $n_i$ from the lookup table [S1, unofficial]. The footprint used for splatting is Texture $p_i$ [S1, unofficial]. The coefficient for this footprint is multiplied by $n_i$ [S1, unofficial]. If intensity inversion is required, multiply the intensity by -1 [S1, unofficial].
6.  **Render:** Splat the permuted and negated footprints onto the respective projection planes for each view [S1, unofficial]. The projection planes are defined by vectors $u$ and $v$ for each view [S1, unofficial].

**Formulas:**
The projection planes $P_i$ for the three views are spanned by vectors $u_i$ and $v_i$, defined by camera parameters $\alpha$ and $\beta$ [S1, unofficial]:

*   **View 1:**
    $$u_1 = [-\sin(\alpha), \cos(\alpha), 0]$$
    $$v_1 = [-\cos(\alpha)\sin(\beta), -\sin(\alpha)\sin(\beta), \cos(\beta)]$$

*   **View 2:**
    $$u_2 = [-\cos(\alpha), -\sin(\alpha), 0]$$
    $$v_2 = [-\sin(\alpha)\sin(\beta), \cos(\alpha)\sin(\beta), \cos(\beta)]$$

*   **View 3:**
    $$u_3 = [0, \cos(\alpha), \sin(\alpha)]$$
    $$v_3 = [-\cos(\beta), -\sin(\alpha)\sin(\beta), \cos(\alpha)\sin(\beta)]$$

**Parameters:**
*   $\alpha, \beta$: Camera parameters defining the viewing angles. In the example, $\alpha = 0.66, \beta = 0.91$ [S1, unofficial].
*   Number of basis function textures: 8 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The angles between individual viewing planes are not constant and depend on the initial selection of camera parameters $\alpha$ and $\beta$ [S1, unofficial].
*   The method assumes tensor-product wavelets [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_view_wavelet_footprint_permutation(coefficients, view1_textures, alpha, beta, W, H):
    """
    Renders volume data from three views using footprint permutation.
    
    Args:
        coefficients: List of 8 floats representing wavelet coefficients for basis functions 0-7.
        view1_textures: List of 8 2D arrays representing footprints for View 1.
        alpha: Camera parameter for viewing angles.
        beta: Camera parameter for viewing angles.
        W: Output image width.
        H: Output image height.
        
    Returns:
        views: List of 3 rendered 2D arrays (View 1, View 2, View 3).
    """
    import math
    
    lookup_table = {
        'View 1': {'permutations': [0, 1, 2, 3, 4, 5, 6, 7], 'negations': [1, 1, 1, 1, 1, 1, 1, 1]},
        'View 2': {'permutations': [0, 1, 4, 5, 2, 3, 6, 7], 'negations': [1, 1, 1, -1, -1, 1, 1, -1]},
        'View 3': {'permutations': [0, 4, 2, 6, 1, 5, 3, 7], 'negations': [1, 1, 1, 1, 1, -1, -1, -1]}
    }
    
    u1 = [-math.sin(alpha), math.cos(alpha), 0]
    v1 = [-math.cos(alpha)*math.sin(beta), -math.sin(alpha)*math.sin(beta), math.cos(beta)]
    u2 = [-math.cos(alpha), -math.sin(alpha), 0]
    v2 = [-math.sin(alpha)*math.sin(beta), math.cos(alpha)*math.sin(beta), math.cos(beta)]
    u3 = [0, math.cos(alpha), math.sin(alpha)]
    v3 = [-math.cos(beta), -math.sin(alpha)*math.sin(beta), math.cos(alpha)*math.sin(beta)]
    projection_planes = {'View 1': (u1, v1), 'View 2': (u2, v2), 'View 3': (u3, v3)}
    
    views = []
    
    for view_name in ['View 1', 'View 2', 'View 3']:
        lt = lookup_table[view_name]
        perms = lt['permutations']
        negs = lt['negations']
        u, v = projection_planes[view_name]
        
        image = [[0.0 for _ in range(W)] for _ in range(H)]
        
        for i in range(8):
            texture_index = perms[i]
            sign = negs[i]
            footprint = view1_textures[texture_index]
            effective_coeff = coefficients[i] * sign
            
            # The exact projection of the footprint onto the plane spanned by u and v,
            # and accumulation into the image, is handled by the parent method [G].
            # Here we simulate the coefficient scaling and texture selection.
            for r in range(H):
                for c in range(W):
                    image[r][c] += effective_coeff * footprint[r][c]
                    
        views.append(image)
        
    return views
```

## Subtopics

### Frequency Domain Depth Cueing
Adds depth cues to frequency domain rendering. Not given in the sources. [6400-frequency-domain-depth-cueing.md]

### Fourier Domain Approximate Shading
Simulates shading in the frequency domain. Not given in the sources. [6892-fourier-domain-approximate-shading.md]

### Polar Coordinate Fourier Volume Rendering
Uses polar coordinates in the frequency domain for rendering. Not given in the sources. [7426-polar-coordinate-fourier-volume-rendering.md]

## Operating characteristics
*   **Time Complexity:** The method reduces computation by reusing footprints. Calculating footprints for each view independently would require 3x the footprint calculation cost. By reusing View 1 footprints and applying permutations, the footprint calculation cost is reduced to 1x, with only permutation and negation overhead for Views 2 and 3 [S1, unofficial].
*   **Memory Complexity:** Requires storing 8 footprint textures, regardless of the number of views. Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** The method scales well with the number of basis functions, as the permutation table size is fixed at 8 for 3D tensor-product wavelets [S1, unofficial].
*   **Strengths:** Provides depth cues and occlusion information missing in single-view splatting; reduces computational overhead for multi-view rendering by reusing footprints [S1, unofficial].
*   **Limitations:** The angles between viewing planes are not constant and depend on camera parameters; limited to 3 views in the described implementation; requires tensor-product wavelets [S1, unofficial].
*   **When to use:** When depth cues and occlusion information are critical, and the volume data is represented by tensor-product wavelets [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Multi-view Wavelet Footprint Permutation was introduced in the context of compression domain volume rendering. It exploits the symmetry of 3D tensor-product wavelets to extend single-view splatting to a multi-view renderer without computational overhead for splat computation [S1, unofficial]. The technique is based on the Fourier Projection-Slice theorem and the properties of tensor-product functions constructed from permutations of 1D basis functions [S1, unofficial].

## Sources
[S1] Compression Domain Volume Rendering for Distributed ..., https://cgl.ethz.ch/Downloads/Publications/Tutorials/1998/tu_Gro98-4.pdf, fetched 2026-10-26 (unofficial)
