# Lit Sphere Shading

Also called: Lit sphere map shading, Sphere map shading

## Overview
Lit sphere shading is a non-photorealistic illumination technique that captures artistic lighting by using a pre-rendered image of a sphere as a lookup table [S1][S2, unofficial]. It represents object shading as a function of eye-space normal orientation, allowing the sphere to act as a proxy for illumination [S1][S2, unofficial]. Unlike methods that compute physical light transport, it decouples lighting from the rendering equation and relies entirely on view-dependent orientation to modulate color [G].

## How it works
**Inputs:**
*   A lit sphere map: A square texture containing an image of a sphere shaded in a desired artistic style, rendered under orthographic projection [S1][S2, unofficial].
*   Eye-space normal vector $\mathbf{n} = (n_x, n_y, n_z)$ for the current fragment, derived from the normalized volume gradient [S1][S2, unofficial].

**Outputs:**
*   Final fragment color $c$, sampled from the lit sphere map based on the normal's orientation [S1][S2, unofficial].

**Data Structures:**
*   **Lit Sphere Map:** A 2D square texture of resolution $R \times R$. Resolution not given in the sources.
    *   Texels outside an inscribed disk of radius $R/2$ centered at $(R/2, R/2)$ are undefined and never accessed [S1][S2, unofficial].
    *   The center of the disk $(R/2, R/2)$ corresponds to normal vectors parallel to the viewing direction ($\mathbf{n} = (0, 0, 1)$) [S1][S2, unofficial].
    *   The circumference of the disk corresponds to normal vectors orthogonal to the viewing direction ($n_z = 0$) [S1][S2, unofficial].

**Steps:**
1.  **Preparation (Offline/Setup):** Render or obtain an image of a sphere under orthographic projection shaded in the target artistic style [S1][S2, unofficial]. This image serves as the lit sphere map [S2, unofficial]. The light source is treated as a "headlight," rotating with the camera, making the lighting view-dependent [S1].
2.  **Fragment Processing:** For each fragment in the volume rendering pass:
    a. Compute the normalized eye-space normal $\mathbf{n} = (n_x, n_y, n_z)$ from the volume gradient [S1][S2, unofficial].
    b. Extract the $n_x$ and $n_y$ components. These values lie in the range $[-1, 1]$ [S1][S2, unofficial].
    c. Convert $n_x$ and $n_y$ to texture coordinates $(u, v)$ in the range $[0, 1]$ using the linear mapping:
       $$ u = \frac{n_x + 1}{2} $$
       $$ v = \frac{n_y + 1}{2} $$
       [S1][S2, unofficial]
    d. Clamp $u$ and $v$ to $[0, 1]$ to handle floating-point precision errors that may push coordinates slightly outside the valid range [G].
    e. Sample the lit sphere map at $(u, v)$ to retrieve the stylized color [S1][S2, unofficial].
    f. Assign the sampled color to the fragment [S1][S2, unofficial].

**Parameters:**
*   **Light Source Position:** Treated as a headlight (view-dependent) [S1].
*   **Texture Resolution:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Front/Back Face Ambiguity:** The $n_z$ component is ignored during indexing [S1][S2, unofficial]. Consequently, lighting does not distinguish between front and back faces [S1][S2, unofficial]. This is intentional because the gradient direction in volume data (used as the normal) might be flipped depending on data values at a material boundary [S1][S2, unofficial].
*   **Boundary Access:** Texture coordinates must be clamped or handled such that access remains within the valid disk region, although standard texture sampling usually handles out-of-bounds access via wrapping or clamping, which may result in undefined colors if not managed [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lit_sphere_shading(normal_eye_space, lit_sphere_map):
    """
    Shading function using a lit sphere map.
    
    Args:
        normal_eye_space: Normalized eye-space normal vector (nx, ny, nz).
        lit_sphere_map: 2D texture containing the pre-rendered lit sphere.
        
    Returns:
        Color sampled from the lit sphere map.
    """
    nx = normal_eye_space[0]
    ny = normal_eye_space[1]
    
    # Convert from [-1, 1] to [0, 1]
    u = (nx + 1.0) / 2.0
    v = (ny + 1.0) / 2.0
    
    # Clamp to [0, 1] to handle precision errors [G]
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))
    
    # Sample the texture. nz is intentionally ignored per the method definition.
    color = lit_sphere_map[u, v]
    return color
```

## Subtopics

### [Halftone Shading](19680-halftone-shading.md)
Halftone shading is a non-photorealistic illumination technique that represents gradual lighting variations through shading patterns of varying sizes, specifically disks whose radii are inversely proportional to illumination intensity. It is provided as an illustrative shading option within the [Lit Sphere Shading](785-lit-sphere-shading.md) framework.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per fragment for the lookup, assuming constant-time texture sampling [S1][S2, unofficial].
*   **Memory Complexity:** $O(R^2)$ for the lit sphere map texture, where $R$ is the texture resolution [S1][S2, unofficial].
*   **Performance:** The method is computationally inexpensive, replacing complex lighting calculations with a single texture lookup [S1][S2, unofficial].
*   **Strengths:**
    *   Captures general artistic shading styles easily [S1][S2, unofficial].
    *   View-dependent, which is often desired in volume visualization [S1][S2, unofficial].
    *   Styles can be extracted from existing artwork or rendered easily [S1][S2, unofficial].
*   **Limitations:**
    *   Fails to capture complex aspects of realistic illumination such as shadows cast by other objects or inter-reflections [S1][S2, unofficial].
    *   Does not distinguish between front and back faces, which may be a limitation for certain geometric interpretations, though it is beneficial for volume gradients [S1][S2, unofficial].

## Background
Lit sphere shading was originally presented by Sloan et al. [SMGG01] for the non-photorealistic rendering of polygonal models [S1][S2, unofficial]. It was adapted for volume rendering in the context of Style Transfer Functions [S1][S2, unofficial]. The technique leverages the fact that a sphere provides coverage of the complete set of unit normals, allowing an orthographic projection of a shaded sphere to capture all possible shading variations as a function of normal direction [S1][S2, unofficial]. Sloan et al. also described a method for extracting lit sphere maps from non-spherical regions in existing artwork, allowing for a large database of styles to be built with little effort [S1][S2, unofficial].

## Sources
[S1] Style Transfer Functions for Illustrative Volume Rendering, https://doi.org/10.1111/j.1467-8659.2007.01095.x, fetched 2026-10-26
[S2] Style Transfer Functions for Illustrative Volume Rendering, https://www.researchgate.net/publication/227615609_Style_Transfer_Functions_for_Illustrative_Volume_Rendering, fetched 2026-10-27 (unofficial)
