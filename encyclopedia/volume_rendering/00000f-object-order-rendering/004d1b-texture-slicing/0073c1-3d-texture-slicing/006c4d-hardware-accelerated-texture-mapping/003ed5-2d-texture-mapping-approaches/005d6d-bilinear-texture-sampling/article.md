# Bilinear Texture Sampling

Also called: Border Clamping Sampling, Unbounded Bilinear Texture Sampling, Unbounded Sampling [S1, unofficial]

## Overview
Bilinear Texture Sampling retrieves texture values from a 2D texture map at local coordinates $(u, v)$ on a primitive plane using bilinear interpolation combined with border clamping to handle out-of-bounds coordinates [S1, unofficial]. It solves the problem of dark edge artifacts and poor coverage found in bounded sampling approaches that use zero-padding for out-of-bounds areas [S1, unofficial]. It differs from bounded strategies like BBSplat, where color decays from the Gaussian center, by allowing texture information to extend beyond the primitive boundary for smoother transitions [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   $T_{\text{map}}$: The texture array, with resolution $T \times T$ where $T$ is an integer [S1, unofficial].
    *   $u, v$: Local coordinates on the primitive plane [S1, unofficial].
    *   $\sigma$: A shared hyperparameter controlling the span of the texture region within the primitive [S1, unofficial].
*   **Output:**
    *   $C$: The interpolated color value at $(u, v)$ [S1, unofficial].

**Data Structures**
*   The texture map $T_{\text{map}}$ is a 2D array of size $T \times T$ [S1, unofficial].
*   Coordinates $u, v$ are floating-point values representing local space [S1, unofficial].
*   Intermediate variables $i_u, i_v$ are integer indices; $f_u, f_v$ are fractional components [S1, unofficial].

**Steps**
1.  **Transform to Pixel Coordinates:** Convert local coordinates $(u, v)$ to pixel coordinates in the texture map. The transformation scales the local span defined by $\sigma$ to the texture resolution $T$ and shifts the origin [S1, unofficial]:
    $$ u_{\text{px}} = \frac{u + \sigma}{2\sigma} \cdot T - 0.5 $$
    $$ v_{\text{px}} = \frac{v + \sigma}{2\sigma} \cdot T - 0.5 $$
2.  **Border Clamping:** Clamp the transformed coordinates to the valid texture range $[0, T-1]$ to handle out-of-bounds access [S1, unofficial]:
    $$ u_{\text{px}} = \text{clamp}(u_{\text{px}}, 0, T - 1) $$
    $$ v_{\text{px}} = \text{clamp}(v_{\text{px}}, 0, T - 1) $$
3.  **Decompose Coordinates:** Compute the integer and fractional parts of the clamped coordinates [S1, unofficial]:
    $$ i_u = \lfloor u_{\text{px}} \rfloor, \quad f_u = u_{\text{px}} - i_u $$
    $$ i_v = \lfloor v_{\text{px}} \rfloor, \quad f_v = v_{\text{px}} - i_v $$
4.  **Compute Corner Indices:** Determine the indices for the four surrounding texels, ensuring they do not exceed the texture boundary [S1, unofficial]:
    $$ i_{u+1} = \min(i_u + 1, T - 1) $$
    $$ i_{v+1} = \min(i_v + 1, T - 1) $$
5.  **Bilinear Interpolation:** Sample the texture using the four corners weighted by the fractional parts [S1, unofficial]:
    $$ C = (1 - f_u)(1 - f_v)T_{\text{map}}[i_u, i_v] + f_u(1 - f_v)T_{\text{map}}[i_{u+1}, i_v] + (1 - f_u)f_vT_{\text{map}}[i_u, i_{v+1}] + f_u f_v T_{\text{map}}[i_{u+1}, i_{v+1}] $$

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def bilinear_sample(T_map, T_dim, u, v, sigma):
    """
    Perform unbounded bilinear texture sampling with border clamping.
    
    Args:
        T_map: 2D array of shape (T_dim, T_dim) containing texture values.
        T_dim: Integer resolution of the texture map (T x T).
        u: Local coordinate u on the primitive plane.
        v: Local coordinate v on the primitive plane.
        sigma: Hyperparameter controlling the span of the texture region.
        
    Returns:
        C: Interpolated color value.
    """
    # 1. Transform to pixel coordinates
    u_px = ((u + sigma) / (2 * sigma)) * T_dim - 0.5
    v_px = ((v + sigma) / (2 * sigma)) * T_dim - 0.5
    
    # 2. Border clamping to valid texture range [0, T_dim - 1]
    u_px = max(0.0, min(float(T_dim - 1), u_px))
    v_px = max(0.0, min(float(T_dim - 1), v_px))
    
    # 3. Compute integer and fractional parts
    i_u = math.floor(u_px)
    f_u = u_px - i_u
    i_v = math.floor(v_px)
    f_v = v_px - i_v
    
    # 4. Compute corner indices with boundary check
    i_u_next = min(i_u + 1, T_dim - 1)
    i_v_next = min(i_v + 1, T_dim - 1)
    
    # 5. Bilinear interpolation
    c00 = T_map[i_u, i_v]
    c10 = T_map[i_u_next, i_v]
    c01 = T_map[i_u, i_v_next]
    c11 = T_map[i_u_next, i_v_next]
    
    C = ((1 - f_u) * (1 - f_v) * c00 +
         f_u * (1 - f_v) * c10 +
         (1 - f_u) * f_v * c01 +
         f_u * f_v * c11)
         
    return C
```

**Parameters**
*   $\sigma$: A shared hyperparameter controlling the span of the texture region within the primitive [S1, unofficial]. Similar to Gaussian Billboards, it controls the relative span of the textured region [S1, unofficial].
*   $T$: The resolution of the texture map ($T \times T$) [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Out-of-bounds coordinates:** The method explicitly handles coordinates outside the valid local range by clamping to the texture boundary, preventing undefined behavior [S1, unofficial].
*   **Dark Edge Artifacts:** Using bounded sampling (like BBSplat) with standard 2DGS opacity causes dark edge artifacts because color decays from the center [S1, unofficial]. This method prevents this by ensuring equal weights across the four bilinear corners, relying solely on 2DGS opacity for alpha fall-off [S1, unofficial].
*   **Precision:** The transformation formula involves division by $2\sigma$. Not given in the sources.

### Subtopics
*   **2D Texture-Based Volume Rendering:** Maps 2D textures onto volume primitives. Not given in the sources. [Link](916-2d-texture-based-volume-rendering.md)
*   **Palette Texture Volume Rendering:** Uses palette index lookup for color mapping. Not given in the sources. [Link](6502-palette-texture-volume-rendering.md)
*   **Cabral Texture Mapping:** Applies Cabral's geometric mapping approach. Not given in the sources. [Link](7257-cabral-texture-mapping.md)
*   **Wall Surface Projection & Texture Mapping:** Projects textures onto planar wall-like surfaces. Not given in the sources. [Link](9883-wall-surface-projection-texture-mapping.md)
*   **TileTrees:** Uses a hierarchical tiling structure for texture storage. Not given in the sources. [Link](17466-tiletrees.md)
*   **Adapted Coordinate Texture (ACT) Module:** Adapts coordinate systems for texture mapping. Not given in the sources. [Link](19576-adapted-coordinate-texture-act-module.md)
*   **Projective Texture Mapping:** Maps textures using projective geometry. Not given in the sources. [Link](19668-projective-texture-mapping.md)

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample, involving a constant number of arithmetic operations and texture lookups [G].
*   **Memory Complexity:** $O(T^2)$ for the texture map storage, where $T$ is the texture resolution [G].
*   **Strengths:** Prevents dark edge artifacts common in bounded sampling; provides smoother transitions by extending texture information beyond primitive boundaries; simple to implement [S1, unofficial].
*   **Limitations:** Relies on a shared hyperparameter $\sigma$ which may require tuning; texture complexity is limited by the resolution $T$ [S1, unofficial].
*   **When to use:** When rendering textured primitives (e.g., 2DGS) and avoiding dark edges at boundaries is important [S1, unofficial].
*   **When not to use:** When bounded color decay from the center is explicitly desired (e.g., BBSplat style) [S1, unofficial].

## Background
Bilinear Texture Sampling was introduced in the context of "Less Gaussians, Texture More" (LGTM), a method for 4K feed-forward textured splatting [S1, unofficial]. It was developed to address limitations in vanilla 3DGS texture complexity and bounded sampling artifacts [S1, unofficial]. The method is similar to Gaussian Billboards (Weiss & Bradley 2024), where $\sigma$ controls the relative span of the textured region [S1, unofficial]. It differs from BBSplat (Svitov et al. 2025) by using unbounded sampling with border clamping instead of bounded sampling with color decay [S1, unofficial].

## Sources
[S1] Less Gaussians, Texture More: 4K Feed-Forward Textured Splatting, https://doi.org/10.48550/arXiv.2603.25745, fetched 2026-10-30 (unofficial)
