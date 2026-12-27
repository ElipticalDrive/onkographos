# Approximate PT with 2D Texture Mapping

Also called: 2D Texture Mapping PT, 2D texture mapping for PT, Approximate PT, Linear Approximation for Arbitrary Transfer Functions in PT, Linear approximation of integrals

## Overview
This method renders projected tetrahedra by approximating the volume rendering integral's dependency on ray length $l$ with linear terms, implemented via vertex color modulation, while tabulating the remaining dependencies on front and back scalar values ($s_f, s_b$) into a 2D texture map [S1]. It differs from sibling methods like [Marching Tetrahedrons Algorithm](940-marching-tetrahedrons-algorithm.md) by enabling arbitrary (non-linear) transfer functions through hardware-accelerated 2D texturing, avoiding the memory constraints and limited hardware support associated with 3D texture mapping approaches [S1].

## How it works
**Inputs:**
*   Tetrahedron vertices with associated scalar field values $s_f$ (front) and $s_b$ (back) relative to the view direction [S1].
*   Ray length $l$ for each vertex [S1].
*   Density function $\rho(s)$ and absorption coefficient function $\kappa(s)$ [S1].
*   Background color/intensity $I$ [S1].
*   Reference length $\bar{l}$ (typically the average cell thickness) [S1].

**Outputs:**
*   Final color $I'$ for the pixel covered by the projected tetrahedron [S1].

**Data Structures:**
*   **2D Texture Map:** A 2D texture of dimensions $D \times D$ (typically $256 \times 256$) [S1]. Each texel stores two values: $\text{RGB}_{t2D}$ (precomputed color integral) and $\alpha_{t2D}$ (precomputed opacity) [S1]. The texture is indexed by the front and back scalar values $s_f$ and $s_b$ [S1].
*   **Vertex Colors:** The four vertices of the projected tetrahedron are assigned RGBA colors [S1]. The RGB and Alpha components are set to $(l/\bar{l}, l/\bar{l}, l/\bar{l}, l/\bar{l})$ and then scaled by the maximum opacity value in the texture map ($\alpha_{max}$) to prevent clamping for $l > \bar{l}$ [S1].

**Steps:**
1.  Evaluate the integrals for a constant reference length $\bar{l}$ to populate the 2D texture map with $\text{RGB}_{t2D}$ and $\alpha_{t2D}$ [S1].
2.  Scale the texture map entries by the reciprocal of the maximum opacity value in the texture map ($\alpha_{max}$) to avoid clamping for $l > \bar{l}$ [S1].
3.  Set vertex colors' RGBA components to $(l/\bar{l}, l/\bar{l}, l/\bar{l}, l/\bar{l})$ [S1].
4.  Scale these vertex colors by $\alpha_{max}$ [S1].
5.  Render using OpenGL blending with source factor GL_ONE and destination factor GL_ONE_MINUS_SRC_ALPHA [S1].

**Formula:**
The final color $I'$ is computed as:
$$ I' = \frac{l}{\bar{l}} \times \text{RGB}_{t2D} + \left( 1 - \frac{l}{\bar{l}} \times \alpha_{t2D} \right) \times I $$
Where:
*   $l$ is the ray length [S1].
*   $\bar{l}$ is the constant reference length [S1].
*   $\text{RGB}_{t2D}$ and $\alpha_{t2D}$ are the values sampled from the 2D texture map based on $s_f$ and $s_b$ [S1].
*   $I$ is the background color/intensity [S1].

The 2D texture map entries are defined for a constant length $\bar{l}$ as:
$$ \text{RGB}_{t2D} = \bar{l} \int_0^1 \exp \left( -\bar{l} \int_0^{t'} \rho(s_1(u')) du' \right) \kappa(s_1(t')) \rho(s_1(t')) dt' $$
$$ \alpha_{t2D} = 1 - \exp \left( -\bar{l} \int_0^1 \rho(s_1(t')) dt' \right) $$
Where $\rho$ is density, $\kappa$ is absorption coefficient, and $s_1(t')$ is the linearly interpolated scalar field along the ray segment parameterized by $t' \in [0, 1]$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trapezoidal_integral(func, a, b, n=64):
    """Standard trapezoidal rule for numerical integration [G]."""
    h = (b - a) / n
    total = 0.5 * (func(a) + func(b))
    for i in range(1, n):
        total += func(a + i * h)
    return total * h

def precompute_texture_map(scalar_min, scalar_max, density_func, absorption_func, ref_length, texture_size):
    """Step 1 & 2: Populate and scale the 2D texture map [S1]."""
    alpha_max = 0.0
    texture = [[(0.0, 0.0) for _ in range(texture_size)] for _ in range(texture_size)]
    
    for u in range(texture_size):
        for v in range(texture_size):
            sf = scalar_min + (u / texture_size) * (scalar_max - scalar_min)
            sb = scalar_min + (v / texture_size) * (scalar_max - scalar_min)
            
            # Compute alpha_t2d
            inner_integral = trapezoidal_integral(lambda t: density_func(sf + t * (sb - sf)), 0, 1)
            alpha_t2d = 1.0 - math.exp(-ref_length * inner_integral)
            
            # Compute rgb_t2d
            def integrand(t):
                inner_u = trapezoidal_integral(lambda u: density_func(sf + u * (sb - sf)), 0, t)
                return math.exp(-ref_length * inner_u) * absorption_func(sf + t * (sb - sf)) * density_func(sf + t * (sb - sf))
            rgb_t2d = ref_length * trapezoidal_integral(integrand, 0, 1)
            
            texture[u][v] = (rgb_t2d, alpha_t2d)
            if alpha_t2d > alpha_max:
                alpha_max = alpha_t2d
                
    # Step 2: Scale texture map entries by reciprocal of max opacity
    if alpha_max == 0:
        alpha_max = 1.0
    scale_factor = 1.0 / alpha_max
    for u in range(texture_size):
        for v in range(texture_size):
            rgb_t2d, alpha_t2d = texture[u][v]
            texture[u][v] = (rgb_t2d * scale_factor, alpha_t2d * scale_factor)
    return texture, alpha_max

def render_tetrahedron(vertices, vertex_scalars, texture, alpha_max, ref_length, background_color):
    """Steps 3-5: Assign vertex colors and prepare for hardware blending [S1]."""
    vertex_colors = []
    for i, v in enumerate(vertices):
        l = vertex_scalars[i].ray_length  # Ray length l is provided per vertex [S1]
        m = l / ref_length
        color_val = m * alpha_max
        vertex_colors.append((color_val, color_val, color_val, color_val))
        
    # Step 5: Hardware rasterization interpolates sf, sb, and vertex colors.
    # Fragment shader computes: I' = (m_frag / alpha_max) * texture_sample(sf, sb).rgb + (1 - (m_frag / alpha_max) * texture_sample(sf, sb).alpha) * background_color
    # Blending factors: GL_ONE, GL_ONE_MINUS_SRC_ALPHA [S1].
    return vertex_colors
```

**Parameters:**
*   $\bar{l}$: Constant reference length. Typical value: average cell thickness [S1].
*   Texture dimensions: Typically $256 \times 256$ [S1].

**Edge Cases and Pitfalls:**
*   **Linear Interpolation Artifacts:** The linear approximation of the integral's dependency on $l$ results in slightly smaller opacities and lighter colors compared to the exact solution [S1].
*   **Clamping:** For ray lengths $l > \bar{l}$, the modulation factor $l/\bar{l}$ exceeds 1. The scaling by $\alpha_{max}$ in vertex colors and reciprocal scaling in the texture map prevents clamping artifacts [S1].
*   **Thin Peaks:** The method may produce thin peaks resulting in unshaded isosurfaces, as noted in the source appendix [S1].

## Operating characteristics
*   **Memory:** Uses significantly less texture memory than 3D texture mapping methods (256 KB for a $256 \times 256$ map vs. 1 MB for a $64 \times 64 \times 64$ map) [S1].
*   **Hardware Support:** Supported by considerably more graphics systems than 3D texture mapping [S1].
*   **Quality:** The linear approximation introduces artifacts (lighter colors), but the ability to use larger 2D textures improves the resampling of transfer functions, resulting in sharper edges compared to lower-resolution 3D textures [S1].
*   **Performance:** Not explicitly quantified in terms of FPS, but the use of standard 2D texturing and blending is generally faster and more compatible than 3D texture mapping [S1].

## Background
This method was introduced as an improvement over hardware-supported 3D texture mapping for volume rendering, which was limited by high memory requirements (1 MB for $64^3$) and limited hardware support at the time [S1]. It allows for arbitrary transfer functions, which were previously restricted to linear functions within each cell in hardware-accelerated solutions [S1]. The approach builds on the shared principles of [Cell projection](26-cell-projection.md) [G].

## Sources
[S1] Hardware-Accelerated Volume And Isosurface Rendering Based On Cell Projection, https://www.sci.utah.edu/~jmk/papers/hardware-accelerated-volume-and.pdf, fetched 2026-10-27
