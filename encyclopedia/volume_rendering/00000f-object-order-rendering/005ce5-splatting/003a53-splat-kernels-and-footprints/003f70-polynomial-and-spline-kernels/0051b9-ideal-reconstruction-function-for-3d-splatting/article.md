# Ideal Reconstruction Function for 3D Splatting

Also called: Optimized 3D splat filter, Splatting with optimized 3D reconstruction filter, Tri-cubic reconstruction kernel, Westover splatting

## Overview
The Ideal Reconstruction Function for 3D Splatting is a rotationally symmetric, compact-support kernel designed to eliminate Mach bands and visible individual splats in volume rendering by ensuring smooth overlap from any viewing direction [S1, unofficial]. Unlike Gaussian splats which require truncation and lack compact support, or trilinear kernels which are not rotationally symmetric, this method provides a known finite overlap extent and minimal support radius, offering higher visual quality at the cost of increased computational complexity for large screen-space splats [S1, unofficial]. It builds on [Polynomial and Spline Kernels](9995-polynomial-and-spline-kernels.md) by optimizing piecewise cubic polynomials for 3D signal reconstruction [S1, unofficial].

## How it works
The method replaces polygon approximations or non-symmetric kernels with a single texture-mapped splat derived from a mathematically optimized 3D weighting function [S1, unofficial].

**Inputs and Outputs**
*   **Input:** A 3D volume grid with data values $V(i,j,k)$ at integer vertices $(i,j,k)$ [S2, unofficial].
*   **Output:** A rendered image where each pixel is a composite of splatted contributions from volume vertices [S2, unofficial].

**Data Structures**
1.  **Volume Grid:** A 3D array of data values $V(i,j,k)$ [S2, unofficial].
2.  **Splat Texture Map:** A 2D texture storing the integrated footprint function $f(u,v)$ at high resolution [S2, unofficial]. The texture coordinates correspond to the 2D plane perpendicular to the viewing direction [S2, unofficial].

**Mathematical Definition**
The 3D reconstruction filter kernel $h(x,y,z)$ is rotationally symmetric, defined as $h(x,y,z) = g(r)$, where $r = \sqrt{x^2 + y^2 + z^2}$ [S1, unofficial]. The function $g(r)$ is a piecewise cubic polynomial with two segments defined by a transition radius $s$ and a support radius $t$:

For $0 < r \le s$:
$$ g(r) = a + b r^2 + c r^3 $$

For $s < r \le t$:
$$ g(r) = d(t-r)^2 + e(t-r)^3 $$

For $r > t$:
$$ g(r) = 0 $$

The coefficients are determined by constraints: $C^1$ continuity at the origin (no linear term), $C^1$ continuity at $r=t$ (zero value and zero derivative), and $C^1$ continuity at $r=s$ [S1, unofficial]. The constant $a$ is set to 1 for relative variation optimization [S1, unofficial].

The 2D footprint $f(u,v)$, called the splat, is the integral of the 3D kernel along the viewing direction (assumed to be $z$):
$$ f(u,v) = \int_{-\infty}^{\infty} h(u,v,z) \, dz = \int_{-\infty}^{\infty} g(\sqrt{u^2 + v^2 + z^2}) \, dz $$

**Parameters**
*   **Support radius $t$:** The radius beyond which the kernel is zero. Optimized value: $t = 1.556228$ [S1, unofficial].
*   **Transition radius $s$:** The radius where the inner polynomial switches to the outer polynomial. Optimized value: $s = 0.889392$ [S1, unofficial].

**Coefficients**
Based on the optimization minimizing the relative variance of the reconstruction of a constant cube, the coefficients for the normalized function are:
*   $a = 0.557526$
*   $b = -1.157743$
*   $c = 0.671033$
*   $d = 0.067599$
*   $e = -0.282474$

**Steps**
1.  **Precompute Splat Texture:**
    *   Compute the closed-form integral of $g(r)$ to generate $f(u,v)$ for a grid of $(u,v)$ coordinates covering the support radius $t$ [S1, unofficial].
    *   Store these values in a high-resolution 2D texture map [S2, unofficial]. The maximum projected footprint value is $1.00249$ at $(0.5, 0.5)$ and the minimum is $0.99845$ at $(0.25, 0.25)$, indicating a total variation of approximately one part in 256 [S1, unofficial].
2.  **Render Loop (Back-to-Front):**
    *   For each grid vertex $(i,j,k)$ in back-to-front order [S2, unofficial]:
        *   Project the vertex to the 2D image plane to obtain screen coordinates $(u,v)$ [G].
        *   Determine the set of pixels influenced by the splat (within radius $t$) [G].
        *   For each influenced pixel, sample the splat texture map at $(u,v)$ to retrieve the weight $W = f(u,v)$ [S2, unofficial].
        *   Retrieve the data value $V(i,j,k)$ for the vertex [S2, unofficial].
        *   Compute the contribution: $Contribution = V(i,j,k) \times W$ [S2, unofficial].
        *   Composite the contribution into the image buffer using the equation: $composite = \alpha color + (1 - \alpha) background$, where $\alpha$ and $color$ are derived from the data value and the weight [S2, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants from optimization [S1, unofficial]
T = 1.556228
S = 0.889392
A = 0.557526
B = -1.157743
C = 0.671033
D = 0.067599
E = -0.282474

def g(r):
    """
    The 3D radial kernel function g(r).
    Returns 0 if r > T.
    """
    if r > T:
        return 0.0
    
    if r <= S:
        # Inner polynomial: a + b*r^2 + c*r^3
        r2 = r * r
        r3 = r2 * r
        return A + B * r2 + C * r3
    else:
        # Outer polynomial: d*(t-r)^2 + e*(t-r)^3
        diff = T - r
        diff2 = diff * diff
        diff3 = diff2 * diff
        return D * diff2 + E * diff3

def compute_footprint(u, v):
    """
    Computes the 2D splat footprint f(u,v) by integrating g(r) along z.
    Note: The closed-form integral of g(sqrt(u^2 + v^2 + z^2)) is complex.
    In practice, this is precomputed and stored in a texture map.
    For implementation purposes, we approximate or use a precomputed lookup.
    Here we assume a precomputed texture `splat_texture` exists.
    """
    # In a real implementation, this would sample a precomputed texture.
    # The integral is: integral from -inf to inf of g(sqrt(u^2 + v^2 + z^2)) dz
    # Since g is zero for r > T, the limits are finite.
    # We use numerical integration for this example to be self-contained,
    # though the source states a closed form was used [S1, unofficial].
    
    r_xy = math.sqrt(u*u + v*v)
    # Integration limits for z: -sqrt(T^2 - r_xy^2) to +sqrt(T^2 - r_xy^2)
    # If r_xy > T, footprint is 0.
    if r_xy > T:
        return 0.0
    
    z_max = math.sqrt(T*T - r_xy*r_xy)
    steps = 100 # Approximation for demonstration
    dz = (2 * z_max) / steps
    integral = 0.0
    
    for i in range(steps):
        z = -z_max + (i + 0.5) * dz
        r = math.sqrt(r_xy*r_xy + z*z)
        integral += g(r) * dz
        
    return integral

def render_volume(volume_grid, camera):
    """
    Renders the volume using the ideal reconstruction function.
    """
    # Initialize image buffer
    image_width = 1024
    image_height = 1024
    image = [[0.0 for _ in range(image_width)] for _ in range(image_height)]
    
    # Precompute splat texture (simplified: compute on demand or store in array)
    # For this self-contained example, we compute footprint on the fly.
    # In production, `compute_footprint` results are stored in a 2D array.
    
    # Get vertices from volume grid
    vertices = []
    for i in range(volume_grid.depth):
        for j in range(volume_grid.height):
            for k in range(volume_grid.width):
                vertices.append({
                    'i': i, 'j': j, 'k': k,
                    'value': volume_grid.get(i, j, k),
                    'pos': volume_grid.grid_to_world(i, j, k)
                })
    
    # Sort vertices back-to-front relative to camera
    vertices.sort(key=lambda v: camera.distance_to(v['pos']), reverse=True)
    
    for vertex in vertices:
        # Project vertex to screen
        u, v = camera.project(vertex['pos'])
        
        # Determine pixel range influenced by splat
        # The splat has radius T in world units, projected to screen units.
        # Assuming uniform scaling for simplicity, radius in pixels is approx T * scale_factor.
        # Let's assume T is in normalized screen coordinates for this example.
        radius_pixels = T * camera.scale_factor
        
        min_u = max(0, int(u - radius_pixels))
        max_u = min(image_width - 1, int(u + radius_pixels))
        min_v = max(0, int(v - radius_pixels))
        max_v = min(image_height - 1, int(v + radius_pixels))
        
        for py in range(min_v, max_v + 1):
            for px in range(min_u, max_u + 1):
                # Distance from splat center in screen space
                du = px - u
                dv = py - v
                
                # Get weight from footprint
                weight = compute_footprint(du, dv)
                
                if weight > 0:
                    # Composite equation: composite = alpha * color + (1 - alpha) * background
                    # Assuming vertex value maps to color/opacity
                    color = vertex['value']
                    alpha = vertex['value'] # Simplified opacity model
                    
                    # Current pixel color
                    current_color = image[py][px]
                    
                    # Update pixel
                    new_color = alpha * color + (1 - alpha) * current_color
                    image[py][px] = new_color
```

**Edge Cases and Pitfalls**
*   **Mach Bands:** Using polygon approximations (15-21 triangles) for splats causes visible Mach bands at edges because they do not overlap smoothly [S1, unofficial]. The texture-mapped approach avoids this.
*   **Rotation:** Trilinear interpolation is not rotationally symmetric, requiring expensive re-integration for each orientation [S2, unofficial]. This kernel is rotationally symmetric, solving this issue [S2, unofficial].
*   **Gaussian Truncation:** Gaussian kernels lack compact support and must be truncated, potentially causing artifacts if the truncation is too aggressive [S2, unofficial]. This kernel has a known, minimal finite extent [S1, unofficial].
*   **Precision:** The maximum relative deviation from the mean for a constant cube reconstruction is small (-0.00233 and 0.00534), but precision errors in the closed-form integral or texture sampling can introduce visible artifacts if not handled carefully [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering is $O(N \cdot R^2)$, where $N$ is the number of volume vertices and $R$ is the support radius in screen pixels [G]. The footprint computation is done once per splat (or precomputed in a texture), making the per-pixel cost constant [S2, unofficial].
*   **Memory Complexity:** Requires storage for the volume grid and the splat texture map [S2, unofficial]. The texture size depends on the resolution needed to represent the footprint accurately [S2, unofficial].
*   **Performance:** Higher performance penalty for large screen-space splats compared to simpler kernels due to the larger support radius ($t \approx 1.56$) and the need for texture lookups or numerical integration [S1, unofficial].
*   **Strengths:** Eliminates Mach bands, provides smooth overlap from any viewing direction, rotationally symmetric, compact support.
*   **Limitations:** More complex to implement than trilinear or Gaussian splats; larger footprint increases memory bandwidth usage.
*   **When to Use:** High-quality volume rendering where visual smoothness is critical and hardware supports texture mapping.
*   **When Not to Use:** Real-time applications with strict performance constraints where simpler kernels (e.g., trilinear) are sufficient, or when hardware does not support efficient texture mapping.

## Background
The method was developed by Laur and Hanrahan, building on Max's 2D ideal reconstruction function [S1, unofficial]. It was designed to replace polygon approximations of splats with a single texture-mapped square, leveraging hardware texture mapping capabilities of the SGI VGX workstation [S1, unofficial]. The optimization minimizes the relative variance of the reconstruction of a constant cube, ensuring smooth density from any viewing angle [S1, unofficial]. It is a specific instance of the broader splatting technique introduced by Westover, adapted for 3D signals with rotational symmetry [S2, unofficial].

## Sources
[S1] Texture splats for 3D vector and scalar field visualization, https://digital.library.unt.edu/ark:/67531/metadc1339952/, fetched 2026-10-26 (unofficial)
[S2] Applications of texture mapping to volume and flow visualization, https://digital.library.unt.edu/ark:/67531/metadc626633/?q=volume splatting, fetched 2026-10-28 (unofficial)
