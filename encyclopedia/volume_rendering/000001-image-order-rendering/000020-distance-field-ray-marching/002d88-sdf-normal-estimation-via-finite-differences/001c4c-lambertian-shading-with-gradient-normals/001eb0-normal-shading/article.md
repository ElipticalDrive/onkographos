# Normal Shading

Also called: Abs Normal Coloring, Absolute Normal Visualization, Clamped Normal Visualization, Normal Check, Normal Direction Tint, Normal Visualization, Normal Visualization for Debugging, Normal Visualization via Albedo Multiplication

## Overview
Normal Shading is a debugging and visualization technique that maps surface normal vectors directly to RGB color values to verify the correctness of computed normals [S4, unofficial]. It solves the problem of inspecting surface orientation in ray-traced or ray-marched scenes by providing a direct, color-coded representation of the geometry's shading normals [S4, unofficial]. The technique visualizes first-order gradient components rather than second-order curvature or view-dependent cyclic frames [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Surface normal vector $\mathbf{n}$ (typically normalized, range $[-1, 1]$ per component) [G].
- Input (Optional): Texture albedo $\mathbf{c}_{albedo}$ (RGB) [S3, unofficial].
- Output: Visualization color $\mathbf{c}_{vis}$ (RGB, range $[0, 1]$) [S2, unofficial].

**Data Structures:**
- $\mathbf{n}$: A 3D vector $(n_x, n_y, n_z)$ [G].
- $\mathbf{c}_{albedo}$: A 3D vector $(r, g, b)$ [G].

**Steps:**
1. Compute the absolute value of each component of the surface normal $\mathbf{n}$ [S2, unofficial].
2. Clamp the resulting components to the range $[0, 1]$ [S2, unofficial].
3. (Optional) Multiply the clamped normal components by the sampled texture albedo [S3, unofficial].

**Formulas:**
The core visualization formula maps the normal vector $\mathbf{n}$ to a color $\mathbf{N}_{vis}$:
$$
\mathbf{N}_{vis} = \max(0, \min(1, |\mathbf{n}|))
$$
where $|\mathbf{n}|$ denotes the component-wise absolute value: $|\mathbf{n}| = (|n_x|, |n_y|, |n_z|)$ [S2, unofficial].

If albedo multiplication is used, the final color $\mathbf{c}_{final}$ is:
$$
\mathbf{c}_{final} = \mathbf{N}_{vis} \odot \mathbf{c}_{albedo}
$$
where $\odot$ denotes element-wise multiplication [S3, unofficial].

**Parameters:**
- Clamping bounds: $[0, 1]$ [S2, unofficial].
- Albedo sampling: Standard UV mapping [G].

**Edge Cases and Pitfalls:**
- **Degenerate Input:** If the normal is zero, the output is black [S2, unofficial].
- **Precision and Boundaries:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import Tuple

def normal_shading(normal: Tuple[float, float, float], albedo: Tuple[float, float, float] = None) -> Tuple[float, float, float]:
    """
    Visualizes surface normals by taking the absolute value of each component
    and clamping to [0, 1]. Optionally multiplies by albedo.
    
    Args:
        normal: The surface normal vector (expected in [-1, 1] range).
        albedo: Optional texture color vector.
        
    Returns:
        The visualization color vector in [0, 1] range.
    """
    # Step 1 & 2: Absolute value and clamping to [0, 1]
    # Formula: N_vis = max(0, min(1, |n|))
    abs_normal = (
        max(0.0, min(1.0, abs(normal[0]))),
        max(0.0, min(1.0, abs(normal[1]))),
        max(0.0, min(1.0, abs(normal[2])))
    )
    
    # Step 3: Optional albedo multiplication
    if albedo is not None:
        return (
            abs_normal[0] * albedo[0],
            abs_normal[1] * albedo[1],
            abs_normal[2] * albedo[2]
        )
    return abs_normal
```

## Subtopics

### [Laplacian Shading](1832-laplacian-shading.md)
Laplacian Shading visualizes the surface Laplacian of a Signed Distance Field (SDF) by normalizing it to $[-1, 1]$, flipping the sign, mapping to $[0, 1]$, and applying gamma correction. It differs from Normal Shading, which visualizes first-order gradient components, by operating on the second-order derivative.

### [Spin Shader](1959-spin-shader.md)
The Spin Shader visualizes surface geometry by mapping surface normals and camera orientation to a cyclic color field, mimicking spin-1/2 behavior where a 360-degree rotation reverses the texture orientation.

### [Normal Integrator](4451-normal-integrator.md)
The Normal Integrator is a visualization technique that renders surface normals as RGB colors by mapping normal vector components from the range $[-1, 1]$ to $[0, 1]$ (or $[0, 255]$ for 8-bit storage). It solves the problem of debugging and inspecting surface orientation in ray-traced scenes by providing a direct, color-coded representation of the geometry's shading normals. Unlike Laplacian Shading which visualizes curvature, or Spin Shader which visualizes orientation relative to a view-dependent frame, the Normal Integrator outputs the absolute surface normal adjusted to face the camera.

### [Normals Shader](7710-normals-shader.md)
The Normals Shader visualizes surface normals by linearly mapping vector components from the $[-1, 1]$ range to the displayable $[0, 1]$ range. It outputs the normal direction as an emission color to allow developers to verify normal orientation and smoothness.

### Tangent Space Visualization
Tangent Space Visualization projects the surface normal onto the sensor plane to visualize tangent space orientation [S2, unofficial].
1. Let $e_\alpha$ and $e_\beta$ be an orthonormal basis for the sensor plane, and $v_p$ be the unit vector from pixel $p$ to the focal point [S2, unofficial].
2. Project the surface normal $N_p$ onto the sensor plane: $T_p = N_p - (N_p \cdot v_p)v_p$ [S2, unofficial].
3. Express $T_p$ in the basis $e_\alpha, e_\beta$ as $T_p = \alpha e_\alpha + \beta e_\beta$ [S2, unofficial].
4. The result is a vector $(\alpha, \beta)$ where $\alpha^2 + \beta^2 \leq 1$ [S2, unofficial].
5. Treat $(\alpha, \beta)$ as a complex number $\alpha + i\beta$ and apply domain coloring techniques to visualize the result [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per pixel/fragment. The operations are simple arithmetic (absolute value, clamp, multiply) [G].
- **Memory Complexity:** $O(1)$ auxiliary memory. No large buffers are required beyond the normal vector itself [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales linearly with resolution. Performance is limited by fill rate if used as a full-screen pass, but the computation per pixel is negligible [G].
- **Strengths:** Extremely fast; provides immediate visual feedback on normal continuity and orientation; easy to implement in any shading language [G].
- **Limitations:** Only shows orientation, not curvature or higher-order properties; does not account for lighting or material properties unless combined with albedo [S3, unofficial]; absolute value mapping loses sign information (front/back face distinction is lost) [S2, unofficial].
- **When to use:** Debugging normal generation, verifying smooth shading, checking for normal artifacts in ray marching [S2, S4, unofficial].
- **When not to use:** Final rendering unless stylized effects are intended; debugging curvature requires Laplacian Shading instead; debugging view-dependent orientation requires Spin Shader instead [G].

## Background
Normal Shading is a standard debugging technique in computer graphics, particularly in ray tracing and ray marching contexts [S4, unofficial]. It is used to verify the correctness of computed normals by mapping them directly to color values [S4, unofficial]. The specific implementation of clamping absolute values to $[0, 1]$ is a common convention for visualizing vector components in RGB space [S2, unofficial].

## Sources
[S1] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S2] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S3] paolorussian/proceduralplanet, https://github.com/paolorussian/proceduralplanet, fetched 2026-10-26 (unofficial)
[S4] How to avoid curvature artifact in raytracer?, https://computergraphics.stackexchange.com/questions/11072/how-to-avoid-curvature-artifact-in-raytracer, fetched 2026-10-27 (unofficial)
