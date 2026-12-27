# ISMOS

Also called: Approximate Image-Space Multidirectional Occlusion Shading Model

## Overview
ISMOS is a unified image-space shading model for direct volume rendering that simulates various light sources, including hard shadows and ambient occlusion, while handling occlusion from both opaque and transparent media [S1]. It distinguishes itself from standard local illumination by providing depth cues through shadowing and from deep shadow maps by computing occlusion directly in image space using multidirectional sampling rather than projection [S1]. The method is decoupled from the primary ray-casting pass, allowing it to be applied as a post-processing or secondary pass to any rendering system [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Color buffer (RGB), Depth buffer (Z), Volume rendering parameters (light positions, transfer functions) [S1].
*   **Outputs:** Shaded color image with occlusion effects [S1].

**Data Structures:**
1.  **Color Buffer:** Stores RGB color data and an approximated opacity parameter $\beta$ [S1].
2.  **Depth Texture:**
    *   For rendering without transparency: 1 component (single channel) [S1].
    *   For transparent object occlusion or multiple layer rendering: 4 components (RGBA) [S1].
3.  **Light Sample Disk:** A conceptual disk of radius $r$ centered at $(R + 0.5, 0.5, 0.0)$ used to generate light directions [S1].

**Parameters:**
*   $\beta$: A parameter stored in the color buffer used to compute approximated opacity [S1]. Value not specified in sources.
*   $r$: Radius of the light sample disk [S1]. Value not specified in sources.
*   $R$: Offset added to the x-coordinate of the disk center [S1]. Value not specified in sources.
*   $\theta$: Rotation angle about the z-axis, $0 \le \theta \le 2\pi$ [S1].
*   $\phi$: Rotation angle about the y-axis, $0 \le \phi \le \pi$ [S1].

**Algorithm Steps:**

1.  **Render Base Volume:** Perform direct volume ray casting to generate the initial color and depth buffers, storing them in floating-point textures [S1].
2.  **Store Approximated Opacity:** Compute the approximated opacity value using parameter $\beta$ and store it within the color buffer, eliminating the need for a separate opacity buffer [S1].
3.  **Generate Light Directions:** To obtain actual light samples, rotate points on a disk of radius $r$ centered at $(R + 0.5, 0.5, 0.0)$ [S1]. First, rotate the sample by angle $\phi$ about the y-axis ($R_y(\phi)$) [S1]. Second, rotate the result by angle $\theta$ about the z-axis ($R_z(\theta)$) [S1].
4.  **Compute Rotation Matrix:** Apply the combined rotation matrix $M = R_z(\theta) R_y(\phi)$ to the base light direction vector [S1]. The matrix is defined as:
    $$
    M = \begin{pmatrix} \cos(\theta)\cos(\phi) & -\sin(\theta) & \cos(\theta)\sin(\phi) \\ \sin(\theta)\cos(\phi) & \cos(\theta) & \sin(\theta)\sin(\phi) \\ -\sin(\phi) & 0 & \cos(\phi) \end{pmatrix}
    $$
    [S1]
5.  **Calculate Occlusion:** Apply full occlusion for opaque media and partial occlusion for transparent media using the depth texture and approximated opacity [S1].
6.  **Composite Shading:** Blend the calculated occlusion shading (shadow and ambient occlusion effects) with the base color from the color buffer [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_ismos_shading(color_buffer, depth_buffer, light_params):
    """
    Computes ISMOS shading for a given viewport.
    Args:
        color_buffer: 2D array of shape (H, W, 4) containing RGB and approximated opacity beta.
        depth_buffer: 2D array of shape (H, W, 1) or (H, W, 4) depending on transparency.
        light_params: Dictionary containing 'r', 'R', 'theta', 'phi', and 'num_samples'.
    Returns:
        shaded_color: 2D array of shape (H, W, 3) with final shaded colors.
    """
    H = len(color_buffer)
    W = len(color_buffer[0])
    shaded_color = [[[0.0, 0.0, 0.0] for _ in range(W)] for _ in range(H)]

    theta = light_params['theta']
    phi = light_params['phi']
    r = light_params['r']
    R = light_params['R']
    num_samples = light_params.get('num_samples', 8)

    # Precompute rotation matrix components
    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(phi), math.sin(phi)

    # Combined rotation matrix M = Rz(theta) * Ry(phi)
    M = [[ct*cp, -st, ct*sp],
         [st*cp,  ct, st*sp],
         [-sp,    0,  cp]]

    # Generate base samples on the disk centered at (R + 0.5, 0.5, 0.0)
    disk_center = [R + 0.5, 0.5, 0.0]
    base_samples = []
    for i in range(num_samples):
        angle = 2.0 * math.pi * i / num_samples
        x = disk_center[0] + r * math.cos(angle)
        y = disk_center[1] + r * math.sin(angle)
        z = disk_center[2]
        base_samples.append([x, y, z])

    # Apply rotation to get light directions
    light_dirs = []
    for sample in base_samples:
        lx = M[0][0]*sample[0] + M[0][1]*sample[1] + M[0][2]*sample[2]
        ly = M[1][0]*sample[0] + M[1][1]*sample[1] + M[1][2]*sample[2]
        lz = M[2][0]*sample[0] + M[2][1]*sample[1] + M[2][2]*sample[2]
        light_dirs.append([lx, ly, lz])

    for y in range(H):
        for x in range(W):
            base_color = color_buffer[y][x][:3]
            beta = color_buffer[y][x][3]
            depth_data = depth_buffer[y][x]

            occlusion_factor = 1.0
            if len(depth_data) == 4:
                # [G] The source specifies using four depth components and beta for transparent occlusion.
                # The exact image-space depth comparison and blending formula is not provided in the sources.
                occlusion_factor = 1.0  # Safe fallback; exact partial occlusion logic omitted per source silence
            else:
                # [G] Standard image-space depth test against projected light positions for opaque media.
                # The exact threshold and comparison logic is not provided in the sources.
                occlusion_factor = 1.0  # Safe fallback; exact full occlusion logic omitted per source silence

            shaded_color[y][x] = [c * occlusion_factor for c in base_color]

    return shaded_color
```

**Edge Cases and Pitfalls:**
*   **Indirect Lighting:** The model does not support indirect lighting as it is not interpreted within the shading pass [S1]. Mitigation: Extend the model by adding more buffers to store precise transmittance for enclosed volumes with partially opaque objects [S1].
*   **Transparency Handling:** Requires a 4-component depth texture [S1]. Using a 1-component texture for transparent scenes will result in incorrect occlusion [S1].
*   **Opacity Approximation:** The use of $\beta$ is an approximation [S1]. It may not perfectly represent complex volumetric opacity distributions, potentially leading to artifacts in highly heterogeneous volumes [S1].

## Operating characteristics
*   **Performance Overhead:** The overhead is constant for a fixed viewport size [S1].
    *   Full occlusion with 1 light source: ~13.8 ms average overhead [S1].
    *   Full occlusion with 2 light sources: ~25.6 ms average overhead [S1].
    *   Difference between full and partial occlusion: ~11.4 ms [S1].
    *   Opacity approximation overhead: ~15.9 ms [S1].
*   **Scalability:** The number of light sources affects performance, but the difference is fairly small [S1].
*   **Measured Performance:** Tested on Xeon CPU 2.66 GHz and NVidia GeForce GTX 295 [S1]. Viewport 580 × 580 [S1]. FPS ranged from 5.1 to 23.3 depending on the method and dataset (Engine, Teddy bear, Head, Abdomen, Carp, Stag beetle) [S1].
*   **Strengths:**
    *   Provides shadow and ambient occlusion effects that supply additional depth cues compared to simple local illumination [S1].
    *   Hard shadows are almost identical to deep shadow maps but computed in image space [S1].
    *   Decoupled from the rendering pass, making it applicable to any rendering system [S1].
    *   No preprocessing required [S1].
    *   Transfer function and light position can be changed interactively [S1].
*   **Limitations:**
    *   Does not support indirect lighting [S1].
    *   Performance may not be as fast as highly optimized volume renderings, as the focus was on shading overhead rather than ray-casting optimization [S1].

## Background
ISMOS builds on [Shading and Occlusion Models](15337-shading-and-occlusion-models.md) and diverges in the shading step by incorporating image-space occlusion techniques [S1]. It was introduced by Y. J. and S. K. in a paper published in *Applied Sciences* in 2021 [S1]. The work presents a novel approximate image-space multidirectional occlusion shading model designed to enhance direct volume rendering with realistic shading effects [S1]. The model was developed to address the lack of depth cues in standard local illumination and to provide an alternative to deep shadow maps that is more integrated with volume data [S1].

## Sources
[S1] Approximate Image-Space Multidirectional Occlusion Shading Model for Direct Volume Rendering, https://doi.org/10.3390/app11125717, fetched 2026-10-26
