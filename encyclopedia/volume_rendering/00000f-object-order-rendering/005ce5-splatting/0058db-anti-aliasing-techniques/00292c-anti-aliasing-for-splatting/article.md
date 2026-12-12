# Anti-Aliasing for Splatting

Also called: Anti-Aliased Splatting, Anti-Aliasing Technique for Splatting, Perspective Anti-Aliased Splatting

## Overview
Anti-Aliasing for Splatting is a splatting-based method designed to prevent sample-rate aliasing artifacts (pre-aliasing) that arise during the resampling phase of volume rendering when the integration grid sampling frequency is insufficient [S2, unofficial]. It specifically addresses the issue where the distance between adjacent rays exceeds one voxel, causing the integration grid to contain aliased signals if the volume raster is not properly filtered [S2, unofficial]. Unlike standard splatting, which uses a fixed reconstruction kernel size in eye space, this method scales the splat size proportional to the viewing frustum and attenuates splat energy for distances beyond a critical threshold, thereby maintaining constant energy per unit area on the view plane while satisfying the Nyquist condition [S2, unofficial]. Builds on [Splatting](23-splatting.md) [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volume raster data (voxels), camera parameters (eye position, view plane distance $D$, pixel extent $p_{\text{pixel}}$), volume raster grid spacing $s$, and the critical distance $k$ [S2, unofficial].
*   **Outputs:** A rendered image on the integration grid (screen) with anti-aliased splats [S2, unofficial].

**Data Structures:**
*   **Volume Raster:** A 3D grid of voxels with spacing $s$ [S1, S2, unofficial].
*   **Splat Kernel:** A pre-computed texture (e.g., $256 \times 256$ table) representing the optimal cubic spline kernel [S2, unofficial].
*   **Splat Polygon:** A 2D polygon in world space centered at the voxel position, rotated to be perpendicular to the eye-to-voxel ray [S2, unofficial].

**Parameters:**
*   $s$: Volume raster grid spacing [S1, S2, unofficial].
*   $p_{\text{rate}}$: Volume raster sampling rate, defined as $p_{\text{rate}} = 1/s$ [S1, S2, unofficial].
*   $D$: Distance from the eye point to the screen (view plane) [S2, unofficial].
*   $v$: Sample spacing of the volume raster (often equivalent to $s$) [S2, unofficial].
*   $p_{\text{pixel}}$: Extent of a pixel [S2, unofficial].
*   $k$: Critical distance along the $z_e$ axis where the sampling rates of the volume raster and the integration grid are equal [S1, S2, unofficial].
*   $\phi(d)$: Sampling frequency of the integration grid at distance $d$ [S1, S2, unofficial].
*   $\omega$: Bandlimit frequency of the volume raster [S1, S2, unofficial].
*   $\omega(d)$: Reduced highest frequency in the volume raster after low-pass filtering at distance $d$ [S2, unofficial].

**Formulas:**
1.  **Nyquist Condition for Volume Raster:** To ensure no aliasing exists in the volume raster itself, the sampling rate must satisfy:
    $$p_{\text{rate}} > 2\omega \quad (1)$$
    [S1, S2, unofficial]

2.  **Nyquist Condition for Resampling:** To avoid sample-rate aliasing when resampling onto the integration grid, the following must hold:
    $$\phi(d) > 2\omega(d) \quad (2)$$
    [S2, unofficial]

3.  **Critical Distance ($k$):** The distance where the volume raster sampling rate $p_{\text{rate}}$ equals the integration grid sampling frequency $\phi(k)$:
    $$k = \frac{v}{p_{\text{pixel}}} \cdot D \quad (3)$$
    [S2, unofficial]
    *Note: The source text uses $p$ for both the sampling rate ($1/s$) and the pixel extent in Equation 3. The formula explicitly treats $p$ as pixel extent here [S2, unofficial].*

4.  **Splat Radius Scaling:** For a splat at distance $d > k$, the radius $r_2$ is scaled relative to the radius $r_1$ at distance $k$:
    $$r_2 = r_1 \cdot \frac{d}{k} \quad (4)$$
    [S2, unofficial]

5.  **Energy Attenuation:** The energy measure $u_2$ of a splat at distance $d > k$ is attenuated relative to $u_1$ at distance $k$ to maintain constant energy per unit area:
    $$u_2 = u_1 \cdot \left(\frac{k}{d}\right)^2 \quad (8)$$
    [S2, unofficial]
    *Implementation Note: This is typically applied by attenuating the alpha channel of the splat polygon [S2, unofficial].*

6.  **Integration Grid Sampling Frequency:** For perspective projection, the sampling frequency at distance $d$ is:
    $$\phi(d) = \frac{p_{\text{rate}} \cdot D}{d} \quad (11)$$
    [S2, unofficial]

**Numbered Steps:**
1.  Determine the critical distance $k$ using Equation 3 [S2, unofficial].
2.  For each splat (voxel), calculate its distance $d$ from the eye point [S2, unofficial].
3.  If $d < k$ (Region 1): Render using standard splatting [S2, unofficial]. The splat size decreases with distance in perspective space [S2, unofficial]. No filtering is required if Equation 1 holds, as $\phi(d) > 2\omega$ [S1, S2, unofficial].
4.  If $d \ge k$ (Region 2): Scale the splat radius $r$ by a factor of $(d/k)$ relative to its size at $k$ [S2, unofficial]. Attenuate the splat's energy (e.g., alpha channel) by a factor of $(k/d)^2$ [S2, unofficial]. This scaling narrows the frequency components by $k/d$, satisfying Equation 2 [S2, unofficial].
5.  Composite the splat into the view plane [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_splat_with_antialiasing(voxel_pos, voxel_energy, eye_pos, view_plane_dist, pixel_extent, raster_spacing, kernel_scale):
    """
    Renders a single splat with anti-aliasing if it is beyond the critical distance k.
    """
    # Calculate distance from eye to voxel
    dx = voxel_pos[0] - eye_pos[0]
    dy = voxel_pos[1] - eye_pos[1]
    dz = voxel_pos[2] - eye_pos[2]
    d = (dx*dx + dy*dy + dz*dz)**0.5
    
    # Calculate critical distance k using Equation 3
    k = (raster_spacing / pixel_extent) * view_plane_dist
    
    # Calculate standard projected radius for perspective space
    standard_radius = kernel_scale * pixel_extent * (d / view_plane_dist)
    
    if d < k:
        # Region 1: Standard splatting
        radius = standard_radius
        alpha = voxel_energy
    else:
        # Region 2: Anti-aliased splatting
        radius = standard_radius * (d / k)
        alpha = voxel_energy * (k / d) ** 2
        
    # Source [S2, unofficial] specifies drawing a polygon in world space centered at the voxel position,
    # rotated so it is perpendicular to the ray passing from the eye point through the voxel position.
    # [G] Standard graphics routine to generate a quad or circle mesh around a center point with a given normal.
    # polygon_vertices = generate_polygon_around_center(voxel_pos, radius, (dx/d, dy/d, dz/d))
    
    # Apply pre-computed kernel texture (e.g., 256x256 optimal cubic spline)
    polygon_texture = kernel_texture
    
    # Apply alpha attenuation
    polygon_alpha = alpha
    
    # Return parameters for hardware rasterizer
    return {
        'center': voxel_pos,
        'normal': (dx/d, dy/d, dz/d),
        'radius': radius,
        'texture': polygon_texture,
        'alpha': polygon_alpha
    }
```

**Edge Cases and Pitfalls:**
*   **Off-Axis Error:** The calculation of splat size using similar triangles (Equation 4) underestimates the required low-pass filtering for splats not on the $+z_e$ axis [S2, unofficial]. At the view cone boundary ($\alpha = 30^\circ$), the kernel is approximately 1.15 times larger than strictly necessary [S2, unofficial]. However, this results in *more* filtering than required, satisfying the Nyquist condition and avoiding aliasing [S2, unofficial].
*   **Variable Collision:** The source uses $p$ for both volume raster sampling rate ($1/s$) and pixel extent in Equation 3. The formula $k = (v/p) \cdot D$ explicitly treats $p$ as pixel extent [S2, unofficial].
*   **Orthographic Projection:** For orthographic projection, $\phi(d)$ is constant, and the method simplifies, but the primary focus is perspective [S1, S2, unofficial].

## Subtopics

### Magnification-based Anti-Aliasing
A variant used in holographic wave field rendering where anti-aliasing is achieved by magnifying the wave field by a factor of two in both dimensions and applying a fill factor of 0.93 [S3]. This method is distinct from the geometric splat scaling described in the main method, focusing on spectral remapping and grid interpolation [S3].

## Operating characteristics
*   **Time Complexity:** The method adds minimal computational overhead per splat, primarily involving a distance check and simple arithmetic scaling (multiplication/division) [S2, unofficial]. The use of hardware-accelerated polygon rendering and texture mapping keeps the cost low [S2, unofficial].
*   **Memory Complexity:** Requires storage for the volume raster and a pre-computed splat kernel texture (e.g., $256 \times 256$) [S2, unofficial].
*   **Measured Performance:**
    *   A $498 \times 398 \times 1$ volume (198K splats) rendered into a $270 \times 157$ image showed strong aliasing in standard splatting, which was smoothed out by the anti-aliased method [S2, unofficial].
    *   A $512 \times 512 \times 103$ terrain volume (386K splats) rendered into a $270 \times 175$ image showed flickering and strobing in standard splatting, which were eliminated [S2, unofficial].
    *   A $420 \times 468 \times 62$ microtubule volume (103K splats) rendered into a $270 \times 270$ image showed jagged artifacts that shimmer when animated, which were smoothed out [S2, unofficial].
*   **Strengths:** Effectively eliminates pre-aliasing and post-aliasing artifacts for splats beyond distance $k$ [S2, unofficial]. Maintains constant energy per unit area, preserving visual consistency [S2, unofficial]. Compatible with existing hardware splatting implementations [S2, unofficial].
*   **Limitations:** Introduces increased blur for splats beyond $k$ due to the larger kernel size [S2, unofficial]. Does not address temporal aliasing effects (flickering due to motion) directly, though it reduces spatial flickering caused by static aliasing [S2, unofficial]. The method assumes the volume raster is bandlimited (Equation 1) [S1, S2, unofficial].
*   **When to Use:** Use when rendering high-resolution volumes with perspective projection where splats become smaller than the integration grid sampling rate (i.e., $d > k$) [S2, unofficial].
*   **When Not to Use:** Avoid if the volume raster is not bandlimited, as aliasing will persist regardless of the splat scaling [S1, S2, unofficial]. Also less critical for orthographic projections or when the entire volume lies within Region 1 ($d < k$) [S1, S2, unofficial].

## Background
The method was introduced in the paper "An Anti-Aliasing Technique for Splatting" by Westover, presented at IEEE Visualization 1997, where it was awarded Best Paper [S2, unofficial]. It addresses a fundamental limitation of splatting algorithms, which perform reconstruction in perspective space and lack the equivalent mechanism of ray-casting algorithms (which use reconstruction kernels that grow as rays diverge in eye space) to avoid aliasing [S1, S2, unofficial]. The technique was developed to solve the problem of sample-rate aliasing artifacts arising from the resampling phase when the integration grid sampling frequency is insufficient [S1, S2, unofficial].

## Sources
[S1] DTIC ADA363073: Perspective Splatting, https://archive.org/details/DTIC_ADA363073, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA606342: An Anti-Aliasing Technique for Splatting, https://archive.org/details/DTIC_ADA606342, fetched 2026-10-26 (unofficial)
[S3] Mesh-represented and learning-empowered hologram synthesis for full 3D holographic displays, https://www.nature.com/articles/s41467-026-74557-0, fetched 2026-10-30
