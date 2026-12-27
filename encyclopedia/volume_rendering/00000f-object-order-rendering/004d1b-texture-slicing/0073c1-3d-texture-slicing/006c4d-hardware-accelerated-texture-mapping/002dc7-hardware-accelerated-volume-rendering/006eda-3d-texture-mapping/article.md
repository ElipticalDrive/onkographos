# 3D Texture Mapping

Also called: Volume Texturing, Hardware 3D texture mapping, Hardware-Accelerated Texture Mapping (3D), Texture-mapped volume rendering (3D), Direct Volume Rendering with 3D Texture Mapping, Volume Rendering with Shading via Three-Dimensional Texture Maps

## Overview
3D Texture Mapping is a hardware-accelerated direct volume rendering technique that stores volumetric data as a single 3D texture object and renders it by intersecting the volume with a series of planar polygons parallel to the image plane [S1][S3, unofficial]. It solves the problem of interactive visualization by offloading the computationally intensive interpolation and per-pixel blending to the graphics hardware, allowing for real-time frame rates on commodity or high-end graphics workstations [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset of dimensions $(n_x, n_y, n_z)$ with voxel spacing $(\Delta x, \Delta y, \Delta z)$, and a viewing transformation defined by a rotation matrix $R$ [S6, unofficial].
*   **Output:** A 2D image where each pixel contains the accumulated color and opacity of the volume along the corresponding ray [G].

**Data Structures:**
1.  **3D Texture Object:** Stored in GPU memory. The resolution $(N_x, N_y, N_z)$ consists of powers of two that are at least as large as the data dimensions $(n_x, n_y, n_z)$ [S6, unofficial]. The texture stores volume data, including opacity [S4, unofficial].
2.  **Slicing Planes:** A stack of planar polygons (squares in screen-space) parallel to the image plane, spaced to cover the volume [S3, unofficial][S6, unofficial].

**Numbered Steps:**

1.  **Texture Construction:** Build a 3D texture including opacity from the input volume data [S4, unofficial]. The transfer function is applied during this process to determine the color and opacity of each texel [S5, unofficial]. The texture map resolution $(N_x, N_y, N_z)$ must be powers of two [S6, unofficial].
2.  **Bounding Cube Definition:** Define a bounding cube centered on the origin that is large enough to contain any rotation of the volume [S6, unofficial]. The side length $d$ is calculated as:
    $$ d = (L_x^2 + L_y^2 + L_z^2)^{1/2} $$
    where the scaled dimensions are $L_x = N_x \Delta x$, $L_y = N_y \Delta y$, $L_z = N_z \Delta z$ [S6, unofficial]. The corners of the bounding cube are $(\pm d, \pm d, \pm d)$ [S6, unofficial].
3.  **Texture Coordinate Mapping (Original Orientation):** For the initial orientation, map world space coordinates $(x, y, z)$ to texture coordinates $(s, t, r)$ using the following functions to ensure the volume corners map correctly to the texture space [S6, unofficial]:
    $$ s = \frac{x + \frac{1}{2}n_x\Delta x}{N_x\Delta x}, \quad t = \frac{y + \frac{1}{2}n_y\Delta y}{N_y\Delta y}, \quad r = \frac{z + \frac{1}{2}n_z\Delta z}{N_z\Delta z} $$
    This can be represented as a combination of scales and translation: $(s, t, r) = (x, y, z) D^{-1} S T$, where $D$ is a uniform scale by $d$, $S$ is a non-uniform scale by $(d/L_x, d/L_y, d/L_z)$, and $T$ is a translation [S6, unofficial].
4.  **Viewing Transformation (Arbitrary Angles):** To render from an arbitrary viewing angle, keep the bounding cube stationary in screen space and rotate the texture-space coordinates of the squares' corners using the inverse rotation matrix $R^{-1}$ [S6, unofficial]. The transformation is:
    $$ (s, t, r) = (x, y, z) R^{-1} D^{-1} S T $$
    **Pitfall:** Non-uniform scaling $S$ does not commute with rotation. The correct order of operations on texture coordinates is rotation, then scaling, to avoid shearing distortion [S6, unofficial].
5.  **Polygon Generation:** Specify a set of slicing planes parallel to the screen [S3, unofficial]. These planes are represented as squares in screen-space [S6, unofficial]. The texture coordinates for the corners of these squares are found by interpolating the transformed bounding cube corners in $z$; only the $r$ coordinates are affected [S6, unofficial].
6.  **Rasterization and Sampling:** Each slice is textured with the 3D texture [S5, unofficial]. The GPU hardware performs trilinear interpolation of the 3D texture to retrieve color and opacity at arbitrary positions along the ray [S1]. This avoids the computational cost of software-based interpolation [G].
7.  **Compositing:** Composite the interpolated textures in depth order (back-to-front) [S3, unofficial][S4, unofficial]. The core rendering loop uses front-to-back alpha compositing to accumulate color and opacity [G]. For each sample $i$ along the ray:
    $$ C_{out} = C_{in} + (1 - \alpha_{in}) \cdot \alpha_i \cdot C_i $$
    $$ \alpha_{out} = \alpha_{in} + (1 - \alpha_{in}) \cdot \alpha_i $$
    where $C_{in}, \alpha_{in}$ are the accumulated values from previous samples, and $C_i, \alpha_i$ are the color and opacity of the current sample [G].
8.  **Early Ray Termination:** To optimize performance, the marching loop terminates when the accumulated opacity $\alpha_{out}$ exceeds a threshold (e.g., 0.95 or 1.0) or when the ray exits the volume bounds [G].

**Parameters:**
*   **Texture Resolution:** $(N_x, N_y, N_z)$, powers of two [S6, unofficial].
*   **Interpolation Scheme:** Trilinear interpolation [S1].
*   **Data Resolution:** Typically 256x256 matrix with 30–50 slices; voxel size 1.17 × 1.17 × 1.17 mm³ [S1].
*   **Transfer Function:** Interactive adjustment based on pre-defined lookup tables for color and opacity values [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_3d_texture_volume(volume_data, transfer_function, view_rotation_matrix):
    """
    Renders a volume using 3D texture mapping.
    
    Args:
        volume_data: 3D list of shape (n_x, n_y, n_z) containing scalar values.
        transfer_function: Function mapping scalar value to (color_float, opacity_float).
        view_rotation_matrix: 3x3 list of lists representing the rotation matrix R.
        
    Returns:
        image: 2D list of shape (height, width, 4) containing RGBA values.
    """
    n_x, n_y, n_z = len(volume_data), len(volume_data[0]), len(volume_data[0][0])
    
    # 1. Determine texture dimensions (powers of two)
    def next_power_of_two(n):
        p = 1
        while p < n:
            p *= 2
        return p
    N_x, N_y, N_z = next_power_of_two(n_x), next_power_of_two(n_y), next_power_of_two(n_z)
    
    # 2. Build 3D texture
    # texture_3d[z][y][x] stores [r, g, b, a]
    texture_3d = [[[[0.0]*4 for _ in range(N_x)] for _ in range(N_y)] for _ in range(N_z)]
    dx, dy, dz = 1.0, 1.0, 1.0
    for x in range(n_x):
        for y in range(n_y):
            for z in range(n_z):
                val = volume_data[x][y][z]
                color, opacity = transfer_function(val)
                # Map to texture coordinates using Eq 1
                tx = int((x + 0.5 * n_x * dx) / (N_x * dx) * N_x)
                ty = int((y + 0.5 * n_y * dy) / (N_y * dy) * N_y)
                tz = int((z + 0.5 * n_z * dz) / (N_z * dz) * N_z)
                # Clamp to texture bounds
                tx = max(0, min(N_x - 1, tx))
                ty = max(0, min(N_y - 1, ty))
                tz = max(0, min(N_z - 1, tz))
                texture_3d[tz][ty][tx] = [color, color, color, opacity]
                
    # 3. Define bounding cube side length
    L_x = N_x * dx
    L_y = N_y * dy
    L_z = N_z * dz
    d = (L_x**2 + L_y**2 + L_z**2)**0.5
    
    # 4. Setup rendering
    height, width = 512, 512
    image = [[[0.0]*4 for _ in range(width)] for _ in range(height)]
    num_slices = N_z
    slice_spacing = d / num_slices
    
    # 5. Render each pixel
    for y in range(height):
        for x in range(width):
            # Ray origin and direction in world space (simplified orthographic projection)
            ray_origin = [0.0, 0.0, -d]
            ray_direction = [x - width/2, y - height/2, d]
            mag = (ray_direction[0]**2 + ray_direction[1]**2 + ray_direction[2]**2)**0.5
            ray_direction = [v/mag for v in ray_direction]
            
            # Accumulators
            acc_color = [0.0, 0.0, 0.0]
            acc_opacity = 0.0
            
            # March along ray
            t = 0.0
            step_size = d / N_z
            while t < d and acc_opacity < 0.95:
                # Current position in world space
                pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
                
                # Transform position to texture coordinates
                # Apply rotation, then uniform scale, non-uniform scale, and translation (Eq 3)
                s, t_coord, r = transform_to_texture_coords(pos, d, L_x, L_y, L_z, N_x, N_y, N_z, view_rotation_matrix)
                
                # Sample 3D texture (trilinear interpolation)
                color, opacity = sample_3d_texture(texture_3d, s, t_coord, r, N_x, N_y, N_z)
                
                # Front-to-back compositing
                if opacity > 0:
                    for i in range(3):
                        acc_color[i] += (1.0 - acc_opacity) * opacity * color[i]
                    acc_opacity += (1.0 - acc_opacity) * opacity
                
                t += step_size
            
            image[y][x] = acc_color + [acc_opacity]
            
    return image

def transform_to_texture_coords(pos, d, L_x, L_y, L_z, N_x, N_y, N_z, R_inv):
    # Apply inverse rotation matrix R^-1 to position
    x, y, z = pos
    rx = R_inv[0][0]*x + R_inv[0][1]*y + R_inv[0][2]*z
    ry = R_inv[1][0]*x + R_inv[1][1]*y + R_inv[1][2]*z
    rz = R_inv[2][0]*x + R_inv[2][1]*y + R_inv[2][2]*z
    
    dx, dy, dz = 1.0, 1.0, 1.0
    # Apply uniform scale D^-1, non-uniform scale S, and translation T (Eq 1 & 2)
    s = (rx + 0.5 * N_x * dx) / (N_x * dx)
    t = (ry + 0.5 * N_y * dy) / (N_y * dy)
    r = (rz + 0.5 * N_z * dz) / (N_z * dz)
    return s, t, r

def sample_3d_texture(texture, s, t, r, N_x, N_y, N_z):
    # Trilinear interpolation
    ix = int(s * N_x)
    iy = int(t * N_y)
    iz = int(r * N_z)
    fx = s * N_x - ix
    fy = t * N_y - iy
    fz = r * N_z - iz
    
    ix = max(0, min(N_x - 1, ix))
    iy = max(0, min(N_y - 1, iy))
    iz = max(0, min(N_z - 1, iz))
    
    def lerp(a, b, f): return a + f * (b - a)
    
    c000 = texture[iz][iy][ix]
    c100 = texture[iz][iy][min(ix+1, N_x-1)]
    c010 = texture[iz][min(iy+1, N_y-1)][ix]
    c110 = texture[iz][min(iy+1, N_y-1)][min(ix+1, N_x-1)]
    c001 = texture[min(iz+1, N_z-1)][iy][ix]
    c101 = texture[min(iz+1, N_z-1)][iy][min(ix+1, N_x-1)]
    c011 = texture[min(iz+1, N_z-1)][min(iy+1, N_y-1)][ix]
    c111 = texture[min(iz+1, N_z-1)][min(iy+1, N_y-1)][min(ix+1, N_x-1)]
    
    color = [lerp(lerp(lerp(c000[i], c100[i], fx), lerp(c010[i], c110[i], fx), fy),
                  lerp(lerp(c001[i], c101[i], fx), lerp(c011[i], c111[i], fx), fy), fz) for i in range(3)]
    opacity = lerp(lerp(lerp(c000[3], c100[3], fx), lerp(c010[3], c110[3], fx), fy),
                   lerp(lerp(c001[3], c101[3], fx), lerp(c011[3], c111[3], fx), fy), fz)
    return color, opacity
```

## Subtopics

### [Volume Rendering with 3D Textures](2799-volume-rendering-with-3d-textures.md)
Volume Rendering with 3D Textures is a hardware-accelerated direct volume rendering technique that stores volumetric data as a single 3D texture object and renders it by intersecting the volume with a series of planar polygons parallel to the image plane. It solves the problem of interactive visualization by offloading the computationally intensive trilinear interpolation and per-pixel blending to the graphics hardware, allowing for real-time frame rates on commodity or high-end graphics workstations. Unlike [Shear-Warp](shear-warp.md), which performs classification before resampling and requires a final warp step, the 3D Texture method performs trilinear interpolation followed by classification and requires no final warp, resulting in higher image quality and consistent performance for perspective projections. It differs from [3D Pixel Texture Classification](6055-3d-pixel-texture-classification.md) by using standard planar polygons rather than specialized pixel-texture primitives, and from [Texture Mapping in Volume Graphics](16044-texture-mapping-in-volume-graphics.md) by treating the entire volume as one contiguous 3D texture rather than stacks of 2D slices.

### [3D Pixel Texture Classification](6055-3d-pixel-texture-classification.md)
3D Pixel Texture Classification maps three voxel attributes (Data Value, Gradient Magnitude, and Second Derivative) to color and opacity by storing the classification function in a 3D pixel texture. It differs from lower-dimensional lookup tables by explicitly incorporating curvature information via a specialized "sheet" representation for the signed second derivative axis.

### [Hardware Shading via Pixel Texture](6056-hardware-shading-via-pixel-texture.md)
Hardware Shading via Pixel Texture is a technique that adds shading to texture-memory based volume rendering to increase visual quality with negligible cost, addressing the common lack of shading in previous hardware-accelerated methods. It distinguishes itself from standard volume texture sampling by encoding surface normals into a 2D pixel texture and using nearest-neighbor interpolation to avoid the redundancy and truncation errors associated with standard hardware interpolation.

### [Texture Mapping in Volume Graphics](16044-texture-mapping-in-volume-graphics.md)
Texture mapping in volume graphics performs texture mapping during the voxelization stage, storing the texture color in each voxel in the volume buffer. This approach makes the mapping viewpoint-independent and prevents texture complexity from degrading rendering performance.

### Texture Mapping Volume Rendering Optimization
Reducing texture-mapped polygons is equivalent to reducing the number of samples taken along the ray in an image-order ray casting method [S7, book]. Loading a reduced resolution volume is similar to reducing both the number of rays cast and the number of samples taken along a ray in an image-order method [S7, book]. To achieve faster rendering speeds, the number of texture-mapped polygons used to represent the volume can be reduced [S7, book]. If texture download rates are a bottleneck, a reduced resolution version of the volume can be loaded into texture memory for interaction [S7, book].

### One-Pass Shading with 3D Texturing
A one-pass approach employing 3D texture hardware interpolation together with software shading and classification [S8, book].

## Operating characteristics
*   **Time Complexity:** Rendering time is proportional to the number of slicing planes (polygons) and the number of pixels. Reducing the number of polygons is equivalent to reducing the number of samples along the ray, thus improving speed [S7, book].
*   **Memory Complexity:** Requires significant texture memory. The efficiency depends on graphics hardware support; it uses few polygons but requires much texture memory [S4, unofficial]. The texture resolution $(N_x, N_y, N_z)$ must be powers of two, which can lead to memory overhead if the data dimensions are not powers of two [S6, unofficial].
*   **Measured Performance:** On an SGI Onyx2 (R10000, 195MHz) with BaseReality graphics hardware providing 64MB of texture memory, high frame rates were achieved for 256x256 matrices with 30–50 slices [S1].
*   **Strengths:** Provides better images than 2D stacks because slice distance can be arbitrarily small and avoids popping caused by texture stack switching [S3, unofficial]. Trilinear interpolation is performed in hardware, avoiding computational cost [S1].
*   **Limitations:** Accuracy is somewhat lower than pure ray tracing due to the discretization of slicing planes. Aliasing artifacts can occur in lateral views if the field of view is sub-optimal [S1]. Non-uniform scaling must be handled carefully to avoid shearing distortion [S6, unofficial].
*   **When to Use:** When interactive visualization is required and hardware supports 3D textures. Suitable for medical imaging and scientific visualization where real-time feedback is needed [S1].
*   **When Not to Use:** When maximum accuracy is required and hardware resources are limited. Not suitable for very large datasets that exceed available texture memory without level-of-detail techniques [S4, unofficial][S7, book].

## Background
The first such implementation was devised by Cabral et al. and ran on SGI Reality Engine workstations [S3, unofficial]. There are two ways to go about this. Either one represents the volume as a stack of 2D textures, one texture per volume slice, or as one single 3D texture, which requires more sophisticated hardware [S3, unofficial]. In the former case, three texture stacks are needed, one for each major viewing direction [S3, unofficial]. An image is then rendered by choosing the stack that is most parallel to the image plane, and rendering the textured polygons to the screen in front-to-back or back-to-front order [S3, unofficial]. If the machine has 3D texture capabilities, then one specifies a set of slicing planes parallel to the screen and composites the interpolated textures in depth order [S3, unofficial]. The 3D texturing approach generally provides better images since the slice distance can be chosen arbitrarily small and no popping caused by texture stack switching can occur [S3, unofficial]. While the early approaches did not provide any shading, VanGelder and Kim introduced a fast technique to pre-shade the volume on the fly and then slice and composite a RGB volume to obtain an image with shading effects [S3, unofficial]. Meißner et al. provided a method to enable direct diffuse illumination for semi-transparent volume rendering [S3, unofficial]. However, in this case multiple passes through the rasterization hardware led to a significant loss in rendering performance [S8, book]. Instead, Dachille et al. proposed a one-pass approach that employs 3D texture hardware interpolation together with software shading and classification [S8, book]. The emergence of advanced PC graphics hardware has made texture-mapped volume rendering accessible to a much broader community, at less than 2% of the cost of the workstations that were previously required [S8, book].

## Sources
[S1] Functional Analysis of the Vertebral Column Based on MR and Direct Volume Rendering, https://doi.org/10.1007/978-3-540-40899-4_42, fetched 2026-10-26
[S2] Mastering Volume Rendering in CT Scans - numberanalytics.com, https://www.numberanalytics.com/blog/mastering-volume-rendering-ct-scans, fetched 2026-10-26 (unofficial)
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S4] Visualization, https://www.cs.cmu.edu/~jkh/462_s07/24_visualization.pdf, fetched 2026-10-27 (unofficial)
[S5] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S6] o,,ect Volume Rendering with Shading via Three- ..., https://ntrs.nasa.gov/api/citations/19970021689/downloads/19970021689.pdf?attachment=true, fetched 2026-10-29 (unofficial)
[S7] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S8] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
