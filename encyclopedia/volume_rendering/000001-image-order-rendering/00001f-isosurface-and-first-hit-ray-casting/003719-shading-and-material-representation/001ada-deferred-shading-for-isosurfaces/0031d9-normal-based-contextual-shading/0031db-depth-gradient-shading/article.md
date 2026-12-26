# Depth-Gradient Shading

Also called: Depth Only Shading, Z-buffer gradient shading

## Overview
Depth-gradient shading is an image-based technique that approximates surface gradients by calculating differences between the depths of a given pixel and its neighbors in the z-buffer [S1, unofficial][S2, unofficial]. It provides depth cues for binary models by computing normal vectors based on depth value gradients in neighboring screen pixels [S2, unofficial]. Unlike its parent, [Normal-based Contextual Shading](6617-normal-based-contextual-shading.md), which computes normals in object space, depth-gradient shading operates entirely in image space [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A z-buffer (depth image) containing depth values $D_{i,j}$ for each pixel $(i,j)$ on the screen [S2, unofficial].
*   **Output:** A shaded image where pixel intensity is modulated by a computed normal vector derived from depth gradients [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Z-buffer:** A 2D array of depth values [G]. For a resolution of $W \times H$, this is a matrix $D$ of size $W \times H$ [G]. Values are typically floating-point depths relative to the camera [G].

**Steps:**
1.  **Retrieve Depth Values:** For each visible pixel $(i,j)$, retrieve its depth value $D_{i,j}$ from the z-buffer [S2, unofficial].
2.  **Compute Depth Gradients:** Calculate the partial derivatives of the depth field with respect to the screen coordinates $x$ and $y$ [G]. Let $\Delta x$ and $\Delta y$ be the pixel spacing in world space (or a normalized constant if only relative gradients are needed) [G].
    *   $D_x \approx \frac{D_{i,j+1} - D_{i,j-1}}{2\Delta x}$ [G]
    *   $D_y \approx \frac{D_{i+1,j} - D_{i-1,j}}{2\Delta y}$ [G]
    *   *Note:* Boundary conditions must be handled for pixels at the edge of the image [G].
3.  **Compute Normal Vector:** Construct the normal vector $\mathbf{N}_{i,j} = (N_x, N_y, N_z)$ using the depth gradients [S2, unofficial]. The normal is perpendicular to the tangent plane defined by the depth changes [G].
    $$ \mathbf{N}_{i,j} = \left( \frac{\partial D}{\partial x}, \frac{\partial D}{\partial y}, -1 \right) $$ [G]
    Or normalized:
    $$ \mathbf{N}_{i,j} = \frac{1}{\sqrt{(\frac{\partial D}{\partial x})^2 + (\frac{\partial D}{\partial y})^2 + 1}} \left( \frac{\partial D}{\partial x}, \frac{\partial D}{\partial y}, -1 \right) $$ [G]
4.  **Shading Calculation:** Use the computed normal $\mathbf{N}_{i,j}$ and a light direction $\mathbf{L}$ to calculate diffuse lighting intensity (e.g., Lambertian shading $I = \mathbf{N} \cdot \mathbf{L}$) [G]. Modulate the original pixel color or intensity with this value [G].

**Parameters:**
*   **Light Direction $\mathbf{L}$:** Typically a unit vector [G].
*   **Pixel Spacing $\Delta x, \Delta y$:** Depends on the projection matrix and view volume [G]. Often assumed uniform or normalized [G].

**Edge Cases and Pitfalls:**
*   **Sharp Contours/Artifacts:** Produces sharp contours when neighboring pixels show different objects or have drastic depth value jumps (occlusion boundaries) [S1, unofficial].
*   **Ray Casting Order:** In object-space rendering like ray casting, depth information of neighboring pixels is not immediately available because rays are shot in scan-line order [S2, unofficial]. This makes the model cumbersome for direct object-space rendering unless a full z-buffer is accumulated first [S2, unofficial].
*   **Binary Models:** Originally designed for binary models where depth discontinuities clearly define object boundaries [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_gradient_shading(z_buffer, light_direction, pixel_spacing_x, pixel_spacing_y):
    """
    Computes depth-gradient shading for a given z-buffer.
    
    Args:
        z_buffer: 2D list of depth values D[i][j] where i is row (y) and j is col (x).
        light_direction: 3D list or tuple (Lx, Ly, Lz).
        pixel_spacing_x: World space distance between adjacent pixels in x.
        pixel_spacing_y: World space distance between adjacent pixels in y.
        
    Returns:
        shaded_image: 2D list of intensity values.
    """
    height = len(z_buffer)
    width = len(z_buffer[0])
    shaded_image = [[0.0] * width for _ in range(height)]
    
    for i in range(height):
        for j in range(width):
            # Get depth at current pixel
            D_curr = z_buffer[i][j]
            
            # Handle boundaries with clamping [G]
            D_left = z_buffer[i][max(0, j - 1)]
            D_right = z_buffer[i][min(width - 1, j + 1)]
            D_up = z_buffer[max(0, i - 1)][j]
            D_down = z_buffer[min(height - 1, i + 1)][j]
            
            # Compute gradients [G]
            dx = (D_right - D_left) / (2.0 * pixel_spacing_x)
            dy = (D_down - D_up) / (2.0 * pixel_spacing_y)
            
            # Compute normal vector (N_x, N_y, N_z) [G]
            nx = dx
            ny = dy
            nz = -1.0
            
            # Normalize normal [G]
            norm_len = (nx**2 + ny**2 + nz**2) ** 0.5
            if norm_len > 0:
                nx /= norm_len
                ny /= norm_len
                nz /= norm_len
            
            # Compute diffuse lighting (Lambertian) [G]
            intensity = max(0.0, nx * light_direction[0] + ny * light_direction[1] + nz * light_direction[2])
            
            shaded_image[i][j] = intensity
            
    return shaded_image
```

## Subtopics

### [Depth-Gradient Shading with Ray-Layer Buffer](7010-depth-gradient-shading-with-ray-layer-buffer.md)
A technique to estimate surface gradients for shading by analyzing depth coherency in a ray-layer buffer, solving the problem of noisy shading in regions with low volume gradient magnitudes. It differs from its parent, [Depth-Gradient Shading](6618-depth-gradient-shading.md), by operating on the discrete layers of a multi-layer ray-casting buffer rather than a continuous z-buffer, allowing it to distinguish between different material surfaces encoded in the same pixel column.

### [Gradientless Shading via Pixel Textures](14491-gradientless-shading-via-pixel-textures.md)
Gradientless Shading via Pixel Textures is an image-based technique that approximates diffuse lighting for isosurfaces by computing forward differences of scalar material values directly in the frame buffer, avoiding the storage of explicit gradient textures. Unlike [Depth-Gradient Shading](6618-depth-gradient-shading.md), which calculates surface normals from depth buffer differences, this method exploits OpenGL blending and pixel texturing to subtract material values at shifted positions from original positions, yielding the directional derivative toward the light source. It trades visual accuracy for reduced memory usage, requiring only one-fourth the memory of gradient-based shading while incurring similar rendering times.

### Image-Space Bump Mapping
A modified bump mapping approach applied in image space only, avoiding the trivial task of transforming image-space normals back to world space under perspective projection. It uses gradient information from the composited image to modify surface normals for Phong lighting [S3, book].
**Steps:**
1.  Calculate gradient $g(x,y) = \|\nabla(R+G)(x,y)\|$ from the Red and Green channels of the composited image [S3, book].
2.  Exclude light $L_{x,y}$ and edge information $e_{x,y}$ from gradient calculation [S3, book].
3.  Compute new surface normal as a weighted sum of the original surface normal and the gradient [S3, book].
4.  Use this normal for Phong lighting $B_{x,y}$ [S3, book].
**Pitfall:** The blue color channel is not used for gradient calculation as it contains only lighting and edge information, which are handled separately [S3, book].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Simple to implement; works well for binary models or clear isosurfaces [S2, unofficial].
*   **Limitations:** Produces artifacts at occlusion boundaries (sharp contours); not suitable for object-space rendering without full depth accumulation [S1, unofficial][S2, unofficial].
*   **When to use:** When applied as a post-process to an already rendered depth image, or when rendering binary models where depth discontinuities clearly define boundaries [S1, unofficial][S2, unofficial].
*   **When not to use:** When high visual fidelity is required for smooth, complex surfaces; when occlusion artifacts are unacceptable; in object-space rendering pipelines where depth neighbors are not readily available [S2, unofficial].

## Background
Depth-gradient shading was introduced as a simple image-based shading technique for volume rendering, particularly for binary models [S2, unofficial]. It relies on the human perception of light intensities relative to distance from the viewer [S2, unofficial]. The method is used in medical data visualization [S1, unofficial] and die casting part visualization [S2, unofficial]. It is often contrasted with context-sensitive normal estimation, which addresses its artifact issues [S1, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S2] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
[S3] Fabric-Like Visualization of Tensor Field Data on Arbitrary Surfaces in Image Space, https://doi.org/10.1007/978-3-642-27343-8_4, fetched 2026-10-27 (book)
