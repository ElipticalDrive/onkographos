# Surface shading for thresholded volumes

Also called: Boundary normal estimation, SSD, Surface Shaded Display, Z-buffer shading

## Overview
Surface shading for thresholded volumes is a technique where only the surfaces of structures are reconstructed and rendered, distinct from direct volume rendering [S1, unofficial]. It solves the problem of visualizing the shape of segmented structures by treating the object as having a uniform surface color where shading indicates light source location, offering faster rendering speeds because only surface vertices need manipulation rather than every voxel in the volume . It sets itself apart from direct volume rendering by applying shading functions only after the thresholded opaque volume has been determined, rather than integrating opacity along the ray [S2, unofficial].

## How it works
The method operates on a scalar volume field $f(X)$ where a threshold determines the boundary of the opaque volume [S2, unofficial]. The core distinction from direct volume rendering is that shading functions are applied after the thresholded opaque volume has been determined [S2, unofficial].

### Inputs and Outputs
*   **Input:** A 3D scalar volume grid $f(x,y,z)$, a threshold value, and lighting parameters (light direction $\mathbf{l}$) [S2, S4, unofficial].
*   **Output:** A 2D image where pixel intensity is modulated by surface orientation and depth [S2, unofficial].

### Data Structures
1.  **Volume Grid:** A 3D array of scalar values [G].
2.  **Z-Buffer:** A 2D array storing the depth ($z$) of the first surface intersection for each pixel [S2, unofficial].
3.  **Normal Map (Optional):** A 2D or 3D array storing estimated surface normals [G].

### Steps
1.  **Thresholding:** Identify the boundary of the opaque volume [S2, unofficial].
2.  **Projection/Rasterization:** Project the identified surface geometry (e.g., cube faces or extracted triangles) onto the screen [S2, unofficial].
3.  **Normal Estimation:** Estimate the surface normal $\mathbf{n}$ for each visible surface point [S2, unofficial].
    *   **Z-buffer slope:** Compute the slope of the projected surface using z-buffer values at neighboring pixels [S2, unofficial].
    *   **Geometry-based:** Determine orientation from the cube face and its neighbors in the boundary of the opaque volume [S2, unofficial].
    *   **Gradient-based:** Compute the gradient of $f(X)$ using finite differences of $f$ at neighboring voxels [S2, unofficial].
4.  **Shading Application:** Apply illumination models [S2, unofficial].
    *   **Depth Shading:** Shade more distant pixels darker using only z-buffer depth values [S2, unofficial].
    *   **Lambertian Shading:** Compute diffuse lighting using the estimated normal $\mathbf{n}$ and light direction $\mathbf{l}$: $I = \max(\mathbf{n} \cdot \mathbf{l}, 0)$ [S4, unofficial].

### Formulas
*   **Gradient Normal:** $\mathbf{n} = \nabla f(X) = \left[ \frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z} \right]$. Computed via central differences: $\frac{\partial f}{\partial x} \approx \frac{f(x+h, y, z) - f(x-h, y, z)}{2h}$ [S2, S4, unofficial].
*   **Lambertian Diffuse:** $C_{diffuse} = C_{material} \cdot \max(\mathbf{n} \cdot \mathbf{l}, 0)$ [S4, unofficial].
*   **Depth Shading:** Not given in the sources. The method simply shades more distant pixels darker using z-buffer values [S2, unofficial].

### Parameters
*   **Threshold:** Determines the opaque volume boundary [S2, unofficial].
*   **Gradient Step $h$:** Step size for finite difference gradient calculation [S4, unofficial].
*   **Light Direction $\mathbf{l}$:** Unit vector indicating light source position [S4, unofficial].

### Edge Cases and Pitfalls
*   **No Hit:** If a ray does not intersect the thresholded volume (e.g., background), output a default color (e.g., white) [S4, unofficial].
*   **Distinction from DVR:** These shading functions are applied after thresholding opaque volume determination and are distinct from direct volume rendering shading [S2, unofficial].
*   **Aliasing:** Standard rasterization of thresholded surfaces may suffer from aliasing; smooth shading variants (see Subtopics) mitigate this by blending front and back faces [S7].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def surface_shading_for_thresholded_volumes(volume, threshold, light_dir, image_shape, far_plane):
    """
    Renders a thresholded volume with surface shading.
    """
    import numpy as np
    
    # 1. Identify surface voxels (boundary of opaque volume)
    # Exact boundary condition not given in sources [G]
    surface_mask = np.zeros_like(volume, dtype=bool)
    for x in range(1, volume.shape[0]-1):
        for y in range(1, volume.shape[1]-1):
            for z in range(1, volume.shape[2]-1):
                if volume[x, y, z] >= threshold:
                    if (volume[x-1, y, z] < threshold or volume[x+1, y, z] < threshold or
                        volume[x, y-1, z] < threshold or volume[x, y+1, z] < threshold or
                        volume[x, y, z-1] < threshold or volume[x, y, z+1] < threshold):
                        surface_mask[x, y, z] = True

    # 2. Project surface to screen via ray marching
    image = np.zeros((image_shape[0], image_shape[1], 3))
    
    for y in range(image_shape[0]):
        for x in range(image_shape[1]):
            # Ray generation omitted for brevity; assume ray.origin and ray.direction are computed
            ray_origin = np.array([x, y, 0.0])
            ray_direction = np.array([0.0, 0.0, 1.0]) # Simplified for example
            hit_point = None
            t = 0.0
            step = 1.0  # voxel step size
            
            while t < far_plane:
                pos = ray_origin + t * ray_direction
                gx, gy, gz = int(pos[0]), int(pos[1]), int(pos[2])
                if 0 <= gx < volume.shape[0] and 0 <= gy < volume.shape[1] and 0 <= gz < volume.shape[2]:
                    if surface_mask[gx, gy, gz]:
                        hit_point = pos
                        break
                t += step
            
            if hit_point is None:
                image[y, x] = [1.0, 1.0, 1.0]
                continue
                
            # 3. Estimate Normal using gradient-based estimation
            h = 1.0
            grad_x = (volume[min(gx+1, volume.shape[0]-1), gy, gz] - volume[max(gx-1, 0), gy, gz]) / (2.0 * h)
            grad_y = (volume[gx, min(gy+1, volume.shape[1]-1), gz] - volume[gx, max(gy-1, 0), gz]) / (2.0 * h)
            grad_z = (volume[gx, gy, min(gz+1, volume.shape[2]-1)] - volume[gx, gy, max(gz-1, 0)]) / (2.0 * h)
            normal = np.array([grad_x, grad_y, grad_z])
            norm_val = np.linalg.norm(normal)
            if norm_val > 1e-6:
                normal = normal / norm_val
            else:
                normal = np.array([0.0, 0.0, 1.0])  # fallback normal
            
            # 4. Apply Shading
            lambert = max(np.dot(normal, light_dir), 0.0)
            depth_factor = 1.0 - (t / far_plane)
            color = [0.8, 0.8, 0.8] * lambert * depth_factor
            image[y, x] = color
            
    return image
```

## Subtopics

### [Shading for Isosurfaces (Single-Pass Multi-Stage)](2094-shading-for-isosurfaces-single-pass-multi-stage.md)
A single-pass rendering technique that exploits rasterization hardware to display shaded isosurfaces using a 3D gradient map and multi-stage rasterization. It sets itself apart by computing dot products and compositing in register combiners, eliminating frame buffer copying. Choose it when colored ambient and diffuse light sources are required without intermediate buffer operations.

### [Fast Shaded Isosurfaces](2105-fast-shaded-isosurfaces.md)
An efficient algorithm for displaying shaded isosurfaces by exploiting standard rasterization hardware to evaluate local illumination equations. It sets itself apart by decomposing shading into multiple rasterization passes (specifically a two-pass technique) to achieve interactive frame rates on PC hardware. Choose it over software-based shading or complex one-pass texture interpolation methods.

### [Volume Raycasting with Surface Extraction and Phong Shading](3662-volume-raycasting-with-surface-extraction-and-phong-shading.md)
Extracts surfaces from 3D volume data using a scalar threshold and renders them via first-hit raycasting with Phong illumination. It sets itself apart by accumulating color only at the first voxel exceeding the threshold, rather than integrating opacity and color along the entire ray path. Choose it when first-hit surface extraction with Phong shading is preferred over full volume integration.

### [Interval Shading](6414-interval-shading.md)
A rasterization-based volume rendering technique that uses tetrahedra as primitives to compute physically based shading for participating media. It sets itself apart by coercing the rasterizer to compute two depth values (front and back faces) per fragment, solving hardware limitations. Choose it for order-independent rendering and free deformation of the medium without acceleration structures.

### [Gaussian Grounded Inter-Reflection](13228-gaussian-grounded-inter-reflection.md)
Models indirect illumination in reflective scenes by separating direct and indirect light. It sets itself apart by explicitly computing self-occlusion and secondary bounces using either mesh-based ray tracing or SDF-based ray marching. Choose it when indirect illumination and light bouncing off other surfaces are required.

### [Boundary Shader](14912-boundary-shader.md)
Traces a ray through volume data until the scalar value exceeds a user-defined threshold, interpolates the exact crossing position, and illuminates the pixel using that position, a precomputed volume normal, and lighting settings. It sets itself apart by terminating at the first threshold crossing rather than integrating along the entire ray. Choose it for efficient first-hit surface illumination.

### [Surface Rendering](22224-surface-rendering.md)
Extracts the outer boundary of a segmented structure and constructs a geometric shell, typically composed of triangles, to represent the object as a solid surface. It sets itself apart by treating the object as having a uniform surface color where shading indicates light source location. Choose it for visualizing the shape of bones, fracture fragments, organ exteriors, and printable models where faster rendering speeds are needed.

### Proximity Shading
A visualization technique that renders a surface proximity map by normalizing the logarithmic distance to the surface [S3, unofficial]. It visualizes precomputed surface distances using log normalization and gamma correction, identical in formula to Distance Shading but operating on a distance scalar field [S3, unofficial].
*   **Steps:** Calculate the SDF value $f(p_i)$ at the intersection point. Compute $\log(f(p_i))$. Normalize this value to the range $[0, 1]$. Brighter pixels indicate rays that terminated further away from the surface [S3, unofficial].
*   **Formula:** $P = \left( \frac{\log(d) - \min(\log)}{\max(\log) - \min(\log)} \right)^{1/2.33}$, where $d$ is surface distance, clamped to $[10^{-2}, \infty)$ before logging [S3, unofficial].

### Isosurface Shading (VPT)
A shading pass that computes lighting for the isosurface found in the previous pass, using gradient-based normals and Lambertian shading [S4, unofficial].
*   **Steps:** Sample the closest position buffer: `vec4 closest = texture(uClosest, vPosition);` Compute gradient using central differences: `positive` samples at `pos + vec3(h,0,0)`, etc., `negative` samples at `pos - vec3(h,0,0)`, etc. Gradient is `(positive - negative) / (2.0 * h)`. Normalize gradient to get normal: `vec3 normal = normalize(gradient(pos, uGradientStep));` Compute Lambertian diffuse factor: `float lambert = max(dot(normal, uLight), 0.0);` Sample material color from transfer function using volume position: `vec3 material = sampleVolumeColor(pos).rgb;` Output final color: `oColor = vec4(material * lambert, 1);` [S4, unofficial].
*   **Parameters:** `uGradientStep`: The step size `h` used for finite difference gradient calculation. `uLight`: The light direction vector [S4, unofficial].
*   **Pitfall:** If `closest.w <= 0.0` (no hit), output white `vec4(1)` [S4, unofficial].

### Deferred Volumetric Illumination
A rendering approach that reduces sampling costs by minimizing the number of sampling operations and lowering the complexity of individual sampling operations, specifically for multimodal volume illumination [S5, unofficial].
*   **Steps:** Project visible volume parts to evaluate light source impact directly into screen space, avoiding the need for an intermediate illumination volume data structure [S5, unofficial].
*   **Comparison:** Unlike standard deferred shading which stores visibility in screen-space buffers (incompatible with semi-transparent structures without costly layering), this method projects illumination information directly into screen space in an order-independent manner to avoid intermediate data structures like illumination volumes [S5, unofficial].

### Isosurface Self-Shadowing
A shading technique that casts directional shadows from denser clumps onto the isosurface, simulating self-shadowing [S6, unofficial].
*   **Steps:** March from the isosurface point toward the light source direction. Dim the point if denser clumps are encountered along the path [S6, unofficial].
*   **Parameters:** `shadow_steps`: An integer parameter specifying the number of steps for marching from the surface toward the light [S6, unofficial].
*   **Pitfall:** The technique works with translucent nested shells and is applied to every isosurface crossing [S6, unofficial].

### Smoothly Shaded Isosurfaces
A variant of Westermann’s algorithm that calculates a weighted sum of front and back face triangles in hardware to produce smoothly shaded isosurfaces, where weights depend on the relative distance of the isosurface to the faces [S7].
*   **Steps:** 1. Render the shaded back face triangle restricted to the isosurface silhouette. 2. Render the front face triangle using a modified texture map modulated by weights $\alpha$. 3. Blend the front face onto the back face to form the weighted sum [S7].
*   **Layout:** Front Face Texture Map stores weights $\alpha = \frac{s_{iso} - s_b}{s_f - s_b}$ as opacity values. Black corresponds to opacity 1 (opaque), white to opacity 0 (transparent) [S7].
*   **Formula:** Visibility ordering is determined by the gradient direction: if $s_f < s_b$, viewing along the gradient means smaller isovalues occlude greater isovalues; if $s_f > s_b$, the reverse is true [S7].
*   **Comparison:** Unlike ray-casting approaches which depend logarithmically on the number of isosurfaces $n$ for opaque surfaces and linearly for transparent surfaces, this method's rendering time does not depend on $n$ for either case [S7].

### Colored and Multiple Isosurface Texture Mapping
*   **Steps:** Coloring is achieved by setting vertex colors to white and modulating them with colored RGB alpha texture maps. To color the two faces of an isosurface independently, choose different colors for texels where $s_f > s_b$ (front face visible) and $s_f < s_b$ (back face visible) [S7].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Requires storage for the volume grid and z-buffer [S2, unofficial]. Variants like [Deferred Volumetric Illumination](6414-interval-shading.md) trade memory complexity for rendering speed by avoiding intermediate illumination volumes [S5, unofficial].
*   **Strengths:** Clear visualization of object shapes; useful for visualizing bone or other tissues for medical purposes [S2, unofficial].
*   **Limitations:** Loses internal structure information (opaque surface only); shading artifacts at boundaries if normals are poorly estimated; aliasing in standard rasterization [S7].
*   **When to use:** Visualizing bone or other tissues for medical purposes [S2, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Surface shading for thresholded volumes, often referred to as Surface Shaded Display (SSD), originated as a method to reconstruct and render only the surfaces of structures from CT scan data, distinct from direct volume rendering [S1, unofficial]. It is especially helpful in facial and cranial trauma, orthopedic planning, pre-surgical reconstruction, and prosthetic design [S1, unofficial]. The technique has been useful in visualizing bone or other tissues for medical purposes, with various shading schemes developed to estimate surface normals from z-buffer values, geometry, or volume gradients [S2, unofficial].

## Sources
[S1] Approach to CT Interpretation Part 2| Understanding MPR, MIP, MinIP and Volume rendering., https://www.youtube.com/watch?v=Rql5mPgSFCQ, fetched 2026-10-27 (unofficial)
[S2] Optical Models for Direct Volume Rendering - DocsLib, https://docslib.org/doc/3914352/optical-models-for-direct-volume-rendering, fetched 2026-10-27 (unofficial)
[S3] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S4] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
[S5] Multimodal Volume Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2015/sunden15multimodal.pdf, fetched 2026-10-29 (unofficial)
[S6] feat(immersive): pre-integrated transfer function (single-field render_scene), https://github.com/ManuelBehrendt/Mera.jl/pull/269, fetched 2026-10-27 (unofficial)
[S7] PDF Hardware-Accelerated Volume And Isosurface Rendering Based On Cell ..., https://www.sci.utah.edu/~jmk/papers/hardware-accelerated-volume-and.pdf, fetched 2026-10-27
