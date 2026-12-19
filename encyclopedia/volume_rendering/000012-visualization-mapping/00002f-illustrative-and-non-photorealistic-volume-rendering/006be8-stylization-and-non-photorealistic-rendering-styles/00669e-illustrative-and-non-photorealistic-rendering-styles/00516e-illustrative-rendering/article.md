# Illustrative Rendering

Also called: Illustrative visualization, Streamtape illustrative rendering

## Overview
Illustrative rendering is a non-photorealistic visualization pipeline that combines Phong shading, half-tone hatching shadows, and silhouette outlines to enhance depth and structural perception in streamtapes [S1]. It differs from procedural texture maps like those of Hummel et al. by avoiding complex line patterns on narrow objects, which would increase visual complexity [S1].

## How it works
**Inputs:** 3D vector field data, streamtape geometry, camera parameters, and lighting configuration [S1].
**Outputs:** A composited image with Phong shading, hatched shadows, and silhouette outlines [S1].

**Data Structures:**
*   **Framebuffer Object (FBO):** Stores the luminance of the Phong-shaded scene [S1].
*   **Silhouette Buffer:** A texture where RGB channels store the normalized normal direction of fragments, and the Alpha channel stores depth clamped to $[0, 1]$ [S1].

**Parameters:**
*   **Torsion ($\tau$):** Normalized to range $[0, 1]$ [S1].
*   **Streamtape Width ($\omega$):** Calculated as $\omega = 1.0 - \tau$ to prevent self-intersection when flow twists sharply [S1].
*   **Discontinuity Threshold:** Not specified in sources [G].

**Steps:**
1.  **Phong Shading Pass:** Render the scene using standard Phong shading and record the luminance into a framebuffer object [S1].
2.  **Hatched Shadow Generation:** Generate a hatched shadow image using half-tone rendering styles to incorporate lighting and display depth/rotation information [S1].
3.  **Silhouette Buffer Rendering:** Render the scene again and write the normalized normal direction of each fragment to the RGB channels [S1]. Write the depth information, clamped to $[0, 1]$, to the Alpha channel [S1].
4.  **Silhouette Detection:** Check for discontinuities in the up, down, left, and right directions in image space within the Silhouette Buffer [S1]. Mark pixels with large discontinuities as silhouette pixels [S1].
5.  **Composition:** Compose the hatched shadow image and the silhouette image with the Phong shaded image [S1].
6.  **Coloring:** Color the streamtapes either by cluster ID using a predefined color table or by local features such as curvature to reveal structural information [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def illustrative_rendering(scene, camera, lighting):
    # Step 1: Phong Shading Pass
    phong_fbo = allocate_2d_array(scene.width, scene.height, channels=3)
    render_phong_shading(scene, camera, lighting, phong_fbo)
    phong_luminance = extract_luminance(phong_fbo)

    # Step 2: Hatched Shadow Generation
    # The exact half-tone algorithm is not specified in the sources [G].
    hatched_shadow = apply_half_tone_hatching(phong_luminance, lighting)

    # Step 3: Silhouette Buffer Rendering
    silhouette_buffer = allocate_2d_array(scene.width, scene.height, channels=4)
    render_normals_and_depth(scene, camera, silhouette_buffer)

    # Step 4: Silhouette Detection
    silhouette_mask = detect_discontinuities(silhouette_buffer)

    # Step 5: Composition
    final_image = compose_images(phong_luminance, hatched_shadow, silhouette_mask)

    # Step 6: Coloring
    final_image = apply_coloring(final_image, scene.streamtapes)

    return final_image

def allocate_2d_array(w, h, channels=3, dtype=float):
    return [[dtype(0) for _ in range(w)] for _ in range(h)]

def render_phong_shading(scene, camera, lighting, output):
    for y in range(output.height):
        for x in range(output.width):
            output[y, x] = compute_phong_fragment(scene, camera, lighting, x, y)

def extract_luminance(phong_fbo):
    lum = allocate_2d_array(phong_fbo.width, phong_fbo.height)
    for y in range(phong_fbo.height):
        for x in range(phong_fbo.width):
            r, g, b = phong_fbo[y, x]
            lum[y, x] = 0.299 * r + 0.587 * g + 0.114 * b
    return lum

def apply_half_tone_hatching(luminance, lighting):
    # Sources do not specify the half-tone rendering details [G].
    return luminance

def render_normals_and_depth(scene, camera, output):
    for y in range(output.height):
        for x in range(output.width):
            normal, depth = compute_fragment_normal_and_depth(scene, camera, x, y)
            output[y, x, 0:3] = normalize(normal)
            output[y, x, 3] = clamp(depth, 0.0, 1.0)

def detect_discontinuities(buffer):
    mask = allocate_2d_array(buffer.width, buffer.height, dtype=bool)
    threshold = 0.5  # Not specified in sources [G]
    for y in range(1, buffer.height - 1):
        for x in range(1, buffer.width - 1):
            current = buffer[y, x]
            neighbors = [
                buffer[y-1, x], buffer[y+1, x],
                buffer[y, x-1], buffer[y, x+1]
            ]
            if has_large_discontinuity(current, neighbors, threshold):
                mask[y, x] = True
    return mask

def has_large_discontinuity(current, neighbors, threshold):
    for n in neighbors:
        normal_diff = math.sqrt(sum((current[i] - n[i])**2 for i in range(3)))
        depth_diff = abs(current[3] - n[3])
        if normal_diff > threshold or depth_diff > threshold:
            return True
    return False

def compose_images(phong_lum, hatched, silhouette_mask):
    result = allocate_2d_array(phong_lum.width, phong_lum.height, channels=3)
    for y in range(phong_lum.height):
        for x in range(phong_lum.width):
            if silhouette_mask[y, x]:
                result[y, x] = (0.0, 0.0, 0.0)  # Silhouette outline color
            else:
                result[y, x] = hatched[y, x]
    return result

def apply_coloring(image, streamtapes):
    # Coloring by cluster ID or local features (e.g., curvature) is not specified in sources [G].
    return image
```

**Edge Cases and Pitfalls:**
*   **Self-intersection:** When local flow twists sharply, streamtape surfaces can self-intersect [S1]. This is addressed by normalizing torsion $\tau$ to $[0, 1]$ and setting width $\omega = 1.0 - \tau$ [S1].
*   **Visual Complexity:** Procedural texture maps (e.g., Hummel et al.) are incompatible because streamtapes are narrow objects; complex patterns increase visual complexity [S1].

## Operating characteristics
*   **Performance:** The framework completes calculations within a few seconds for given flow datasets [S1]. Entropy calculation time is proportional to data size and inversely proportional to the number of bins and neighborhood size [S1].
*   **Hardware:** Implemented on GPU (CUDA) for entropy field calculation and streamline generation; CPU for k-means clustering and streamtape generation [S1]. Tested on Xeon 5450, 16GB RAM, GeForce GTX 480 (1.5GB VRAM) [S1].
*   **Strengths:** Enhances depth and structural perception; reveals structural information via curvature-based coloring [S1].
*   **Limitations:** Not suitable for integral surfaces requiring adaptive line stripes; specific to narrow streamtape objects [S1].

## Background
Originated in the paper "An Illustrative Visualization Framework for 3D Vector Fields" (2011) [S1]. The method builds on half-tone rendering techniques described by Freudenberg et al. [S1] and contrasts with procedural texture maps by Hummel et al. [S1]. It is used in the illustrative visualization framework for 3D vector fields [S1].

## Sources
[S1] An Illustrative Visualization Framework for 3D Vector Fields, http://vis.cs.ucdavis.edu/papers/pg2011paper.pdf, fetched 2026-10-29
