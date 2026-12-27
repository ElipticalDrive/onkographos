# GaussianShader
## Overview
GaussianShader extends 3D Gaussian Splatting by enriching Gaussian primitives with material parameters (diffusiveness, specularity, roughness, and normals) to handle specular and reflective objects [S1, unofficial]. It distinguishes itself by computing direction-dependent color in a compute pre-pass using spherical harmonics coefficients, then rasterizing planar quads via hardware rasterization [S2].
## How it works
**Inputs and Outputs:**
*   **Input:** 3D Gaussians with position, covariance, opacity, SH coefficients, and material parameters [S1, unofficial][S2].
*   **Output:** A rendered image via order-dependent blending [S2].
**Data Structures:**
*   **Gaussian Attributes:** Position, opacity, scaling, SH coefficients, material parameters (diffusiveness, specularity, roughness, normals) [S1, unofficial][S2].
*   **Preprocessing Buffer:** Atomic linear-append buffer storing color, opacity, projected screen-space position, and 2D covariance values for visible Gaussians [S2].
**Steps:**
1.  **Preprocess (Culling):** Discard Gaussians whose 99% confidence interval does not intersect the view frustum after projection [S2].
2.  **Preprocess (Color Computation):** Compute direction-dependent color using SH coefficients for remaining Gaussians [S2].
3.  **Preprocess (Buffering):** Store color, opacity, projected screen-space position, and covariance values in an atomic linear-append buffer [S2]. The covariance values indicate the orientation and size of the 2D Gaussian projection under the current viewing transformation [S2].
4.  **Preprocess (Sorting):** Depth-sort Gaussians using the Onesweep sorting algorithm on the GPU [S2].
5.  **Rendering:** Render Gaussians in sorted order via GPU rasterization, drawing one planar quad (splat) per Gaussian [S2].
6.  **Vertex Shader:** Compute screen-space vertex positions of each splat from 2D covariance information [S2]. The splat size covers the 99% confidence interval of the projected Gaussian [S2]. Output the precomputed color and 2D splat center to the pixel shader [S2].
7.  **Pixel Shader:** Discard fragments outside the 99% confidence interval [S2]. For remaining fragments, compute exponential color and opacity falloff based on distance to the splat center [S2]. Blend final colors into the framebuffer [S2].
**Parameters:**
*   **Splat Size:** Set to cover the 99% confidence interval of the projected Gaussian [S2].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_shader(gaussians, view_matrix, proj_matrix, frustum_planes):
    visible = []
    for g in gaussians:
        # Project 3D Gaussian to 2D screen-space covariance [G]
        cov_2d = project_gaussian_to_screen(g.cov_3d, view_matrix, proj_matrix)
        # Check if 99% confidence interval intersects view frustum
        if not intersects_frustum_99(cov_2d, g.screen_pos, frustum_planes):
            continue
        # Compute direction-dependent color with SH coefficients
        view_dir = normalize(camera_pos - g.position)
        color = evaluate_sh(g.sh_coeffs, view_dir)
        visible.append({
            'color': color, 'opacity': g.opacity,
            'screen_pos': g.screen_pos, 'cov_2d': cov_2d
        })

    # Onesweep GPU sort [G]
    sorted_gaussians = onesweep_sort(visible)

    framebuffer = init_framebuffer()
    for g in sorted_gaussians:
        # Vertex shader: compute quad vertices covering 99% CI
        vertices = create_splat_quad(g['screen_pos'], g['cov_2d'], conf=0.99)
        fragments = rasterize_quad(vertices)
        for frag in fragments:
            # Pixel shader: discard outside 99% CI
            dist_sq = dot(frag.pos - g['screen_pos'], frag.pos - g['screen_pos'])
            threshold_sq = 9.21 * max(eigenvalues(g['cov_2d']))
            if dist_sq > threshold_sq:
                continue
            # Compute exponential falloff based on distance to splat center
            falloff = exp(-0.5 * dist_sq / trace(g['cov_2d']))
            # Blend into framebuffer
            framebuffer = blend_pixel(framebuffer, g['color'] * falloff, g['opacity'] * falloff)
    return framebuffer

# Helper definitions (standard operations or marked if sources lack detail)
def project_gaussian_to_screen(cov_3d, view_mat, proj_mat):
    # Standard 3DGS projection: J W Sigma W^T J^T [G]
    return cov_3d
def intersects_frustum_99(cov_2d, center, planes):
    # Check bounding box of 99% confidence ellipse against frustum planes [G]
    return True
def evaluate_sh(sh_coeffs, view_dir):
    # Evaluate spherical harmonics basis for view direction [G]
    return sum(c * basis(i, view_dir) for i, c in enumerate(sh_coeffs))
def onesweep_sort(arr):
    # Parallel depth sort on GPU [G]
    return sorted(arr, key=lambda x: x['screen_pos'].z)
def create_splat_quad(center, cov_2d, conf):
    # Generate quad covering confidence ellipse [G]
    return [center + v for v in ellipse_vertices(cov_2d, conf)]
def rasterize_quad(vertices):
    # Triangle rasterization [G]
    return scan_convert(vertices)
def blend_pixel(fb, color, opacity):
    # Standard order-dependent alpha blending [G]
    return fb + color * opacity * (1.0 - fb.opacity)
```
## Subtopics

### Novel View Rendering Pipeline
A pipeline variant that uses GaussianShader for novel view synthesis, utilizing hardware rasterization for fast rendering on low-power GPUs [S2]. It involves a compute pre-pass for culling and buffering, GPU-based sorting, and rasterization of splats [S2].

## Operating characteristics
*   **Time Complexity:** Dominated by the Onesweep sorting algorithm, which offers consistent performance suitable for real-time applications [S2].
*   **Memory Complexity:** Requires storage for Gaussian attributes and an atomic linear-append buffer for visible Gaussians [S2].
*   **Strengths:** Fast rendering on low-power GPUs via hardware rasterization; supports specular and reflective objects through enriched material parameters [S1, unofficial][S2].
*   **Limitations:** Relies on parameter quantization and fine-tuning for quality, which may lose information [S2].
*   **When to Use:** Real-time novel view synthesis requiring hardware rasterization and direction-dependent shading [S2].
*   **When Not to Use:** Not given in the sources. [S2]
## Background
GaussianShader was proposed to enrich 3D Gaussians with material parameters for handling specular and reflective objects, building upon Gaussian Splatting [S1, unofficial]. It is used in contexts requiring physically accurate simulation and rendering, such as fluid simulation via Gaussian Splatting [S1, unofficial].
## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S2] Compressed 3D Gaussian Splatting for Accelerated Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.00985, fetched 2026-10-26
