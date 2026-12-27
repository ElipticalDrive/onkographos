# Inpainting for Displaced Objects

Also called: GSP Inpainting, LaMa Inpainting

## Overview
Inpainting for Displaced Objects remedies the visual artifacts—specifically black smudges and dirty textures—that arise in 3D Gaussian Splatting when an object moves, exposing areas previously occluded and unseen by the input cameras [S1]. Unlike vanilla 3DGS, which leaves empty spots or blends irrelevant kernel colors into these voids, this method uses generative AI to fill the missing texture and reassigns the resulting pixel colors to the Gaussian kernels [S1].

## How it works
This method addresses the issue where displaced objects reveal background or unseen surfaces that were not present in the training images, causing the renderer to produce artifacts because the Gaussian kernels for those areas lack valid color data [S1].

**Inputs:**
*   Scene Gaussians $\mathcal{G}$ and a segmentation mask identifying kernels belonging to the displaced object [S1, S2].
*   Rendered image of the scene without displaced kernels and an alpha mask for missing regions [S1, S2].
*   A generative inpainting model (LaMa [S1] or Stable Diffusion [S2]).

**Outputs:**
*   Updated Gaussian kernels with corrected diffuse color, opacity set to 1, and specular color set to 0 [S1].

**Data Structures:**
*   **Gaussian Kernel:** Standard 3DGS layout [G]: position $\mathbf{x}$, scale $\mathbf{s}$, rotation $\mathbf{q}$, opacity $\alpha$, and spherical harmonic coefficients for color. The method explicitly tracks diffuse color $c_{diff}$ and specular color $c_{spec}$ [S1].
*   **Color Buffer:** A temporary mapping from kernel IDs to lists of recorded inpainted colors [G].

**Steps:**
1.  **Identify and Remove Displaced Kernels:** Identify all Gaussian kernels $\mathcal{G}_{obj} \subset \mathcal{G}$ that belong to the object capable of displacement. Remove these kernels from the active rendering set [S1].
2.  **Render Base Scene:** Render the scene using the remaining Gaussians $\mathcal{G} \setminus \mathcal{G}_{obj}$ to generate an image $I_{rendered}$ and an alpha mask $M$ indicating the missing regions [S1, S2].
3.  **Inpaint Image:** Use the generative inpainting model to fill the masked regions in $I_{rendered}$, producing $I_{inpaint}$ [S1, S2].
4.  **Trace Rays and Record Colors:** For each pixel $(u, v)$ in the masked region $M$:
    a. Emit a ray from the camera through $(u, v)$ [S1].
    b. Find the first Gaussian kernel $\mathcal{G}_i$ encountered by this ray that was originally part of $\mathcal{G}_{obj}$ [S1].
    c. Record the new color $C_{new}(u, v)$ from $I_{inpaint}$ at $(u, v)$ and associate it with $\mathcal{G}_i$ [S1].
5.  **Aggregate Colors:** For each Gaussian kernel $\mathcal{G}_i$ in the displaced object, compute the average diffuse color:
    $$ c_{diff} = \frac{1}{|C_i|} \sum_{c \in C_i} c $$
    where $C_i$ is the list of recorded inpainted colors for kernel $\mathcal{G}_i$ [S1].
6.  **Update Gaussian Properties:** For each kernel $\mathcal{G}_i$ in $\mathcal{G}_{obj}$:
    a. Set diffuse color to $c_{diff}$.
    b. Set opacity $\alpha = 1$ [S1].
    c. Set specular color $c_{spec} = 0$ to prevent highlights in the inpainted regions [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inpaint_displaced_objects(G, mask, inpaint_model):
    # G: list of Gaussian kernels; mask: boolean mask for displaced regions
    G_obj = [g for g in G if mask[g.id]]
    G_active = [g for g in G if not mask[g.id]]
    
    # Render scene without displaced kernels [G]
    I_rendered = render_scene(G_active)
    alpha_mask = compute_alpha_mask(G_active)
    
    # Inpaint missing regions [S1, S2]
    I_inpaint = inpaint_model(I_rendered, alpha_mask)
    
    color_assignments = {}  # Map kernel_id -> list of recorded colors [G]
    
    # Iterate over pixels in the masked region
    for u in range(alpha_mask.shape[0]):
        for v in range(alpha_mask.shape[1]):
            if alpha_mask[u, v]:
                # Emit ray from camera through pixel (u, v) [G]
                ray_origin, ray_dir = get_camera_ray(u, v)
                
                # Find first Gaussian kernel from G_obj along ray
                hit_kernel = None
                min_t = float('inf')
                for g in G_obj:
                    t = intersect_ray_gaussian(ray_origin, ray_dir, g)
                    if t is not None and 0 < t < min_t:
                        min_t = t
                        hit_kernel = g
                
                if hit_kernel is not None:
                    new_color = I_inpaint[u, v]
                    if hit_kernel.id not in color_assignments:
                        color_assignments[hit_kernel.id] = []
                    color_assignments[hit_kernel.id].append(new_color)
    
    # Update Gaussian properties
    for g in G_obj:
        if g.id in color_assignments:
            colors = color_assignments[g.id]
            g.diffuse_color = sum(colors) / len(colors)  # Average recorded colors [S1]
            g.opacity = 1.0  # Set opacity to 1 [S1]
            g.specular_color = 0.0  # Set specular to 0 [S1]
    return G

def render_scene(active_gaussians):
    # Standard differentiable rasterization of Gaussians [G]
    pass

def compute_alpha_mask(active_gaussians):
    # Generate alpha mask for uncovered pixels [G]
    pass

def get_camera_ray(u, v):
    # Compute ray origin and direction for pixel (u, v) [G]
    pass

def intersect_ray_gaussian(ray_origin, ray_dir, gaussian):
    # Standard ray-Gaussian intersection returning t or None [G]
    pass
```

**Edge Cases and Pitfalls:**
*   **Precision:** The assignment of colors to the "first Gaussian kernel encountered" requires accurate ray-Gaussian intersection tests [S1].
*   **Specular Artifacts:** Failing to set specular color to 0 may result in incorrect highlights on the inpainted surface, as the generative model only provides diffuse texture [S1].
*   **Hallucination:** Generative inpainting may hallucinate details not present in the 3D structure. Constraining Gaussian movement prevents this hallucination from corrupting the 3D geometry, allowing safe use of 2D inpainting [S2].

## Subtopics

### 3D Inpainting Pipeline
A sequential pipeline designed to fill occluded or missing regions in rendered novel views while maintaining 3D consistency [S2]. Unlike the single-view GSP method, this approach leverages the constraint that Gaussians do not hallucinate details in occluded areas, allowing the use of state-of-the-art 2D inpainting tools like Stable Diffusion [S2]. It involves rendering a view with holes, inpainting the texture, estimating monocular depth, and using Poisson blending to integrate the depth gradient into the rendered depth before re-projecting Gaussians [S2]. This process is repeated across multiple novel views until the scene is fully 3D consistent and hole-free [S2].

## Operating characteristics
*   **Time Complexity:** Depends on the chosen inpainting model [G]. The ray tracing and color aggregation steps are linear with respect to the number of pixels in the masked region and the number of displaced Gaussians [G].
*   **Memory Complexity:** Requires storing the inpainted image and temporary ray buffers [G]. No significant additional memory overhead for the Gaussian structure itself, as properties are updated in place [G].
*   **Performance:** Effectively eliminates black smudges and dirty textures caused by displaced objects [S1]. It ameliorates issues that vanilla 3DGS cannot recover from input images [S1].
*   **Strengths:** Simple to implement as a post-processing or auxiliary step; leverages mature 2D generative models; does not require modifying the core differentiable rendering engine [S1, S2].
*   **Limitations:** The inpainted texture is 2D and relies on generative models to fill unseen regions [S1, S2].
*   **When to use:** When objects in the scene undergo significant displacement, exposing previously occluded background or unseen surfaces [S1].

## Background
The method was introduced in "Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering" (2025) by Law et al. [S1]. It addresses a specific failure mode of 3D Gaussian Splatting where dynamic objects leave visual artifacts when they move [S1]. The technique utilizes LaMa [61] for fast inpainting [S1]. A variant using Stable Diffusion and depth consistency was later proposed in "CoherentGS: Sparse Novel View Synthesis with Coherent 3D Gaussians" (2025) [S2].

## Sources
[S1] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29
[S2] CoherentGS: Sparse Novel View Synthesis with Coherent 3D Gaussians, https://doi.org/10.1007/978-3-031-73404-5_2, fetched 2026-10-27
