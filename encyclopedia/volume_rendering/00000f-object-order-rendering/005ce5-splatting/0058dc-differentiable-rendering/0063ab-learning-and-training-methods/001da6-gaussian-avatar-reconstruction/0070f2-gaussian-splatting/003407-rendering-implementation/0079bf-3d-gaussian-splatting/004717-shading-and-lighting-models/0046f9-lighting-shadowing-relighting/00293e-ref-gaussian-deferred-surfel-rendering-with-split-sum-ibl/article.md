# Ref-Gaussian Deferred Surfel Rendering with Split-Sum IBL

Also called: Ref-Gaussian, Ref-Gaussian on iOS

## Overview
Ref-Gaussian is a physically based rendering (PBR) method for novel view synthesis and relighting of reflective objects using 2D Gaussian primitives [S1, S2, unofficial]. It solves the problem of blurred reflective details and inaccurate material representation inherent in per-Gaussian shading by employing a deferred surfel rendering pipeline [S1, unofficial]. Unlike sibling methods that use simplified shading functions or integrated diffuse lighting, Ref-Gaussian decouples geometry from material attributes, accumulating PBR parameters (normal, roughness, reflectance, albedo) in a G-buffer before computing lighting via split-sum environment map integration [S1, S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   3D Gaussian primitives defined by mean position $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$ (or scale/orientation), and opacity $o$ [Parent].
*   Per-splat material attributes: normal $\mathbf{N}$, roughness $r$, reflectance $R$ (specular strength), and albedo/base color $\mathbf{C}_{base}$ [S1, S2, unofficial].
*   High Dynamic Range (HDR) environment map for illumination [S2, unofficial].

**Outputs:**
*   Final pixel color $\mathbf{C}_{final}$ [S2, unofficial].

### Data Structures
The method relies on two primary buffers during the deferred shading pass:
1.  **Splat Buffer:** Contains sorted 2D Gaussian splats. Each entry includes screen-space position, projected covariance, opacity, and material attributes ($\mathbf{N}, r, R, \mathbf{C}_{base}$) [S1, S2, unofficial].
2.  **G-Buffer:** A tile-based memory structure storing per-pixel accumulated material attributes [S2, unofficial]. Fields typically include:
    *   Normal $\mathbf{N}$ (accumulated via alpha-weighted blending) [S1, S2, unofficial].
    *   Roughness $r$ (accumulated via alpha-weighted blending) [S2, unofficial].
    *   Reflectance $R$ (accumulated via alpha-weighted blending) [S2, unofficial].
    *   Base Color $\mathbf{C}_{base}$ (accumulated via alpha-weighted blending) [S2, unofficial].

*Note: The Splat Buffer and Material Buffers must be sorted in parallel using the same indices (e.g., Morton code) to prevent attribute misalignment [S2, unofficial].*

### Pre-computation (IBL Setup)
Before rendering, the HDR environment map is processed into three textures [S2, unofficial]:
1.  **Prefiltered Environment Map:** A mipmapped map where each level corresponds to a specific roughness, representing specular reflections [S2, unofficial].
2.  **Irradiance Map:** A blurred version of the environment map representing diffuse lighting [S2, unofficial].
3.  **BRDF LUT:** A 2D lookup table encoding the Fresnel-Schlick approximation and geometric term, indexed by roughness and the dot product of the normal and view direction [S2, unofficial].

### Rendering Pipeline Steps
1.  **Rasterization:** Project 3D Gaussians to screen space. Compute the 2D covariance $\boldsymbol{\Sigma}_{2D}$ using the Jacobian of the projection [Parent]. Rasterize each Gaussian as an elliptical splat [Parent].
2.  **G-Buffer Accumulation:** For each pixel covered by a splat, accumulate material attributes using alpha-weighted blending. Let $\alpha$ be the splat's alpha and $T$ be the current transmittance. Update the G-buffer values $\mathbf{V}$ (where $\mathbf{V}$ is $\mathbf{N}, r, R,$ or $\mathbf{C}_{base}$) as:
    $$
    \mathbf{V}_{new} = \mathbf{V}_{old} + (\mathbf{V}_{splat} - \mathbf{V}_{old}) \cdot \alpha \cdot T
    $$
    Update transmittance: $T_{new} = T_{old} \cdot (1 - \alpha)$ [Parent, S2].
3.  **Shading (Split-Sum IBL):** For each pixel, retrieve the accumulated G-buffer values ($\mathbf{N}, r, R, \mathbf{C}_{base}$) and compute the final color [S2, unofficial]:
    *   Compute base specular reflectivity $F_0$:
        $$
        F_0 = 0.04 \cdot (1 - R) + \mathbf{C}_{base} \cdot R
        $$
        where $R$ is the learned reflectance and $\mathbf{C}_{base}$ is the albedo [S2, unofficial].
    *   Compute the specular term:
        $$
        \mathbf{C}_{specular} = \text{Prefiltered}(\text{Reflect}(\mathbf{V}, \mathbf{N}), r) \cdot (F_0 \cdot \mathbf{fg}.x + \mathbf{fg}.y)
        $$
        where $\mathbf{V}$ is the view direction, $\text{Reflect}(\mathbf{V}, \mathbf{N})$ is the reflection vector, $\text{Prefiltered}(\cdot, r)$ samples the prefiltered environment map at the mip level corresponding to roughness $r$, and $\mathbf{fg} = \text{BRDF\_LUT}(r, \mathbf{N} \cdot \mathbf{V})$ [S2, unofficial].
    *   Compute the final color:
        $$
        \mathbf{C}_{final} = (1 - R) \cdot \mathbf{C}_{base} + \mathbf{C}_{specular}
        $$
        Note: The diffuse component is simply the base color scaled by $(1-R)$; it does **not** multiply the irradiance map [S2, unofficial].

### Training Procedure
Ref-Gaussian training consists of two stages [S1, unofficial]:
1.  **Initial Stage (18,000 steps):** Per-Gaussian rendering to establish geometry. Color and material attributes are reset after this stage, retaining only geometry [S1, unofficial].
2.  **Deferred Rendering Stage (~40,000 steps):** Training with the deferred pipeline. Material attributes (metallic, roughness, albedo) are trainable [S1, unofficial].

**Loss Function:**
$$
\mathcal{L} = \mathcal{L}_c + \lambda_n \mathcal{L}_n + \lambda_{smooth} \mathcal{L}_{smooth}
$$
*   $\mathcal{L}_c = (1 - \lambda)\mathcal{L}_1 + \lambda \mathcal{L}_{D-SSIM}$: RGB reconstruction loss [S1, unofficial].
*   $\mathcal{L}_n = 1 - \tilde{\mathbf{N}}^T \mathbf{N}$: Normal consistency loss, aligning rendered normal $\mathbf{N}$ (from G-buffer) with surface normal $\tilde{\mathbf{N}}$ (from depth map) [S1, unofficial].
*   $\mathcal{L}_{smooth} = \|\nabla \mathbf{N}\| \exp(-\|\nabla \mathbf{C}_{gt}\|)$: Edge-aware normal smoothness loss [S1, unofficial].

**Parameters:**
*   Learning rate for material attributes: 0.005 [S1, unofficial].
*   Learning rate for environment map: 0.01 [S1, unofficial].
*   $\lambda$ (RGB balancing): 0.2 [S1, unofficial].
*   $\lambda_n$ (Normal consistency): 0.05 [S1, unofficial].
*   $\lambda_{smooth}$ (Normal smoothness): 1.0 [S1, unofficial].
*   Initial roughness: 0.1 [S1, unofficial].
*   Initial metallic: Adopted from 3DGS-DR [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_ref_gaussian(splats, camera, env_map):
    """
    splats: List of Gaussian primitives with attributes [pos, cov, alpha, N, roughness, reflectance, albedo]
    camera: Camera parameters (view, projection matrices)
    env_map: HDR environment map
    """
    # 1. Pre-compute IBL textures (done once or when env_map changes)
    prefiltered_map = prefilter_environment_map(env_map)
    irradiance_map = compute_irradiance_map(env_map)
    brdf_lut = compute_brdf_lut()
    
    # 2. Sort splats for cache locality (e.g., Morton code)
    # IMPORTANT: Sort all attribute buffers using the same indices
    sorted_indices = sort_splats_by_morton(splats)
    splats = reorder(splats, sorted_indices)
    
    # 3. Rasterize and Accumulate G-Buffer
    g_buffer = initialize_g_buffer()
    for splat in splats:
        # Project Gaussian to screen space
        screen_pos, cov_2d, alpha = project_gaussian(splat, camera)
        
        # Rasterize elliptical splat
        for pixel in pixels_covered_by_splat(screen_pos, cov_2d):
            # Alpha-weighted blending for material attributes
            # N, roughness, reflectance, albedo are accumulated
            accumulate_g_buffer(g_buffer, pixel, splat.N, splat.roughness, 
                                splat.reflectance, splat.albedo, alpha)
            
    # 4. Shading Pass
    final_image = empty_image()
    for pixel in image_pixels:
        N = g_buffer[pixel].N
        roughness = g_buffer[pixel].roughness
        reflectance = g_buffer[pixel].reflectance
        albedo = g_buffer[pixel].albedo
        
        # Compute F0
        F0 = 0.04 * (1 - reflectance) + albedo * reflectance
        
        # Compute Specular
        V = get_view_direction(pixel, camera)
        R_vec = reflect(V, N)
        # Sample prefiltered map based on roughness
        prefiltered_sample = sample_prefiltered(prefiltered_map, R_vec, roughness)
        # Sample BRDF LUT
        fg = sample_brdf_lut(brdf_lut, roughness, dot(N, V))
        specular = prefiltered_sample * (F0 * fg.x + fg.y)
        
        # Compute Final Color
        # Diffuse is just base_color * (1 - reflectance)
        final_color = (1 - reflectance) * albedo + specular
        final_image[pixel] = final_color
        
    return final_image
```

### Edge Cases and Pitfalls
*   **Normal Map Noise:** If splats are sorted for cache locality but the material buffer (containing normals) is not sorted in parallel, normals become misaligned with positions, causing rainbow noise [S2, unofficial]. Fix: Apply the same sort indices to the material buffer [S2, unofficial].
*   **Incorrect Diffuse Lighting:** Do not multiply albedo by the irradiance map for diffuse color. Ref-Gaussian uses `base_color` directly for diffuse [S2, unofficial].
*   **Coordinate System Mismatch:** Scene data may be Z-up (e.g., Blender) while the viewer assumes Y-up. This causes objects to appear rotated 90 degrees. Fix: Apply a -90° rotation around the X-axis to the camera/view matrix and adjust environment map sampling directions [S2, unofficial].
*   **Geometric Collapse:** Smooth surfaces are prone to geometric collapse. Material-aware normal propagation is used for Gaussians with metallic $\ge$ 0.02 and roughness $\le$ 0.1 to mitigate this [S1, unofficial].
*   **Stale Binary on iOS:** If iOS build fails due to type errors (e.g., Float16 bitPattern mismatch between arm64 and x86_64 simulator), the device may run an old binary. Always check build success for the target platform [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Real-time rendering is achieved. On a single NVIDIA A6000 GPU, Ref-Gaussian achieves 122 FPS on the Shiny Blender dataset [S1, unofficial]. Training time is approximately 0.58 hours on the same dataset [S1, unofficial].
*   **Memory Complexity:** Requires storage for per-Gaussian material attributes (normal, roughness, reflectance, albedo) and pre-computed IBL textures (prefiltered map, irradiance map, BRDF LUT) [S1, S2, unofficial].
*   **Strengths:** Physically based rendering with spherical harmonics for better fitting capability than integrated diffuse lighting [S1, unofficial]. Deferred rendering mitigates blurring of reflective details compared to per-Gaussian shading [S1, unofficial]. High quality metrics (PSNR 30.33, SSIM 0.958 on Shiny Blender) [S1, unofficial].
*   **Limitations:** Requires two-stage training [S1, unofficial]. Sensitive to normal map synchronization [S2, unofficial].
*   **When to use:** Novel view synthesis and relighting of reflective objects where physical material accuracy is required [S1, S2, unofficial].
*   **When not to use:** Non-reflective scenes where PBR overhead is unnecessary, or when real-time performance on low-end hardware is critical without deferred shading optimization [S1, S2, unofficial].

## Background
Ref-Gaussian was introduced in the paper "Reflective Gaussian Splatting" [S1, unofficial]. It builds on 3D Gaussian Splatting and 2D Gaussian Splatting (2DGS) [S1, unofficial]. The method was adapted for real-time rendering on iOS using Metal, as documented in a technical implementation guide [S2, unofficial]. It addresses limitations of previous methods like 3DGS-DR, which use simplified shading functions [S1, unofficial].

## Sources
[S1] Reflective Gaussian Splatting, https://doi.org/10.48550/arxiv.2412.19282, fetched 2026-10-26 (unofficial)
[S2] iPhoneで Gaussian Splatting モデルの反射をリアルタイムで更新する, https://qiita.com/john-rocky/items/3c452476e66bdc29c290, fetched 2026-10-29 (unofficial)
