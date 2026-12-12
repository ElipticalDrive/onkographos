# Ref-Gaussian Deferred Surfel Rendering with Split-Sum IBL

Also called: Ref-Gaussian, Ref-Gaussian on iOS

## Overview
Ref-Gaussian is a physically based rendering (PBR) method for novel view synthesis, geometry, materials, and lighting reconstruction of reflective objects using 2D Gaussian primitives [S1, unofficial]. It solves the problem of blurring reflective details and inaccurate material representation inherent in per-Gaussian shading by employing a deferred surfel rendering pipeline with split-sum image-based lighting (IBL) [S2, unofficial]. Unlike sibling methods that use simplified shading functions or integrated diffuse lighting, Ref-Gaussian decomposes splats into PBR materials (albedo, normal, roughness, reflectance) and computes lighting via a deferred pipeline, using spherical harmonics for diffuse fitting and prefiltered environment maps for specular reflections [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A `.ply` file containing 2D Gaussian splats with attributes: position, covariance (geometry), normal, roughness, reflectance (specular strength), and albedo (diffuse color) [S1, S2, unofficial]. An HDR environment map (equirectangular or cubemap) for lighting [S2, unofficial].
*   **Outputs:** A rendered image with physically based reflections and diffuse lighting [S1, S2, unofficial].

**Data Structures:**
*   **Gaussian Attributes:** Each Gaussian stores: `position` (3D vector), `covariance` (3x3 matrix or equivalent 6D vector for 2D Gaussian), `normal` (3D unit vector), `roughness` (scalar, 0.0–1.0), `reflectance` (scalar, 0.0–1.0), `albedo` (3D vector) [S1, S2, unofficial]. Material attributes are trainable during the second stage [S1, unofficial].
*   **G-Buffer:** Stores per-splat material data (normal, roughness, reflectance, albedo) and depth for deferred shading [S2, unofficial].
*   **IBL Pre-computation:** Prefiltered environment map mipmapped by roughness for specular reflections [S2, unofficial]. Irradiance map for diffuse reflections [S2, unofficial]. BRDF LUT for the Fresnel-G term approximation [S2, unofficial].

**Numbered Steps:**
1.  **Initialization (Stage 1):** Perform per-Gaussian rendering for 18,000 steps as an initial stage [S1, unofficial]. This stage establishes basic geometry and color using standard 3D Gaussian Splatting techniques but with 2D Gaussian primitives for precise surface representation [S1, unofficial].
2.  **Reset and Material Training (Stage 2):** Reset all color and material attributes, retaining only the geometry (position and covariance) of the Gaussians [S1, unofficial]. Train material attributes (metallic, roughness, albedo) with a learning rate of 0.005 [S1, unofficial]. Train the environment map with a learning rate of 0.01 [S1, unofficial]. Initial roughness is set to 0.1 [S1, unofficial]. Initial metallic is adopted from 3DGS-DR [S1, unofficial].
3.  **Material-Aware Normal Propagation:** Conduct normal propagation specifically for Gaussians with metallic $\ge 0.02$ and roughness $\le 0.1$ [S1, unofficial]. This addresses geometric collapse on smooth surfaces by propagating normal information from high-metallic/low-roughness Gaussians to adjacent ones [S1, unofficial].
4.  **IBL Pre-computation:** Generate a prefiltered environment map for specular reflections, mipmapped by roughness [S2, unofficial]. Generate an irradiance map for diffuse reflections [S2, unofficial]. Generate a BRDF LUT [S2, unofficial]. Ref-Gaussian uses spherical harmonics for diffuse lighting fitting instead of integrating the irradiance map, as it offers better fitting capability [S1, unofficial].
5.  **Deferred Rendering Pipeline:** Render splats to a G-buffer, storing depth, normal, roughness, reflectance, and albedo [S2, unofficial]. Ensure material buffers are sorted in parallel with position buffers to avoid misalignment [S2, unofficial]. For each pixel, compute the final color using the split-sum IBL approach [S2, unofficial].
6.  **Loss Function (Training):** The objective loss function is $L = L_c + \lambda_n L_n + \lambda_{smooth} L_{smooth}$ [S1, unofficial]. $L_c = (1 - \lambda)L_1 + \lambda L_{D-SSIM}$ is the RGB reconstruction loss with $\lambda = 0.2$ [S1, unofficial]. Normal consistency loss is $L_n = 1 - \tilde{N}^T N$ with $\lambda_n = 0.05$ [S1, unofficial]. Edge-aware normal smoothness loss is $L_{smooth} = \|\nabla N\| \exp(-\|\nabla C_{gt}\|)$ with $\lambda_{smooth} = 1.0$ [S1, unofficial].
7.  **Mesh Extraction:** Periodically extract the object's surface mesh at 3000-step intervals for geometry evaluation [S1, unofficial].

**Formulas:**
*   Base specular reflectivity: $F_0 = 0.04 \times (1 - \text{reflectance}) + \text{albedo} \times \text{reflectance}$ [S2, unofficial].
*   Specular term: $\text{specular} = \text{prefiltered}(\text{reflect}(V, N), \text{roughness}) \times (F_0 \cdot fg.x + fg.y)$ [S2, unofficial].
*   Final color: $\text{final} = (1 - \text{reflectance}) \times \text{base\_color} + \text{specular}$ [S2, unofficial].
*   Objective loss: $L = L_c + \lambda_n L_n + \lambda_{smooth} L_{smooth}$ [S1, unofficial].
*   RGB reconstruction loss: $L_c = (1 - \lambda)L_1 + \lambda L_{D-SSIM}$ [S1, unofficial].
*   Normal consistency loss: $L_n = 1 - \tilde{N}^T N$ [S1, unofficial].
*   Edge-aware normal smoothness loss: $L_{smooth} = \|\nabla N\| \exp(-\|\nabla C_{gt}\|)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_ref_gaussian_shading(albedo, reflectance, roughness, normal, view_dir, env_map_prefiltered, brdf_lut):
    # 1. Compute Base Specular Reflectivity (F0)
    f0 = 0.04 * (1.0 - reflectance) + albedo * reflectance

    # 2. Compute Specular Reflection
    reflection_dir = reflect(view_dir, normal)
    # Sample prefiltered environment map based on reflection direction and roughness
    prefiltered_color = sample_prefiltered_env_map(env_map_prefiltered, reflection_dir, roughness)
    # Sample BRDF LUT for the Fresnel-G term approximation
    fg = sample_brdf_lut(brdf_lut, f0, roughness)
    # Specular = prefiltered * (F0 * fg.x + fg.y)
    specular = prefiltered_color * (f0 * fg.x + fg.y)

    # 3. Compute Final Color
    # Diffuse is base_color directly (no irradiance multiplication)
    final_color = (1.0 - reflectance) * albedo + specular
    return final_color

def sample_prefiltered_env_map(env_map, direction, roughness):
    # Standard texture sampling: roughness maps to mip level
    mip_level = int(roughness * (env_map.num_mips - 1))
    return env_map.sample(direction, mip_level)

def sample_brdf_lut(brdf_lut, f0, roughness):
    # Standard 2D LUT sampling with (f0, roughness) coordinates
    return brdf_lut.sample(f0, roughness)

def train_ref_gaussian_stage2(gaussians, env_map, lr_material, lr_env):
    # Reset material attributes, keep geometry
    for g in gaussians:
        g.normal = None
        g.roughness = 0.1
        g.reflectance = None
        g.albedo = None

    # Material-aware normal propagation for metallic >= 0.02 and roughness <= 0.1
    for g in gaussians:
        if g.metallic >= 0.02 and g.roughness <= 0.1:
            # Propagate normals from high-metallic/low-roughness Gaussians to adjacent ones
            # (Standard normal propagation algorithm)
            pass

    # Optimization loop
    for step in range(40000):
        # Render splats to G-buffer (depth, normal, roughness, reflectance, albedo)
        # (Standard deferred rasterization to tile memory)
        pass
        # Compute loss: L = Lc + lambda_n * Ln + lambda_smooth * Lsmooth
        # (Standard differentiable rendering loss computation)
        pass
        # Backpropagate and update materials and environment map
        # (Standard gradient descent update)
        pass
        # Periodic mesh extraction
        if step % 3000 == 0:
            # Extract surface mesh from Gaussian geometry
            # (Standard marching cubes or similar mesh extraction)
            pass
```

**Parameters:**
*   Learning rate for material attributes (metallic, roughness, albedo): 0.005 [S1, unofficial].
*   Learning rate for environment map: 0.01 [S1, unofficial].
*   Balancing weight for RGB reconstruction loss ($\lambda$): 0.2 [S1, unofficial].
*   Weight for normal consistency loss ($\lambda_n$): 0.05 [S1, unofficial].
*   Weight for normal smoothness loss ($\lambda_{smooth}$): 1.0 [S1, unofficial].
*   Initial roughness: 0.1 [S1, unofficial].
*   Initial metallic: From 3DGS-DR (value not explicitly stated) [S1, unofficial].
*   Roughness effect: Low roughness (~0.2 for cars) results in blurry reflections; high roughness results in diffuse-like specular [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Normal Map Noise:** If splats are sorted (e.g., by Morton code) but the material buffer is not sorted in parallel, normals become misaligned with positions, causing rainbow noise. Fix: Apply the same sort indices to the material buffer [S2, unofficial].
*   **Incorrect Diffuse Lighting:** Do not multiply albedo by the irradiance map for diffuse color. Ref-Gaussian uses `base_color` directly for diffuse. Only specular is computed from the environment map [S2, unofficial].
*   **Coordinate System Mismatch:** If scene data is Z-up (Blender) but viewer assumes Y-up, objects appear rotated 90 degrees. Fix: Apply a -90° rotation around the X-axis to the camera/view matrix and adjust environment map sampling directions [S2, unofficial].
*   **Stale Binary Execution:** On iOS, if build fails due to type errors, the device may run an old binary. Always check build success for the target platform [S2, unofficial].
*   **Geometric Collapse:** Smooth surfaces are prone to geometric collapse; material-aware normal propagation addresses this [S1, unofficial].
*   **Blurring:** Per-Gaussian rendering causes reflective details to become noticeably more blurred; deferred rendering is used to mitigate this [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training consists of two stages: 18,000 steps for initial per-Gaussian rendering and 40,000 steps for deferred rendering training [S1, unofficial].
*   **Memory Complexity:** Requires storage for Gaussian attributes (position, covariance, normal, roughness, reflectance, albedo) and pre-computed IBL data (prefiltered env map, irradiance map, BRDF LUT) [S1, S2, unofficial].
*   **Measured Performance:** On the Shiny Blender dataset, Ref-Gaussian achieves PSNR 30.33, SSIM 0.958, LPIPS 0.049 [S1, unofficial]. MAE 2.15, Normal SSIM 0.954, Normal LPIPS 0.0511, Envmap LPIPS 0.4431, Training time 0.58h, FPS 122 [S1, unofficial].
*   **Scaling:** Supports real-time rendering (122 FPS on NVIDIA A6000) [S1, unofficial].
*   **Strengths:** Physically based rendering with spherical harmonics for diffuse lighting, precise geometric representation using 2D Gaussian primitives, and mitigation of reflective detail blurring via deferred rendering [S1, S2, unofficial].
*   **Limitations:** Per-Gaussian rendering can blur reflective details if not deferred [S1, unofficial]. Requires careful handling of coordinate systems and buffer sorting [S2, unofficial].
*   **When to Use:** For novel view synthesis of reflective objects, geometry, materials, and lighting reconstruction [S1, unofficial].
*   **When Not to Use:** For non-reflective scenes where PBR is unnecessary, or when real-time performance on low-end hardware is critical without deferred rendering overhead [S1, S2, unofficial].

## Background
Ref-Gaussian was introduced in the paper "Reflective Gaussian Splatting" [S1, unofficial]. It builds on 2D Gaussian Splatting (2DGS) [S1, unofficial] and addresses limitations in representing reflective surfaces. The method uses physically based rendering (PBR) with spherical harmonics for diffuse lighting, contrasting with 3DGS-DR's simplified shading function [S1, unofficial]. It is used on datasets like Shiny Blender, Glossy Synthetic, and Ref-Real [S1, unofficial]. Experiments were conducted on a single NVIDIA A6000 GPU [S1, unofficial]. The method has also been implemented for real-time rendering on iOS using Metal [S2, unofficial].

## Sources
[S1] Reflective Gaussian Splatting, https://doi.org/10.48550/arxiv.2412.19282, fetched 2026-10-26 (unofficial)
[S2] iPhoneで Gaussian Splatting モデルの反射をリアルタイムで更新する, https://qiita.com/john-rocky/items/3c452476e66bdc29c290, fetched 2026-10-29 (unofficial)
