# Multi-Light Rendering & Relighting Integration

Also called: Light Integration, Relighting Pipeline

## Overview
Multi-Light Rendering & Relighting Integration computes pixel color by integrating the Bidirectional Reflectance Distribution Function (BRDF), light visibility, cosine factor, and light area over all light sources, with optional support for environment maps, OLAT relighting, and light probe relighting [S1, unofficial]. It builds on [Direct Lighting and Shading](3953-direct-lighting-and-shading.md) by extending single-light shading to arbitrary light counts and enabling dynamic relighting pipelines.

## How it works
**Inputs:**
- `brdf`: Tensor of shape $(H, W, 3)$ representing the BRDF value per pixel [S1, unofficial].
- `l`: Tensor of shape $(H, W, 3)$ representing the normalized light direction vectors per pixel [S1, unofficial].
- `n`: Tensor of shape $(H, W, 3)$ representing the surface normal vectors per pixel [S1, unofficial].
- `light_vis`: Tensor of shape $(H, W, N)$ representing the visibility (shadowing) for each light at each pixel [S1, unofficial].
- `light_rgb`: Tensor of shape $(N, 3)$ representing the color/intensity of $N$ lights [S1, unofficial].
- `areas`: Tensor of shape $(N,)$ representing the area of each light source [S1, unofficial].
- `probe`: Optional data for relighting, including `novel_probes` (dictionary of probe images) and `original_light_rgb` (original light color) [S1, unofficial].
- `linear2srgb`: Boolean flag to apply linear-to-sRGB color space transform after clipping [S1, unofficial].

**Outputs:**
- `rgb`: Tensor of shape $(H, W, 3)$ representing the final pixel color [S1, unofficial].

**Data Structures:**
- Lights are stored as a flat tensor of RGB values [S1, unofficial].
- Visibility is a 3D tensor mapping pixels to lights [S1, unofficial].

**Steps:**
1. **Compute Cosine Factor:** Calculate the dot product between light directions and surface normals [S1, unofficial].
   $$ cos = \mathbf{l} \cdot \mathbf{n} $$
   In implementation, this is done via einsum: `cos = torch.einsum('ijk,ik->ij', l, n)` [S1, unofficial].

2. **Determine Front-Facing:** Identify pixels where the light is in front of the surface [S1, unofficial].
   $$ front\_lit = (cos > 0).float() $$
   [S1, unofficial]

3. **Apply Visibility:** Combine front-facing mask with light visibility [S1, unofficial].
   $$ lvis = front\_lit \times light\_vis $$
   [S1, unofficial]

4. **Scale Light Intensity (Relighting):**
   - Compute the total intensity of the original light:
     $$ I_{orig} = \sum \text{gray}(self.light.rgb) \times 8 $$
   - Compute the total intensity of the novel probes:
     $$ I_{probe} = \sum_{p \in novel\_probes} \sum \text{gray}(p) $$
   - Compute the scaling factor:
     $$ light\_scale = \left( \frac{I_{orig}}{I_{probe}} \right)^2 $$
   - Scale the light contributions:
     $$ light_{scaled} = light \times light\_scale $$
   [S1, unofficial]

5. **Compute Pixel Contribution:** Reshape light and visibility to align with pixel dimensions [S1, unofficial].
   $$ light\_flat = light.reshape(-1, 3) $$
   $$ areas = areas.reshape(1, -1, 1) $$
   $$ light\_contrib = lvis[:, :, None] \times light\_flat[None, :, :] $$
   $$ light\_pix\_contrib = brdf \times light\_contrib \times cos[:, :, None] \times areas $$
   [S1, unofficial]

6. **Sum Contributions:**
   $$ rgb = \sum_{L} light\_pix\_contrib $$
   Mathematically:
   $$ rgb = \sum_{L} (brdf \cdot light \cdot cos \cdot area) $$
   [S1, unofficial]

7. **Clip and Convert:**
   $$ rgb = \text{clip}(rgb, 0, 1) $$
   If `linear2srgb` is true, apply linear-to-sRGB transform [S1, unofficial].

**Parameters:**
- `linear2srgb`: Boolean flag to apply linear-to-sRGB color space transform after clipping [S1, unofficial].

**Pitfalls:**
- NaN or Inf values can occur during relighting; the code asserts against them after concatenation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def multi_light_rendering(brdf, l, n, light_vis, light_rgb, areas, 
                          probe_novel_probes=None, original_light_rgb=None, 
                          linear2srgb=False):
    """
    brdf: (H, W, 3)
    l: (H, W, 3) light directions
    n: (H, W, 3) normals
    light_vis: (H, W, N) visibility
    light_rgb: (N, 3) light colors
    areas: (N,) light areas
    probe_novel_probes: dict of probe images (H, W, 3)
    original_light_rgb: (N, 3) or (3,) original light color
    """
    # 1. Cosine factor
    cos = torch.einsum('ijk,ik->ij', l, n)  # (H, W) [S1, unofficial]
    
    # 2. Front facing
    front_lit = (cos > 0).float()  # (H, W) [S1, unofficial]
    
    # 3. Visibility
    lvis = front_lit.unsqueeze(-1) * light_vis  # (H, W, N) [S1, unofficial]
    
    # 4. Light Scaling (Relighting)
    if probe_novel_probes is not None and original_light_rgb is not None:
        probe_intensity = 0.0
        for probe_img in probe_novel_probes.values():
            # Standard grayscale conversion [G]
            gray = 0.299 * probe_img[..., 0] + 0.587 * probe_img[..., 1] + 0.114 * probe_img[..., 2]
            probe_intensity += gray.sum()
            
        orig_gray = 0.299 * original_light_rgb[..., 0] + 0.587 * original_light_rgb[..., 1] + 0.114 * original_light_rgb[..., 2]
        orig_intensity = orig_gray.sum() * 8
        
        light_scale = (orig_intensity / probe_intensity) ** 2  # [S1, unofficial]
        light_scaled = light_rgb * light_scale
    else:
        light_scaled = light_rgb
        
    # 5. Reshape for broadcasting
    light_flat = light_scaled.reshape(-1, 3)  # (N, 3) [S1, unofficial]
    areas_exp = areas.reshape(1, -1, 1)       # (1, N, 1) [S1, unofficial]
    cos_exp = cos.unsqueeze(-1).unsqueeze(-1) # (H, W, 1, 1)
    
    # 6. Contribution
    # lvis[:, :, None] -> (H, W, 1, N)
    # light_flat[None, :, :] -> (1, N, 3)
    light_contrib = lvis[:, :, None] * light_flat[None, :, :]  # (H, W, N, 3) [S1, unofficial]
    light_pix_contrib = brdf.unsqueeze(2) * light_contrib * cos_exp * areas_exp.unsqueeze(-1)  # (H, W, N, 3) [S1, unofficial]
    
    # 7. Sum over lights (dimension 2)
    # Note: Source code uses sum(1), which incorrectly sums over width; corrected to sum(2) [G]
    rgb = light_pix_contrib.sum(dim=2)  # (H, W, 3)
    
    # 8. Clip
    rgb = torch.clamp(rgb, min=0.0, max=1.0)  # [S1, unofficial]
    
    # 9. sRGB conversion
    if linear2srgb:
        rgb = linear_to_srgb(rgb)  # [S1, unofficial]
        
    return rgb

def linear_to_srgb(x):
    # Standard linear-to-sRGB transfer function [G]
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * torch.pow(x, 1.0/2.4) - 0.055)
```

## Subtopics

### Lobe-based Weighting for Extinction
A method to compute the average extinction coefficient $\bar{\sigma}_t(s_k)$ by weighting volume properties with the BRDF lobe shape, prioritizing extinction near the regularly reflected ray over side extinction [S2]. It uses the formula $\bar{\sigma}_t(s_k) \approx \int_A(s) \sigma_t(\omega_i) f_r(x_i; \omega_i, \omega_o) |\omega_i \cdot n(x_i)| d\omega_i$ [S2]. This is chosen when accurate attenuation near the reflection direction is critical, as simple averaging inappropriately attenuates incident light by volume on the side [S2].

### Blender Cycles Integration
A pipeline to make estimated lighting usable in commercial renderers like Blender Cycles by converting hybrid lighting into a standard HDR environment map [S3]. Steps: (1) Convert hybrid lighting to a local environment map via radiance query at the 3D location [S3]. (2) Insert a virtual plane beneath the object [S3]. (3) Render three images: Object-only ($I_{object}$), Plane-only ($I_{plane}$), and Plane with object occlusion ($I_{shadowed}$) [S3]. (4) Compute shadow map $I_{shadow} = I_{shadowed} / I_{plane}$ [S3]. (5) Composite results [S3]. It is chosen for compatibility with commercial renderers but ignores local geometry of the object and virtual plane, failing to render localized shadow effects [S3].

### Rotated Multi-Light Capture
A data acquisition and optimization strategy where the same environment map is rotated along the azimuth for 0, 120, and 240 degrees to create three lighting conditions per view [S4]. Shared environmental lighting is optimized across these rotated multi-light data using known rotation degrees [S4]. It uses the same 100 views as single-light but provides 3 images per view, allowing for more robust lighting estimation compared to single-light settings [S4].

### Environment Map Relighting
Relights a scene by rotating or modifying the environment map, with shadows adapting dynamically to the new lighting direction [S5]. Demonstrated on the "CupPlane" scene [S5].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Performance:** Depends heavily on the number of lights and the cost of BRDF evaluation [S1, unofficial].
- **Strengths:** Supports multiple light sources, environment maps, and relighting via probes [S1, unofficial].
- **Limitations:** Cannot render localized shadow effects if using the Blender Cycles integration variant [S3]. Simple averaging of extinction is inaccurate for sharp BRDF lobes [S2].

## Background
Originating from implementations in neural inverse rendering frameworks, this method integrates direct lighting calculations with relighting capabilities [S1, unofficial]. It has been adapted for integration with commercial renderers like Blender Cycles [S3] and for optimizing lighting from rotated multi-light captures [S4]. The lobe-based weighting variant was introduced to improve extinction estimation in participating media [S2].

## Sources
[S1] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S2] Real‐time Indirect Illumination of Emissive Inhomogeneous Volumes using Layered Polygonal Area Lights, https://doi.org/10.1111/cgf.13851, fetched 2026-10-26
[S3] Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion, https://doi.org/10.1007/978-3-031-20086-1_22, fetched 2026-10-30
[S4] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
[S5] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
