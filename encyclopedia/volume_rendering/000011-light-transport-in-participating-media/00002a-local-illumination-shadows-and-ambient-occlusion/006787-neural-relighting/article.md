# Neural Relighting


## Overview
Neural Relighting methods synthesize novel views of a scene under arbitrary lighting conditions by learning implicit neural representations of scene appearance and light transport [S1, S2]. They decouple scene components such as albedo, shadow, and visibility into distinct neural predictors, enabling dynamic relighting without explicit environment maps or analytical shadow ray casting [G], which distinguishes them from sibling methods like [Direct Lighting and Shading](3953-direct-lighting-and-shading.md) that rely on analytical visibility tests [G].

## Shared principles

## Subtopics

### [Sun-aligned Relighting TensoRF](12275-sun-aligned-relighting-tensorf.md)
Sun-aligned Relighting TensoRF (SR-TensoRF) is a method for outdoor scene relighting and novel view synthesis that eliminates the need for environment maps by using the sun direction as a direct input for shadow generation. It builds on [Local illumination, shadows and ambient occlusion](34-local-illumination-shadows-and-ambient-occlusion.md) by decomposing the synthesis process into albedo, shadow, and tone components, leveraging TensoRF's efficiency. Unlike NeRF-OSR, which relies on environment maps, SR-TensoRF uses sun direction input, simplifying inference and allowing dynamic shadow generation based on time and location.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_box_intersection(origin, direction, box_min, box_max):
    """Compute intersection of ray with axis-aligned bounding box."""
    t_min = (box_min - origin) / direction
    t_max = (box_max - origin) / direction
    t_enter = max(min(t_min), min(t_max))
    t_exit = min(max(t_min), max(t_max))
    if t_enter > t_exit:
        return None
    return origin + direction * t_enter

def bilinear_interpolate(grid, point):
    """Bilinear interpolation on a 2D grid."""
    x, y = point
    x0, y0 = int(x), int(y)
    x1, y1 = x0 + 1, y0 + 1
    dx, dy = x - x0, y - y0
    g00 = grid[y0, x0]
    g01 = grid[y0, x1]
    g10 = grid[y1, x0]
    g11 = grid[y1, x1]
    top = g00 * (1 - dx) + g01 * dx
    bottom = g10 * (1 - dx) + g11 * dx
    return top * (1 - dy) + bottom * dy

def volume_render_ray(origin, direction, num_samples, latent_vector, sun_direction, 
                      G_sigma, G_albedo, G_shadow, G_cubemap, 
                      M_albedo, M_shadow, M_cubemap):
    """Render a single ray using SR-TensoRF."""
    # Ray marching parameters
    t_near, t_far = 0.0, 1.0
    points = origin + direction * (t_near + (t_far - t_near) * torch.linspace(0, 1, num_samples))
    deltas = torch.diff(torch.cat([torch.tensor([t_near]), torch.linspace(t_near, t_far, num_samples)]))
    
    accumulated_transmittance = 1.0
    accumulated_color = torch.zeros(3)
    
    for i in range(num_samples):
        x = points[i]
        # Tensor lookup (simplified grid interpolation for TensoRF features)
        sigma_feat = G_sigma[x]
        albedo_feat = G_albedo[x]
        shadow_feat = G_shadow[x]
        
        # Compute per-sample properties
        sigma = sigma_feat
        c = M_albedo(albedo_feat, latent_vector, direction)
        s = torch.sigmoid(M_shadow(shadow_feat, sun_direction))
        
        # Volume rendering weights
        alpha = 1.0 - torch.exp(-sigma * deltas[i])
        w_i = accumulated_transmittance * alpha
        accumulated_color += w_i * c
        accumulated_transmittance *= (1.0 - alpha)
        
    # Cubemap background blending
    cubemap_point = ray_box_intersection(origin, direction, torch.tensor([-1.0, -1.0, -1.0]), torch.tensor([1.0, 1.0, 1.0]))
    if cubemap_point is not None:
        # Note: Face selection for the 6 cubemap tensors is omitted for brevity
        G_c = bilinear_interpolate(G_cubemap, cubemap_point[:2])
        b = M_cubemap(G_c, sun_direction)
        final_color = accumulated_color + (1.0 - accumulated_transmittance) * b
    else:
        final_color = accumulated_color
        
    return final_color
```

### [Neural Reflectance and Visibility Fields](22509-neural-reflectance-and-visibility-fields.md)
Neural Reflectance and Visibility Fields (NRF) is a method for novel view synthesis and relighting that decouples scene geometry, material reflectance, and light transport into distinct neural representations. It solves the problem of recovering a relighting model from images with pronounced shadows and self-occlusion by training a Multi-Layer Perceptron (MLP) to approximate light source visibility for any 3D position and incident light direction. Unlike standard NeRF which renders radiance directly, NRF separates the visibility component, enabling efficient recovery of scene appearance under varying lighting conditions.

### RelightNet Baseline
- [S1] A single-image based relighting framework used to produce intrinsic decomposition results, including shading and albedo.

### Neural Lighting Estimation for AR
- [S2] A technique for AR that infers ambient lighting from monocular images in real-time to render synthetic content with photometric accuracy relative to the physical world.
- [S2] Infer ambient lighting from monocular images in real-time, typically by predicting Spherical Harmonics (SH) coefficients.
- [S2] Apply the estimated ambient lighting to render synthetic content.
- [S2] Render cast shadows and specular highlights of virtual objects with perfect photometric accuracy relative to the physical world.
- [S2] Lighting Representation: Spherical Harmonics (SH) coefficients.
- [S2] Referenced in [12, 16].

### Neural Direct-Illumination Renderer
- [S3, unofficial] Renderer that renders direct illumination images of any geometric shape with opaque materials under distant lighting.
- [S3, unofficial] 1. Input screen-space buffer (material, geometric shape, and lighting) into CNN network.
- [S3, unofficial] 2. CNN learns mapping from pixel buffer to rendered image.
- [S3, unofficial] 3. NDR predicts shadow map.
- [S3, unofficial] 4. Combine shadow map with irradiance map to render image.
- [S3, unofficial] Screen-space buffer inputs: Material, Geometric shape, Lighting. Outputs: Shadow map, Irradiance map, Rendered image.

### Multi-Light Reconstruction Benefits
- [S4] Multi-light input enables more accurate reconstructions of lighting compared to single-light input.
- [S4] Single-light novel view synthesis results are slightly better than multi-light results because the single-light model is specifically trained on and can overfit to the same single lighting.
- [S4] Multi-light models achieve better reconstruction and rendering quality under novel lighting conditions compared to single-light models.
- [S4] Multi-light reconstruction recovers more details in normal maps and better shading- and artifact-free albedo maps.
- [S4] Multi-light settings help solve color ambiguity between environmental lighting and object materials.

### General Multi-Light Capture
- [S4] Create three lighting conditions by rendering objects with three unrelated environment maps.
- [S4] Optimize the three lighting conditions separately in the later training process.

## Background
Neural relighting frameworks focus on decomposing single images into intrinsic components like albedo and shading [S1]. The field advanced with methods like TensoIR, which demonstrated that multi-light capture significantly improves the accuracy of reconstructed environment maps and resolves color ambiguity between materials and lighting [S4]. These methods are widely used in augmented reality for photorealistic virtual object integration [S2] and in large-scale urban scene reconstruction [S1].

## Sources
[S1] UrbanIR: Large-Scale Urban Scene Inverse Rendering from a Single Video, https://doi.org/10.1109/3dv66043.2025.00052, fetched 2026-10-30
[S2] Review of Key Technologies and Application Scenarios of Neural Rendering, https://doi.org/10.54254/2755-2721/2026.36116, fetched 2026-10-26
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S4] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
