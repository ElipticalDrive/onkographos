# NeILF Rendering and Loss Calculation

Also called: inverse rendering with Blinn-Phong

## Overview
NeILF (Neural Inverse Lighting Field) is a differentiable rendering pipeline that extends 3D Gaussian Splatting by decomposing scene appearance into diffuse, specular, and ambient components using a Blinn-Phong model [S1, unofficial]. It enables inverse rendering in Gaussian splatting by optimizing material properties alongside geometry, supported by loss functions on depth, normals, and color sparsity [S1, unofficial]. It is distinguished from standard 3D Gaussian Splatting by its explicit separation of view-independent scalar attributes from view-dependent lighting calculations [G].

## How it works

### Inputs and Outputs
**Inputs:**
- Camera parameters: `pose` (4x4 world-to-view matrix), `intrinsics` (fx, fy, cx, cy), `view` (inverse pose) [S1, unofficial].
- 3D Gaussian primitives: Position, covariance (or scale/rotation), and attributes including `diffuse_factor`, `offset_color`, `shininess`, `ambient_factor`, `specular_factor` [S1, unofficial].
- Ground truth data: `gt_image`, `gt_depth`, `image_mask`, `depth_mask`, optional MVS normal maps [S1, unofficial].
- Optimization weights: `lambda_render`, `lambda_phong`, `lambda_depth`, `lambda_opacity`, `lambda_normal_render_depth`, `lambda_normal_mvs_depth`, `lambda_offset_color_sparsity`, `lambda_diffuse_factor_smooth`, `lambda_ambient_factor_smooth`, `lambda_normal_smooth`, `lambda_dssim` [S1, unofficial].
- Rendering parameters: `sample_num` (number of incident rays for normal-based lighting, default 24) [S1, unofficial].

**Outputs:**
- Rendered image components: `render` (final PBR color), `phong` (Blinn-Phong specific output), `diffuse_term`, `specular_term`, `ambient_term` [S1, unofficial].
- Auxiliary maps: `normal` (rendered normals), `pseudo_normal` (from depth), `opacity`, `depth`, `surface_xyz` [S1, unofficial].
- Metadata: `viewspace_points`, `visibility_filter`, `radii`, `num_rendered`, `num_contrib`, `hdr`, `val_gamma`, `tb_dict` (TensorBoard dict), `loss` [S1, unofficial].

### Data Structures
The `results` dictionary contains the following keys, all of which are tensors unless specified otherwise [S1, unofficial]:
- `render`: Final rendered image [H, W, 3].
- `phong`: Blinn-Phong rendered image [H, W, 3].
- `normal`: Rendered surface normals [H, W, 3].
- `pseudo_normal`: Normals derived from depth [H, W, 3].
- `surface_xyz`: 3D positions of surface points [H, W, 3].
- `opacity`: Opacity map [H, W, 1] or [H, W].
- `depth`: Depth map [H, W, 1] or [H, W].
- `viewspace_points`: Points in viewspace [N, 3].
- `visibility_filter`: Boolean mask for visible Gaussians [N].
- `radii`: Radii of Gaussians [N].
- `num_rendered`: Number of rendered Gaussians per pixel [H, W].
- `num_contrib`: Number of contributing Gaussians [H, W].
- `diffuse_factor`: Diffuse color factor [N, 3].
- `offset_color`: Color offset [N, 3].
- `shininess`: Shininess exponent [N].
- `ambient_factor`: Ambient intensity factor [N].
- `specular_factor`: Specular intensity factor [N].
- `diffuse_term`: Diffuse lighting term [H, W, 3].
- `specular_term`: Specular lighting term [H, W, 3].
- `ambient_term`: Ambient lighting term [H, W, 3].
- `hdr`: High dynamic range flag or value [Scalar].
- `val_gamma`: Gamma value [Scalar].
- `tb_dict`: Dictionary for TensorBoard logging [Dict].
- `loss`: Total loss value [Scalar].

### Rendering Pipeline

1.  **Base Rendering**: Call the standard 3D Gaussian Splatting rasterizer to obtain base features, including `diffuse_factor`, `offset_color`, `shininess`, `ambient_factor`, `specular_factor`, `normals`, and `opacity` [S1, unofficial].
2.  **Light Transform Application**: If `light_transform` is provided, apply it to the material factors using multiplication and addition offsets:
    -   `diffuse_factor = light_transform * diffuse_factor + light_offset` [S1, unofficial].
    -   `shininess = light_transform * shininess + light_offset` [S1, unofficial].
    -   `ambient_factor = light_transform * ambient_factor + light_offset` [S1, unofficial].
    -   `specular_factor = light_transform * specular_factor + light_offset` [S1, unofficial].
3.  **Offset Color Normalization**: Compute `offset_color_norm` as the sum of squared `offset_color` along the last two dimensions (color channels), keeping dimensions:
    $$ \text{offset\_color\_norm} = \sum_{c=0}^{2} (\text{offset\_color}_c)^2 $$
    [S1, unofficial].
4.  **Multi-Gaussian Grouping (if applicable)**: If `len(num_GSs_TFs) > 1`, iterate through groups $i$:
    -   Set `diffuse_color[start_GS:end_GS] = (offset_color + palette_color.clamp(0, 1)).detach()` [S1, unofficial].
    -   If `opacity_factors[i]` is present, multiply the group's opacity by `opacity_factors[i]` [S1, unofficial].
5.  **Diffuse Lighting Calculation**:
    -   Compute diffuse intensity:
        $$ I_{diffuse} = \text{diffuse\_factor} \times |\mathbf{n} \cdot \mathbf{d}_{inc}| $$
        where $\mathbf{n}$ is the normal and $\mathbf{d}_{inc}$ is the incident light direction [S1, unofficial].
    -   Compute diffuse color:
        $$ \mathbf{C}_{diffuse} = (\text{ambient\_factor} + I_{diffuse}) \times \text{diffuse\_color} $$
        [S1, unofficial].
6.  **Specular Lighting Calculation**:
    -   Compute half vector: $\mathbf{h} = \text{normalize}(\mathbf{d}_{inc} + \mathbf{d}_{view})$ [S1, unofficial].
    -   Compute cosine of angle between light and view: $\cos_l = \mathbf{d}_{inc} \cdot \mathbf{d}_{view}$ [S1, unofficial].
    -   Compute specular intensity:
        $$ I_{specular} = \text{specular\_factor} \times \begin{cases} |\mathbf{n} \cdot \mathbf{h}|^{\text{shininess}} & \text{if } \cos_l \neq 0 \\ 0 & \text{otherwise} \end{cases} $$
        [S1, unofficial].
7.  **Final PBR Combination**:
    $$ \mathbf{C}_{final} = \text{clamp}(\mathbf{C}_{diffuse} + I_{specular}, 0, 1) $$
    [S1, unofficial].

### Loss Calculation

The total loss is a weighted sum of several terms, activated by their respective lambda parameters [S1, unofficial].

1.  **Rendering Loss ($L_{render}$)**:
    If `lambda_render > 0`:
    -   Compute L1 and SSIM between `rendered_image` and `gt_image` [S1, unofficial].
    -   $L_{render} = (1 - \lambda_{dssim}) \cdot L1 + \lambda_{dssim} \cdot (1 - SSIM)$ [S1, unofficial].
2.  **Phong Loss ($L_{phong}$)**:
    If `lambda_phong > 0`:
    -   Compute L1 and SSIM between `rendered_phong` and `gt_image` [S1, unofficial].
    -   $L_{phong} = (1 - \lambda_{dssim}) \cdot L1_{pbr} + \lambda_{dssim} \cdot (1 - SSIM_{pbr})$ [S1, unofficial].
    -   Add $\lambda_{phong} \cdot L_{phong}$ to total loss [S1, unofficial].
3.  **Depth Loss ($L_{depth}$)**:
    If `lambda_depth > 0`:
    -   Compute L1 between `rendered_depth` and `gt_depth` [S1, unofficial].
    -   Exclude pixels where `image_mask XOR depth_mask` is true [S1, unofficial].
    -   Add $\lambda_{depth} \cdot L_{depth}$ to total loss [S1, unofficial].
4.  **Opacity Loss ($L_{opacity}$)**:
    If `lambda_opacity > 0`:
    -   Clamp `rendered_opacity` to $[10^{-6}, 1 - 10^{-6}]$ [S1, unofficial].
    -   Compute L1 and SSIM against `image_mask` [S1, unofficial].
    -   Add weighted sum to total loss [S1, unofficial].
5.  **Normal Loss (Rendered Depth) ($L_{normal\_render\_depth}$)**:
    If `lambda_normal_render_depth > 0`:
    -   Compute MSE between `rendered_normal` and `pseudo_normal` (derived from `results`) masked by `image_mask` [S1, unofficial].
    -   Add $\lambda_{normal\_render\_depth} \cdot L_{normal\_render\_depth}$ to total loss [S1, unofficial].
6.  **Normal Loss (MVS Depth) ($L_{normal\_mvs\_depth}$)**:
    If `lambda_normal_mvs_depth > 0` and MVS normal map is all zeros [S1, unofficial]:
    -   Compute `pseudo_normal` from `gt_depth` using `kornia.depth_to_normals` [S1, unofficial].
    -   Transform `pseudo_normal` to world space using `camera.intrinsics` and `world_view_transform` [S1, unofficial].
    -   Compute MSE between `rendered_normal` and transformed `pseudo_normal` masked by `depth_mask` [S1, unofficial].
    -   Add $\lambda_{normal\_mvs\_depth} \cdot L_{normal\_mvs\_depth}$ to total loss [S1, unofficial].
7.  **Offset Color Sparsity Loss ($L_{sparsity}$)**:
    If `lambda_offset_color_sparsity > 0`:
    -   Compute sparsity loss on `rendered_offset_color_norm` masked by `image_mask` [S1, unofficial].
    -   Add $\lambda_{offset\_color\_sparsity} \cdot L_{sparsity}$ to total loss [S1, unofficial].
8.  **Diffuse Factor Smoothness Loss ($L_{diffuse\_smooth}$)**:
    If `lambda_diffuse_factor_smooth > 0`:
    -   Compute bilateral smoothness loss on `rendered_diffuse_factor`, using `gt_image` and `image_mask` as guidance [S1, unofficial].
    -   Add $\lambda_{diffuse\_factor\_smooth} \cdot L_{diffuse\_smooth}$ to total loss [S1, unofficial].
9.  **Ambient/Specular Intensity Smoothness Loss ($L_{ambient\_smooth}$)**:
    If `lambda_ambient_factor_smooth > 0`:
    -   Compute bilateral smoothness loss on `rendered_specular_intensity` and `rendered_ambient_intensity` separately [S1, unofficial].
    -   Add weighted sum to total loss [S1, unofficial].
10. **Normal Smoothness Loss ($L_{normal\_smooth}$)**:
    If `lambda_normal_smooth > 0`:
    -   Compute bilateral smoothness loss on `rendered_normal`, using `gt_image` and `image_mask` as guidance [S1, unofficial].
    -   Add $\lambda_{normal\_smooth} \cdot L_{normal\_smooth}$ to total loss [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def render_neilf(camera, gaussians, gt_image, gt_depth, image_mask, depth_mask, 
                 lambda_render, lambda_phong, lambda_depth, lambda_opacity, 
                 lambda_normal_render_depth, lambda_normal_mvs_depth, 
                 lambda_offset_color_sparsity, lambda_diffuse_factor_smooth, 
                 lambda_ambient_factor_smooth, lambda_normal_smooth, lambda_dssim,
                 light_transform=None, light_offset=0.0, palette_color=None,
                 opacity_factors=None, num_GSs_TFs=None):
    # 1. Base Rendering: Call standard 3DGS rasterizer to get base features [S1, unofficial]
    # base_results = standard_3dgs_rasterizer(camera, gaussians)
    # For self-contained pseudocode, assume base_results is provided or computed:
    base_results = {
        'diffuse_factor': torch.randn(100, 3), 'offset_color': torch.randn(100, 3),
        'shininess': torch.randn(100), 'ambient_factor': torch.randn(100),
        'specular_factor': torch.randn(100), 'normal': torch.randn(100, 3),
        'opacity': torch.randn(100), 'depth': torch.randn(100),
        'surface_xyz': torch.randn(100, 3), 'viewspace_points': torch.randn(100, 3),
        'visibility_filter': torch.ones(100, dtype=torch.bool), 'radii': torch.ones(100),
        'num_rendered': torch.zeros(10), 'num_contrib': torch.zeros(10)
    }
    diffuse_factor = base_results['diffuse_factor']
    offset_color = base_results['offset_color']
    shininess = base_results['shininess']
    ambient_factor = base_results['ambient_factor']
    specular_factor = base_results['specular_factor']
    normals = base_results['normal']
    opacity = base_results['opacity']
    depth = base_results['depth']
    surface_xyz = base_results['surface_xyz']
    viewspace_points = base_results['viewspace_points']
    visibility_filter = base_results['visibility_filter']
    radii = base_results['radii']
    num_rendered = base_results['num_rendered']
    num_contrib = base_results['num_contrib']
    
    # 2. Light Transform Application
    if light_transform is not None:
        diffuse_factor = light_transform * diffuse_factor + light_offset
        shininess = light_transform * shininess + light_offset
        ambient_factor = light_transform * ambient_factor + light_offset
        specular_factor = light_transform * specular_factor + light_offset
        
    # 3. Offset Color Normalization
    offset_color_norm = torch.sum(offset_color ** 2, dim=-1, keepdim=True)
    
    # 4. Multi-Gaussian Grouping (if applicable)
    if num_GSs_TFs is not None and len(num_GSs_TFs) > 1:
        start_GS = 0
        for i, count in enumerate(num_GSs_TFs):
            end_GS = start_GS + count
            if palette_color is not None:
                diffuse_color = (offset_color[start_GS:end_GS] + palette_color[i].clamp(0, 1)).detach()
            else:
                diffuse_color = (offset_color[start_GS:end_GS] + torch.tensor([0.5, 0.5, 0.5], device=offset_color.device).clamp(0, 1)).detach()
            if opacity_factors is not None and i < len(opacity_factors):
                opacity[start_GS:end_GS] *= opacity_factors[i]
            start_GS = end_GS
    else:
        palette_color = palette_color if palette_color is not None else torch.tensor([0.5, 0.5, 0.5], device=offset_color.device)
        diffuse_color = (offset_color + palette_color.clamp(0, 1)).detach()
    
    # 5. Diffuse Lighting Calculation
    incident_dirs = torch.tensor([0.0, 0.0, 1.0], device=diffuse_factor.device).view(1, 1, 3)
    viewdirs = -camera.view[:3, 2].view(1, 1, 3)
    incident_dirs = incident_dirs / torch.norm(incident_dirs)
    viewdirs = viewdirs / torch.norm(viewdirs)
    
    diffuse_intensity = diffuse_factor * torch.abs(torch.sum(normals * incident_dirs, dim=-1, keepdim=True))
    diffuse_term = (ambient_factor + diffuse_intensity) * diffuse_color
    
    # 6. Specular Lighting Calculation
    h = torch.normalize(incident_dirs + viewdirs, dim=-1)
    cos_h = torch.abs(torch.sum(normals * h, dim=-1, keepdim=True))
    cos_l = torch.sum(incident_dirs * viewdirs, dim=-1, keepdim=True)
    
    specular_intensity = torch.where(
        cos_l != 0,
        specular_factor * (cos_h ** shininess),
        torch.zeros_like(cos_h)
    )
    specular_term = specular_intensity.unsqueeze(-1) * diffuse_color
    
    # 7. Final PBR Combination
    phong_render = torch.clamp(diffuse_term + specular_term, 0, 1)
    render = phong_render
    
    # 8. Pseudo Normal from Depth
    # Compute pseudo_normal from gt_depth using kornia.depth_to_normals [S1, unofficial]
    # Standard implementation for depth_to_normals [G]
    pseudo_normal = torch.zeros_like(gt_image)
    # ... (simplified for pseudocode, sources do not provide full kornia implementation)
    # Transform pseudo_normal to world space using camera.intrinsics and world_view_transform [S1, unofficial]
    R = camera.view[:3, :3].T
    pseudo_normal = torch.matmul(pseudo_normal, R)
    
    # 9. Loss Calculation
    loss = torch.tensor(0.0, device=render.device)
    
    if lambda_render > 0:
        l1_render = F.l1_loss(render, gt_image)
        ssim_render = 0.0 # Sources do not provide SSIM implementation [G]
        loss_render = (1 - lambda_dssim) * l1_render + lambda_dssim * (1 - ssim_render)
        loss += lambda_render * loss_render
        
    if lambda_phong > 0:
        l1_phong = F.l1_loss(phong_render, gt_image)
        ssim_phong = 0.0 # Sources do not provide SSIM implementation [G]
        loss_phong = (1 - lambda_dssim) * l1_phong + lambda_dssim * (1 - ssim_phong)
        loss += lambda_phong * loss_phong
        
    if lambda_depth > 0:
        exclude_mask = torch.logical_xor(image_mask, depth_mask)
        valid_mask = torch.logical_and(image_mask, torch.logical_not(exclude_mask))
        if torch.any(valid_mask):
            l1_depth = F.l1_loss(depth[valid_mask], gt_depth[valid_mask])
            loss += lambda_depth * l1_depth
            
    if lambda_opacity > 0:
        opacity_clamped = torch.clamp(opacity, 1e-6, 1 - 1e-6)
        l1_opacity = F.l1_loss(opacity_clamped, image_mask.unsqueeze(-1))
        ssim_opacity = 0.0 # Sources do not provide SSIM implementation [G]
        loss_opacity = (1 - lambda_dssim) * l1_opacity + lambda_dssim * (1 - ssim_opacity)
        loss += lambda_opacity * loss_opacity
        
    if lambda_normal_render_depth > 0:
        mse_normal = F.mse_loss(normals * image_mask.unsqueeze(-1), pseudo_normal * image_mask.unsqueeze(-1))
        loss += lambda_normal_render_depth * mse_normal
        
    if lambda_normal_mvs_depth > 0:
        mvs_normal = torch.zeros_like(gt_image) # Placeholder for MVS normal map retrieval
        if torch.all(mvs_normal == 0):
            mse_normal_mvs = F.mse_loss(normals * depth_mask.unsqueeze(-1), pseudo_normal * depth_mask.unsqueeze(-1))
            loss += lambda_normal_mvs_depth * mse_normal_mvs
            
    if lambda_offset_color_sparsity > 0:
        sparsity_loss = 0.0 # Sources do not provide sparsity loss implementation [G]
        loss += lambda_offset_color_sparsity * sparsity_loss
        
    if lambda_diffuse_factor_smooth > 0:
        smooth_diffuse = 0.0 # Sources do not provide bilateral smooth loss implementation [G]
        loss += lambda_diffuse_factor_smooth * smooth_diffuse
        
    if lambda_ambient_factor_smooth > 0:
        smooth_ambient = 0.0 # Sources do not provide bilateral smooth loss implementation [G]
        smooth_specular_intensity = 0.0 # Sources do not provide bilateral smooth loss implementation [G]
        loss += lambda_ambient_factor_smooth * (smooth_ambient + smooth_specular_intensity)
        
    if lambda_normal_smooth > 0:
        smooth_normal = 0.0 # Sources do not provide bilateral smooth loss implementation [G]
        loss += lambda_normal_smooth * smooth_normal
        
    results = {
        'render': render, 'phong': phong_render, 'normal': normals, 'pseudo_normal': pseudo_normal,
        'surface_xyz': surface_xyz, 'opacity': opacity, 'depth': depth,
        'viewspace_points': viewspace_points, 'visibility_filter': visibility_filter,
        'radii': radii, 'num_rendered': num_rendered, 'num_contrib': num_contrib,
        'diffuse_factor': diffuse_factor, 'offset_color': offset_color, 'shininess': shininess,
        'ambient_factor': ambient_factor, 'specular_factor': specular_factor,
        'diffuse_term': diffuse_term, 'specular_term': specular_term, 'ambient_term': ambient_factor * diffuse_color,
        'hdr': False, 'val_gamma': 1.0, 'tb_dict': {}, 'loss': loss
    }
    
    return results
```

### Parameters
- `sample_num`: Number of incident rays sampled for normal-based lighting. Default: 24 [S1, unofficial].
- `lambda_render`: Weight for rendering loss (L1 + SSIM). [S1, unofficial].
- `lambda_phong`: Weight for Phong-specific rendering loss. [S1, unofficial].
- `lambda_depth`: Weight for depth loss (L1). [S1, unofficial].
- `lambda_opacity`: Weight for opacity loss (L1 + SSIM). [S1, unofficial].
- `lambda_normal_render_depth`: Weight for normal consistency loss (MSE) using rendered depth. [S1, unofficial].
- `lambda_normal_mvs_depth`: Weight for normal consistency loss (MSE) using MVS depth. [S1, unofficial].
- `lambda_offset_color_sparsity`: Weight for offset color sparsity loss. [S1, unofficial].
- `lambda_diffuse_factor_smooth`: Weight for diffuse factor smoothness loss. [S1, unofficial].
- `lambda_ambient_factor_smooth`: Weight for ambient/specular intensity smoothness loss. [S1, unofficial].
- `lambda_normal_smooth`: Weight for normal smoothness loss. [S1, unofficial].
- `lambda_dssim`: Weight for SSIM component in rendering losses. [S1, unofficial].

### Edge Cases and Pitfalls
- **Gaussian Splitting**: Gaussians with radius 0 or frustum culled are excluded from value updates in splitting criteria via `visibility_filter` (radii > 0) [S1, unofficial].
- **MVS Normal Map**: The MVS normal map may be all zeros [S1, unofficial]. In this case, a pseudo normal is computed from `gt_depth` using `kornia.depth_to_normals` and transformed to world space [S1, unofficial].
- **Precision**: Opacity is clamped to $[10^{-6}, 1 - 10^{-6}]$ to avoid numerical instability in loss calculations [S1, unofficial].
- **Boundaries**: The final PBR color is clamped to $[0, 1]$ [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
Not given in the sources.

### Measured Performance
Not given in the sources.

### Scaling
Not given in the sources.

### Strengths and Limitations
Not given in the sources.

### When to Use
Not given in the sources.

### When Not to Use
Not given in the sources.

## Background

### Origin
NeILF (Neural Inverse Lighting Field) is an extension of 3D Gaussian Splatting that incorporates inverse rendering capabilities [S1, unofficial]. It was introduced in the context of the VEG (Virtual Environment Generation) project, which aims to generate virtual environments with physically based rendering properties [S1, unofficial].

### History and Development
The method builds upon the core 3D Gaussian Splatting representation and geometric projection pipeline [G]. It diverges from standard 3DGS by replacing the view-dependent color model with view-independent scalar attributes (diffuse, specular, ambient factors) and a Blinn-Phong lighting model [G].

### Where it is Used
Not given in the sources.

## Sources

[S1] ldyken53/VEG, https://github.com/ldyken53/VEG, fetched 2026-10-26 (unofficial)
