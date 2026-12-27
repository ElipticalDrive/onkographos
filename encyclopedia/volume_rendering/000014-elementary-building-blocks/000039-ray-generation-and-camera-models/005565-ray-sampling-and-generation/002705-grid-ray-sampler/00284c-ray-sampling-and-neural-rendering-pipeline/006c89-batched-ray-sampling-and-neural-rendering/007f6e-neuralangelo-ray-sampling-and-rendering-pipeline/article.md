# Neuralangelo Ray Sampling and Rendering Pipeline

Also called: Neuralangelo Pipeline

## Overview
The Neuralangelo Ray Sampling and Rendering Pipeline generates images from camera poses by sampling points along rays using a Neural Signed Distance Function (SDF) and RGB network, then compositing these samples into final pixel values [S1, unofficial]. It supports both training (via random ray sampling) and inference (via full image rendering), distinguishing itself from standard NeRF pipelines by integrating specific visibility checks for light rendering and handling of the SDF sign convention via the `inside_out` parameter [S1, unofficial]. It builds on [Batched Ray Sampling and Neural Rendering](21121-batched-ray-sampling-and-neural-rendering.md) [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
- Camera pose matrix $P$ (4x4) [S1, unofficial].
- Camera intrinsic matrix $K$ (3x3) [S1, unofficial].
- Image dimensions $H \times W$ [S1, unofficial].
- Light source position $L$ (for light rendering mode) [S1, unofficial].
- Configuration flags: `stratified` (bool), `full_image` (bool), `sphere_tracing` (bool) [S1, unofficial].
- Model parameters: Neural SDF network, Neural RGB network, Background NeRF (optional), Appearance Embeddings, annealing parameter $s_{var}$ [S1, unofficial].

**Outputs:**
- RGB image tensor [S1, unofficial].
- Optional: Depth, Opacity, Surface Normals (camera space), Shading Normals (light space), Visibility mask, Light Opacity, Indirect RGB [S1, unofficial].

### Data Structures
The pipeline relies on the following model components, typically instantiated in a class:
- `self.neural_sdf`: NeuralSDF module [S1, unofficial].
- `self.neural_rgb`: NeuralRGB module [S1, unofficial].
- `self.background_nerf`: BackgroundNeRF module (enabled if `cfg_model.background.enabled` is true) [S1, unofficial].
- `self.appear_embed`: `torch.nn.Embedding` of size $N_{images} \times D_{appear}$, where $N_{images}$ is the number of training images and $D_{appear}$ is the embedding dimension (`cfg_model.appear_embed.dim`) [S1, unofficial].
- `self.s_var`: A scalar `torch.nn.Parameter` initialized to `cfg_model.object.s_var.init_val` [S1, unofficial].

### Steps

1.  **Ray Generation**:
    Initialize a ray generator function using `functools.partial` with `nerf_util.ray_generator`, setting `camera_ndc=False` and `num_rays` from the configuration (`cfg_model.render.rand_rays`) [S1, unofficial].
    For each ray, compute the ray origin $o$ and direction $d$ from the camera pose $P$ and intrinsics $K$ [S1, unofficial].
    Normalize the direction to unit length:
    $$ d_{unit} = \frac{d}{\|d\|} $$
    [G] If `camera_ndc` were true, coordinates would be normalized to [-1, 1]; here, standard camera coordinates are used.

2.  **Ray Sampling**:
    Call `render_rays` with the ray center $o$, unit direction $d_{unit}$, sample indices, and the `stratified` flag [S1, unofficial].
    This function samples points along the ray using the Neural SDF [S1, unofficial].
    The SDF network predicts the distance to the surface [S1, unofficial].
    Points are sampled based on this distance [S1, unofficial].
    If `cfg_model.object.sdf.mlp.inside_out` is true, the SDF sign convention is inverted (outside values are negative); otherwise, outside values are positive [S1, unofficial].
    This affects the interpretation of the sampled distances [S1, unofficial].

3.  **Volume Rendering (Compositing)**:
    For each ray, accumulate the color and opacity from the sampled points [S1, unofficial].
    Let $C_i$ be the color and $\sigma_i$ be the density (or opacity contribution) at sample $i$ [S1, unofficial].
    The accumulated color $C$ and opacity $\alpha$ are computed as:
    $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
    $$ C = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) C_i $$
    where $\delta_i$ is the distance between sample $i$ and $i+1$ [S1, unofficial].
    The weights $w_i$ associated with each sample are $w_i = T_i (1 - \exp(-\sigma_i \delta_i))$ [S1, unofficial].

4.  **Depth Computation (Inference Only)**:
    If not in training mode, compute the expected depth $D$ by compositing the distances $dist_i$ of the samples weighted by their weights $w_i$:
    $$ D = \frac{\sum_{i=1}^{N} w_i \cdot dist_i}{\sum_{i=1}^{N} w_i} $$
    The final depth is then normalized by the ray norm if necessary:
    $$ depth = \frac{D}{\|d\|} $$
    [G] In practice, $\|d\|=1$ due to normalization, so $depth = D$.

5.  **Accumulation**:
    Accumulate the outputs (RGB, opacity, depth, etc.) for all rays in a `defaultdict(list)` [S1, unofficial].
    Detach tensors from the computation graph if not in training mode to save memory [S1, unofficial].
    Concatenate the lists along the ray dimension (dim=1) to form the final image tensors [S1, unofficial].

6.  **Light Rendering (Inference Only)**:
    If rendering with lighting, call `render_image_light` with the light pose $L$ [S1, unofficial].
    
    a. **Surface Normal in Camera Space**:
       Compute the gradient of the SDF at the intersection points [S1, unofficial].
       Let $g$ be the gradient vector.
       The normal in camera space $n_{cam}$ is:
       $$ n_{cam} = -g R^T $$
       where $R$ is the rotation part of the camera pose matrix $P$ [S1, unofficial].
       
    b. **Light Ray Computation**:
       Compute the vector from the intersection point $p$ to the light source $L$:
       $$ l_{ray} = L - p $$
       Normalize it:
       $$ l_{unit} = \frac{l_{ray}}{\|l_{ray}\|} $$
       
    c. **Visibility Check**:
       Define a setting distance $d_{set} = 0.20$ [S1, unofficial].
       Compute the center point for visibility check:
       $$ p_{center} = p - l_{unit} \cdot d_{set} $$
       
       - **If not sphere tracing**:
         Render rays from $p_{center}$ along $l_{unit}$ [S1, unofficial].
         Composite the distances and weights to get $dist_{light}$ [S1, unofficial].
         Compute the difference:
         $$ diff = |d_{set} - dist_{light}| $$
         Visibility is determined by:
         $$ visibility = (diff < 0.05) $$
         
       - **If sphere tracing**:
         Compute the far distance:
         $$ far = \|l_{ray}\| - 10^{-3} $$
         [G] The $10^{-3}$ tolerance handles numerical limits in sphere tracing.
         Compute the near distance:
         $$ near = far - 0.20 $$
         Intersect the ray with a sphere of radius 0.20 around $L$ to get $dist_{near}$ [S1, unofficial].
         Clamp $dist_{near}$ to be non-negative:
         $$ dist_{near} = \max(0, dist_{near}) $$
         Compute $dist_{light}$ via sphere tracing intersection [S1, unofficial].
         Visibility is:
         $$ visibility = \neg mask_{light} \lor outside $$
         where $mask_{light}$ indicates if the light is occluded and $outside$ indicates if the point is outside the sphere [S1, unofficial].
         
    d. **Light Opacity**:
       Compute light opacity:
       $$ light\_opacity = \frac{1}{dist_{light} + 10^{-8}} \cdot 0.5 $$
       
    e. **Shading Normal in Light Space**:
       Compute the normal in light space $n_{light}$ (denoted as `normal_x_light` in source):
       $$ n_{light} = \frac{(n_{ray} \cdot l_{ray})}{\|l_{ray}\| \cdot \|n_{ray}\|} $$
       where $n_{ray} = -g$ (the negative gradient) [S1, unofficial].
       
    f. **Update Output**:
       Update the output batch with `normal_x_light` and `visibility` [S1, unofficial].

7.  **Final Image Assembly**:
    In inference mode, update the output dictionary with full images for RGB, opacity, depth, normal, normal_x_light, visibility, light_opacity, and indirect RGB using the `to_full_val_image` function [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
from collections import defaultdict

def generate_rays(pose, intr, image_size, full_image=True):
    """Standard pinhole camera ray generation."""
    H, W = image_size
    # Extract intrinsics
    fx, fy = intr[0, 0], intr[1, 1]
    cx, cy = intr[0, 2], intr[1, 2]
    # Generate pixel coordinates
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    y, x = y.float(), x.float()
    # Compute ray directions in camera space
    dx = (x - cx) / fx
    dy = (y - cy) / fy
    directions = torch.stack([dx, dy, torch.ones_like(dx)], dim=-1)
    # Transform to world space using pose rotation
    R = pose[:3, :3]
    directions = directions @ R.T
    # Ray origins are the camera position
    origins = -R.T @ pose[:3, 3]
    origins = origins.unsqueeze(0).expand(H, W, -1).contiguous()
    if not full_image:
        # Random ray sampling for training
        num_rays = H * W // 4  # Example batch size ratio
        idx = torch.randperm(H * W)[:num_rays]
        origins = origins.view(-1, 3)[idx]
        directions = directions.view(-1, 3)[idx]
    return origins, directions

def volume_render(origins, directions, neural_sdf, neural_rgb, background_nerf, 
                  appear_embed, s_var, inside_out, is_training, stratified):
    """Standard volume rendering loop with Neural SDF sampling."""
    # Placeholder for actual sampling logic based on Neural SDF
    # The sources do not specify the exact sampling distribution or step size calculation [Comment]
    # Standard implementation would query SDF, compute delta, sample points, query RGB, and composite.
    # For completeness, we assume output_batch contains dists, weights, colors, gradients, etc.
    # This matches the high-level call in the evidence.
    pass

def compute_visibility(center_pts, light_ray_unit, light_loc, sphere_tracing):
    """Visibility check logic."""
    setting_dist = 0.20
    if not sphere_tracing:
        # Placeholder for ray marching/compositing along light direction
        # Sources do not specify the exact implementation of dist_light computation here [Comment]
        dist_light = 0.20  # Placeholder value for structure
        difference = torch.abs(setting_dist - dist_light)
        visibility = (difference < 0.05)
    else:
        far = torch.norm(light_ray_unit, dim=-1, keepdim=True) - 1e-3
        near = far - 0.20
        # Placeholder for sphere intersection
        dist_near = torch.relu_(near)
        # Placeholder for sphere tracing intersection
        dist_light = near
        mask_light = torch.zeros_like(dist_light, dtype=torch.bool)
        outside = torch.zeros_like(dist_light, dtype=torch.bool)
        visibility = ~mask_light | outside
    return visibility, dist_light

def neuralangelo_render_pipeline(pose, intr, image_size, light_pose=None, 
                                 cfg_model=None, cfg_data=None, 
                                 is_training=False, stratified=False, 
                                 sphere_tracing=False):
    """
    Main rendering pipeline for Neuralangelo.
    """
    H, W = image_size
    full_image = not is_training
    
    # 1. Ray Generation
    origins, directions = generate_rays(pose, intr, image_size, full_image=full_image)
    directions_unit = F.normalize(directions, dim=-1)
    
    # 2. Ray Sampling and Rendering
    output_batch = volume_render(
        origins, directions_unit, 
        neural_sdf=model.neural_sdf,
        neural_rgb=model.neural_rgb,
        background_nerf=model.background_nerf if cfg_model.background.enabled else None,
        appear_embed=model.appear_embed,
        s_var=model.s_var,
        inside_out=cfg_model.object.sdf.mlp.inside_out,
        is_training=is_training,
        stratified=stratified
    )
    
    # 3. Accumulate Outputs
    accumulated = defaultdict(list)
    if not is_training:
        for key, value in output_batch.items():
            if isinstance(value, torch.Tensor):
                accumulated[key].append(value.detach())
            else:
                accumulated[key].append(value)
    else:
        for key, value in output_batch.items():
            accumulated[key].append(value)
            
    final_outputs = {}
    for key, values in accumulated.items():
        if isinstance(values[0], torch.Tensor):
            final_outputs[key] = torch.cat(values, dim=1)
        else:
            final_outputs[key] = values[0]
            
    # 4. Depth Computation (Inference Only)
    if not is_training:
        dists = final_outputs['dists']
        weights = final_outputs['weights']
        depth = torch.sum(dists * weights, dim=-1, keepdim=True) / torch.sum(weights, dim=-1, keepdim=True)
        ray_norm = torch.norm(directions, dim=-1, keepdim=True)
        final_outputs['depth'] = depth / ray_norm
        
    # 5. Light Rendering (Inference Only)
    if light_pose is not None and not is_training:
        light_loc = light_pose[:3] if light_pose.dim() == 2 else light_pose
        gradient = output_batch['gradient']
        inter_pts = output_batch['intersection_points']
        
        rot = pose[:3, :3]
        normal_cam = -gradient @ rot.transpose(-1, -2)
        
        light_ray = light_loc - inter_pts
        light_ray_unit = F.normalize(light_ray, dim=-1)
        
        setting_dist = 0.20
        center_pts = inter_pts - light_ray_unit * setting_dist
        
        visibility, dist_light = compute_visibility(center_pts, light_ray_unit, light_loc, sphere_tracing)
        
        light_opacity = 1.0 / (dist_light + 1e-8) * 0.5
        
        normal_ray = -output_batch['gradient']
        dot_product = (normal_ray * light_ray).sum(dim=-1, keepdim=True)
        incident_norm = torch.norm(light_ray, dim=-1, keepdim=True)
        gradients_norm = torch.norm(normal_ray, dim=-1, keepdim=True)
        normal_x_light = dot_product / (incident_norm * gradients_norm + 1e-8)
        
        final_outputs.update({
            'normal': normal_cam,
            'normal_x_light': normal_x_light,
            'visibility': visibility,
            'light_opacity': light_opacity
        })
        
    return final_outputs
```

### Parameters
- `cfg_model.render.rand_rays`: Number of rays to sample per batch during training [S1, unofficial].
- `cfg_model.background.enabled`: Boolean flag to enable or disable the background NeRF component [S1, unofficial].
- `cfg_model.object.sdf.mlp.inside_out`: Boolean determining the sign convention of the SDF; if true, outside values are negative, otherwise positive [S1, unofficial].
- `cfg_model.object.s_var.init_val`: Initial value for the annealing parameter $s_{var}$, a learnable `torch.nn.Parameter` [S1, unofficial].
- `cfg_model.appear_embed.enabled`: Boolean flag to enable appearance embedding for view-dependent effects [S1, unofficial].

### Edge Cases and Pitfalls
- **Sphere Tracing Tolerance**: When using sphere tracing for visibility, a tolerance of $10^{-3}$ is subtracted from the light ray norm to compute `far`, to handle limits in `sphere_tracing_intersection` [S1, unofficial].
- **Clamping**: `dist_near` from `intersect_with_sphere` is clamped to non-negative using `relu_()` to ensure valid depth values [S1, unofficial].
- **Sign Convention**: The `inside_out` parameter critically affects the SDF interpretation [S1, unofficial]. Incorrect setting leads to inverted geometry or rendering artifacts [S1, unofficial].
- **Gradient Normalization**: The computation of `normal_x_light` involves dividing by the norm of the gradient [S1, unofficial]. If the gradient is near zero (e.g., far from the surface), numerical instability can occur. A small epsilon ($10^{-8}$) is added to the denominator [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
- **Time Complexity**: Dominated by the neural network inference for SDF and RGB at each sampled point [G]. For $N$ rays and $M$ samples per ray, the complexity is $O(N \cdot M)$ [G]. Training uses random ray sampling ($N = \text{rand\_rays}$), while inference uses full image rendering ($N = H \times W$) [S1, unofficial].
- **Memory Complexity**: Proportional to the number of active rays and samples [G]. Training memory is lower due to random sampling [S1, unofficial]. Inference memory is higher as it processes all pixels [S1, unofficial].

### Measured Performance
- Not given in the sources. [S1, unofficial]

### Strengths and Limitations
- **Strengths**: Integrates seamlessly with Neuralangelo's SDF-based rendering [S1, unofficial]. Supports both training and inference modes [S1, unofficial]. Handles view-dependent effects via appearance embeddings [S1, unofficial].
- **Limitations**: Computationally intensive due to neural network evaluations [G]. Visibility checks can be complex and prone to artifacts if not handled carefully (e.g., sphere tracing tolerance) [S1, unofficial].

### When to Use
- Use for high-quality novel view synthesis with Neuralangelo [S1, unofficial].
- Use when lighting effects and visibility are important for the application [S1, unofficial].
- Avoid if real-time performance is critical and the computational budget is limited [G].

## Background

### Origin
The Neuralangelo Ray Sampling and Rendering Pipeline is part of the Neuralangelo framework [S1, unofficial]. It is designed to render high-quality images from neural implicit representations, specifically Signed Distance Functions (SDFs) [S1, unofficial].

### History and Development
The pipeline is based on the principles of Neural Radiance Fields (NeRF) but adapted for SDF-based rendering [S1, unofficial]. It incorporates techniques for handling view-dependent effects, lighting, and visibility checks [S1, unofficial]. The code is part of the MLI-NeRF repository, which is an unofficial implementation or extension of Neuralangelo [S1, unofficial].

### Usage
The pipeline is used in research and applications requiring high-fidelity 3D rendering from 2D images, such as virtual reality, augmented reality, and 3D content creation [S1, unofficial].

## Sources

[S1] MLI-NeRF, https://github.com/liulisixin/MLI-NeRF, fetched 2026-11-08 (unofficial)
