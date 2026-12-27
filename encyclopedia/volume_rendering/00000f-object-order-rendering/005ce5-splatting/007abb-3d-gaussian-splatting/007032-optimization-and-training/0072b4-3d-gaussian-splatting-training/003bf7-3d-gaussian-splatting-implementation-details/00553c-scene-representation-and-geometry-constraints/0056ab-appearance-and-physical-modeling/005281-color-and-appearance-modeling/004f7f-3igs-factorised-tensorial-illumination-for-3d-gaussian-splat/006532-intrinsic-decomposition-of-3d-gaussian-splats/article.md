# Intrinsic Decomposition of 3D Gaussian Splats

Also called: Albedo, Shading, Residual Gaussian Splatting, Albedo-Shading-Decomposed 3DGS, Albedo-Shading-Residual decomposition, Intrinsic 3DGS, Intrinsic Decomposition with Separate Gaussian Fields, Multi-Layer Gaussian Splatting, Multi-Layer Gaussian Splatting (Albedo, Residual), Three-set Gaussian optimization

## Overview
This method decomposes a radiance field represented as 3D Gaussian splats into three independent primitive sets: albedo ($G_A$), shading ($G_S$), and view-dependent residual ($G_R$) [S1]. It enables multi-view consistent texture editing by allowing users to modify albedo without altering lighting, which is difficult when intrinsic components are entangled in a single representation [S1]. Unlike prior work that optimizes a single Gaussian set or MLP for all intrinsic quantities, this approach uses separate layers to better capture the misaligned sharp details of each component [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- A video sequence of the scene [S1].
- Camera poses computed via Structure-from-Motion (SfM) [S1].
- Predicted albedo maps from a video diffusion model [S1].
- Predicted depth maps from a monocular depth estimator [S1].

**Outputs:**
- Three optimized Gaussian sets: $G_A$, $G_S$, and $G_R$ [S1].
- A composited scene image $I$ reconstructed from the fields [S1].

### Data Structures
Each Gaussian primitive $g$ in any set ($G_A, G_S, G_R$) is defined as [S1]:
$$ g = \{c, \alpha, p, \Sigma\} $$
- $c$: Color representation.
  - For $G_A$ and $G_S$: A simple triplet $c = \{r, g, b\} \in \mathbb{R}^3$ [S1].
  - For $G_R$: Spherical Harmonics (SH) coefficients up to 3 bands, scheduled progressively as in standard 3DGS [S1].
- $\alpha$: Opacity.
- $p$: 3D position.
- $\Sigma$: Covariance matrix encoding scale and rotation [S1].

### Initialization
1. **Video Preprocessing:**
   - Apply inverse gamma correction to sRGB input images to obtain pseudo-linear RGB [S1].
   - Apply inverse gamma correction to albedo maps from the diffusion model, which are observed to be non-linear [S1].
   - Subsample the video to a multi-view dataset by sampling every $n=5$ frame, preferring low-blur frames [S1].
   - Run SfM on extracted images to compute camera poses [S1].
   - Apply the undistortion applied by SfM to the albedo images as well [S1].
   - Estimate albedo using DiffusionRenderer with chunk processing: process sequences in chunks of 64 frames (one start latent + eight regular latents), denoise 57 frames per step, advance the window by four latent codes (shift of 32 frames), and discard redundant frames after decoding [S1].
   - Estimate depth maps using a monocular depth estimator (Depth Anything V2) [S1].

2. **Albedo Field ($G_A$) Initialization:**
   - Start from calibrated cameras and the initial point cloud from SfM [S1].
   - Initialize $G_A$ using standard 3DGS learning rates and activations, except albedo color uses a sigmoid activation to constrain values to $[0, 1]$ [S1].

3. **Shading Field ($G_S$) Initialization:**
   - Initialize $G_S$ from SfM points using the same procedure as albedo Gaussians [S1].

4. **Residual Field ($G_R$) Initialization:**
   - Initialized dynamically during optimization based on diffuse approximation errors [S1].

### Optimization Steps
**Step 1: Albedo Reconstruction**
Optimize $G_A$ to reproduce the predicted albedo images $A$ [S1].
- Render albedo image $\tilde{A}$ and depth image $\tilde{D}$ by replacing Gaussian color with their depth [S1].
- Compute the total loss [S1]:
  $$ L = (1 - \lambda)\|\tilde{A} - A\|_1 + \lambda L_{D-SSIM_M}(A, \tilde{A}) + \lambda_d L_{depth} + \lambda_s L_{scale} $$
  Where:
  - $L_{depth} = \|\tilde{D} - D\|_1$ regularizes against predicted depth $D$ [S1].
  - $L_{scale} = \bar{s}$ minimizes the average scale to encourage flattening and sharp boundaries [S1].
  - $L_{D-SSIM_M}$ is the differentiable SSIM loss [S1].
  - $\lambda, \lambda_d, \lambda_s$ are hyperparameters controlling loss weights [S1].

**Step 2: Shading Optimization (Phase 1)**
Ignore the residual term and optimize $G_S$ using the diffuse model $I = A \times S$ [S1].
- Compute the inverse domain photometric loss to bound values in $[0, 1]$ and handle high dynamic range shading without activation functions [S1]:
  $$ L_{photometric} = \left\| \frac{1}{1+I} - \frac{1}{1+A \times S} \right\|_1 $$
- Add gray shading regularization to prevent incorrect color reproduction when albedo is dark [S1]:
  $$ L_{gray} = \max(c) - \min(c) $$
  Where $c$ represents the color parameters of each shading Gaussian [S1].
- The total loss combines the inverse-domain photometric loss, gray regularization, depth regularization, and scale regularization [S1].

**Step 3: Residual Spawning and Optimization (Phase 2)**
- Iterate through training views and compute the difference between the input image $I$ and the composited diffuse render $A \times S$ [S1].
- Randomly select a subset of pixels with high difference [S1].
- Use the predicted depth of these pixels as positions to spawn new residual Gaussians in $G_R$ [S1].
- Freeze $G_S$ and optimize $G_R$ to capture residual non-diffuse effects [S1].
- Compute loss using the full image formation model $I = A \times S + R$ [S1]:
  $$ L = (1 - \lambda) \left\| \frac{1}{1+I} - \frac{1}{1+A \times S + R} \right\|_1 + L_{D-SSIM_M}(I, A \times S + R) + \lambda_d L_{depth} + \lambda_s L_{scale} $$
- Only update residual Gaussians $G_R$ during this phase [S1].
- Keep the same scaling and depth regularizations as the albedo and shading stages [S1].

**Step 4: Albedo Editing**
1. User drags a rectangular window in an image to select a surface [S1].
2. Select the primitive contributing most to each pixel in the window [S1].
3. Use RANSAC to fit a proxy plane over the centers of these Gaussians [S1].
4. Render edited albedo images from multiple nearby viewpoints sampled on a hemisphere centered on the editing viewpoint by compositing the textured proxy plane with the albedo field, using rendered depth for occlusion testing [S1].
5. Re-optimize albedo Gaussians $G_A$ using the edited images and the albedo loss equation [S1].
6. Spawn additional albedo Gaussians on the textured proxy plane by randomly sampling 20% of the pixels covered by the edit in the edited view [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def intrinsic_decomposition(video_frames, diffusion_model, depth_estimator, sfm_solver, iterations=30000):
    """Main pipeline for intrinsic decomposition of 3D Gaussian Splatting."""
    # 1. Preprocessing
    linear_frames = apply_inverse_gamma(video_frames)
    sampled_frames = linear_frames[::5]
    cameras = sfm_solver(sampled_frames)
    albedo_maps = process_diffusion_chunks(diffusion_model, sampled_frames)
    albedo_maps = apply_undistortion(albedo_maps, cameras)
    depth_maps = depth_estimator(sampled_frames)
    
    # 2. Initialization
    initial_points = sfm_solver.get_point_cloud()
    G_A = initialize_gaussians(initial_points, color_activation='sigmoid')
    G_S = initialize_gaussians(initial_points)
    G_R = []
    
    # 3. Optimization Phases
    optimize_albedo(G_A, albedo_maps, depth_maps, cameras, iterations)
    optimize_shading(G_A, G_S, sampled_frames, depth_maps, cameras, iterations)
    G_R = spawn_residual_gaussians(G_A, G_S, sampled_frames, depth_maps, cameras)
    optimize_residual(G_A, G_S, G_R, sampled_frames, depth_maps, cameras, iterations)
    
    return G_A, G_S, G_R

def optimize_albedo(G_A, albedo_maps, depth_maps, cameras, iterations):
    """Optimizes G_A using Eq. 5."""
    for _ in range(iterations):
        for i, cam in enumerate(cameras):
            target_A = albedo_maps[i]
            target_D = depth_maps[i]
            rendered_A, rendered_D = render_gaussians(G_A, cam)
            
            L_recon = l1_loss(rendered_A, target_A)
            L_dssim = d_ssim_loss(rendered_A, target_A)
            L_depth = l1_loss(rendered_D, target_D)
            L_scale = mean_scale(G_A)
            
            loss = (1 - lambda_param) * L_recon + lambda_param * L_dssim + \
                   lambda_d * L_depth + lambda_s * L_scale
            update_gaussians(G_A, loss)
            densify_gaussians(G_A, cam)

def optimize_shading(G_A, G_S, frames, depth_maps, cameras, iterations):
    """Optimizes G_S using diffuse model I = A * S (Phase 1)."""
    for _ in range(iterations):
        for i, cam in enumerate(cameras):
            target_I = frames[i]
            target_D = depth_maps[i]
            rendered_A = render_albedo(G_A, cam)
            rendered_S, rendered_D = render_gaussians(G_S, cam)
            composite_diffuse = rendered_A * rendered_S
            
            inv_target = 1.0 / (1.0 + target_I)
            inv_pred = 1.0 / (1.0 + composite_diffuse)
            L_photometric = l1_loss(inv_target, inv_pred)
            L_gray = max_color_range(G_S)
            L_depth = l1_loss(rendered_D, target_D)
            L_scale = mean_scale(G_S)
            
            loss = L_photometric + L_gray + L_depth + L_scale
            update_gaussians(G_S, loss)
            densify_gaussians(G_S, cam)

def spawn_residual_gaussians(G_A, G_S, frames, depth_maps, cameras):
    """Spawns G_R based on diffuse approximation errors."""
    new_G_R = []
    for i, cam in enumerate(cameras):
        target_I = frames[i]
        target_D = depth_maps[i]
        rendered_A = render_albedo(G_A, cam)
        rendered_S = render_shading(G_S, cam)
        composite_diffuse = rendered_A * rendered_S
        residual = target_I - composite_diffuse
        
        high_diff_pixels = np.argwhere(np.abs(residual) > 0.1)
        for y, x in high_diff_pixels:
            depth_val = target_D[y, x]
            pos = unproject_pixel(cam, x, y, depth_val)
            new_G_R.append(create_gaussian(pos, use_sh=True, opacity=0.5))
    return new_G_R

def optimize_residual(G_A, G_S, G_R, frames, depth_maps, cameras, iterations):
    """Optimizes G_R using full model I = A * S + R (Phase 2)."""
    for _ in range(iterations):
        for i, cam in enumerate(cameras):
            target_I = frames[i]
            target_D = depth_maps[i]
            rendered_A = render_albedo(G_A, cam)
            rendered_S = render_shading(G_S, cam)
            rendered_R, rendered_D = render_gaussians(G_R, cam)
            composite_full = (rendered_A * rendered_S) + rendered_R
            
            inv_target = 1.0 / (1.0 + target_I)
            inv_pred = 1.0 / (1.0 + composite_full)
            L_photometric = l1_loss(inv_target, inv_pred)
            L_depth = l1_loss(rendered_D, target_D)
            L_scale = mean_scale(G_R)
            
            loss = L_photometric + L_depth + L_scale
            update_gaussians(G_R, loss)
            densify_gaussians(G_R, cam)

# Self-contained helper functions
def apply_inverse_gamma(img, gamma=2.2):
    return np.power(img, gamma)

def apply_undistortion(img_list, cameras):
    return [cam.undistort(img) for img, cam in zip(img_list, cameras)]

def process_diffusion_chunks(model, frames, chunk_size=64, shift=32):
    albedo_maps = []
    for i in range(0, len(frames), shift):
        chunk = frames[i : i + chunk_size]
        albedo_maps.extend(model.process_chunk(chunk))
    return albedo_maps

def initialize_gaussians(points, color_activation='linear'):
    return Gaussians(points, color_activation=color_activation)

def render_gaussians(G, camera):
    color, depth = camera.rasterize(G)
    return color, depth

def render_albedo(G_A, camera):
    return render_gaussians(G_A, camera)[0]

def render_shading(G_S, camera):
    return render_gaussians(G_S, camera)[0]

def l1_loss(a, b):
    return np.mean(np.abs(a - b))

def d_ssim_loss(a, b):
    return 1.0 - ssim(a, b)

def mean_scale(G):
    return np.mean(G.scales)

def max_color_range(G):
    return np.max(G.colors, axis=1) - np.min(G.colors, axis=1)

def update_gaussians(G, loss):
    G.optimizer.step()

def densify_gaussians(G, camera):
    G.densify(camera)

def unproject_pixel(camera, x, y, depth):
    return camera.unproject(x, y, depth)

def create_gaussian(pos, use_sh=True, opacity=0.5):
    return Gaussian(position=pos, use_sh=use_sh, opacity=opacity)
```

## Operating characteristics
- **Time Complexity:** Training requires significantly longer than vanilla 3DGS due to additional render calls per layer [S1]. For example, on the Basement 1 scene, the full method takes 00:28:30 compared to 00:06:56 for vanilla 3DGS [S1]. Basement 2 takes 00:20:51 versus 00:06:14, Basement 3 takes 00:25:55 versus 00:04:55, and the synthetic room takes 00:27:11 versus 00:05:10 [S1].
- **Memory Complexity:** Requires storing three independent Gaussian sets, increasing the total primitive count relative to vanilla 3DGS (e.g., 2.185M vs 1.558M for Basement 1) [S1].
- **Rendering:** Requires two render calls for the diffuse scene (Albedo + Shading) and three for the full scene (Albedo + Shading + Residual) [S1].
- **Strengths:** Enables multi-view consistent albedo editing without altering lighting, and better captures misaligned sharp details of each intrinsic component [S1].
- **Limitations:** Slower rendering and longer training times compared to vanilla 3DGS [S1].

## Background
This method extends intrinsic image decomposition to radiance fields represented with Gaussian splats [S1]. It builds on the intrinsic image formation model $I = A \times S + R$ [S1]. The approach was proposed to address the limitations of prior work that optimized a single set of Gaussians or MLPs for all intrinsic quantities, which struggled with misaligned sharp details [S1]. The method uses data-driven predictions from video diffusion models to guide the optimization [S1].

## Sources
[S1] Intrinsic decomposition and editing of 3D Gaussian splats, https://doi.org/10.1145/3804495, fetched 2026-10-27
