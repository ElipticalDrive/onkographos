# TensoIR

Also called: TensoRF-based inverse rendering, Tensorial Inverse Rendering

## Overview
TensoIR is a differentiable inverse rendering method that reconstructs geometry, material properties (albedo, roughness), and lighting from multi-view images by combining radiance field rendering with physically-based shading [S1]. It solves the problem of jointly optimizing scene appearance and illumination without explicit geometry inputs, leveraging the efficiency of tensor factorization [S1]. It differs from its parent [TensoRF Training Loop](8644-tensorf-training-loop.md) by introducing a physically-based rendering path that estimates surface points from volume density and computes indirect lighting via secondary ray sampling, while maintaining the low-rank tensor structure for memory efficiency [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view images of a static scene, camera poses, and optionally environmental maps for relighting [S1].
*   **Outputs:** Density field, appearance field, normal field, BRDF parameters (albedo, roughness), and estimated lighting [S1].

**Data Structures:**
The method uses tensor factorization for the radiance field [S1].
*   **Density Tensor:** Uses 48 tensor components, distributed as 16 components per dimension ($16 \times 16 \times 16$) [S1].
*   **Appearance Tensor:** Uses 144 tensor components, distributed as 48 components per dimension ($48 \times 48 \times 48$) [S1].
*   **Spatial Resolution:** Typically $300^3$ [S1]. For complex thin structures (e.g., Ficus), $400^3$ is used [S1].
*   **MLP Decoder:** A two-layer MLP with 128 channels in each hidden layer and ReLU activation [S1].
    *   **Radiance Net:** Inputs are appearance feature and viewing direction [S1].
    *   **Normal Net & BRDF Net:** Inputs are intrinsic feature and 3D location [S1].
    *   **Encoding:** Frequency encoding is applied to directions and locations [S1].

**Algorithm Steps:**

1.  **AlphaMask Generation (Pre-training):** Run radiance field rendering only (no physically-based rendering) for the first 10,000 iterations [S1]. Generate an alpha mask to identify empty space [S1]. This step takes approximately 5 minutes and reduces GPU memory usage, allowing larger batch sizes later [S1].
2.  **Ray Sampling:** Sample camera rays with a batch size of 4096 rays (enabled by the alpha mask) [S1]. For a grid resolution of $300^3$, sample approximately 1000 points per ray [S1].
3.  **Radiance Field Rendering:** Compute volume density $\sigma_j$ and view-dependent radiance $c_j$ for each sample point $j$ along the ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [S1]. Calculate transmittance $T_j$ and rendering weights $w_j$:
    $$ T_j = \exp\left(-\sum_{q=1}^{j-1} \sigma_q \delta_q\right) $$
    $$ w_j = T_j (1 - \exp(-\sigma_j \delta_j)) $$
    Compute radiance field color $C_{\text{RF}}$:
    $$ C_{\text{RF}}(\mathbf{o}, \mathbf{d}) = \sum_{j=1}^N w_j c_j $$
4.  **Surface Point Estimation:** Estimate the expected surface intersection point $\hat{\mathbf{x}}$ using the weighted sum of sample positions:
    $$ \hat{\mathbf{x}} = \sum_{j=1}^N w_j \mathbf{r}(t_j) $$
5.  **Physically-Based Rendering (PBR):** At surface point $\hat{\mathbf{x}}$, compute shading color $C_{\text{PB}}$ using the rendering equation:
    $$ C_{\text{PB}}(\hat{\mathbf{x}}, \mathbf{d}) = \int_{\Omega} L_i(\hat{\mathbf{x}}, \boldsymbol{\omega}_i) f_r(\hat{\mathbf{x}}, \boldsymbol{\omega}_i, \mathbf{d}, \boldsymbol{\beta}) (\boldsymbol{\omega}_i \cdot \mathbf{n}) d\boldsymbol{\omega}_i $$
    where $L_i$ is incident illumination, $f_r$ is the BRDF, $\boldsymbol{\beta}$ are material parameters, and $\mathbf{n}$ is the normal [S1].
    *   **Visibility and Indirect Lighting Calculation:** Sample 512 secondary rays from $\hat{\mathbf{x}}$ [S1]. Filter rays: only keep those in the upper hemisphere relative to the surface normal $\mathbf{n}$ (256 rays) [S1]. Points per secondary ray: 96 [S1]. Direction generation: stratified sampling by dividing the environmental map into equal 2D area grids and picking a random direction per grid [S1]. Gradients for visibility and indirect lighting are detached to save memory [S1].
6.  **Relighting Sampling (Optional):** If ground-truth environmental maps are available for relighting, use lighting-intensity importance sampling instead of stratified sampling to prioritize directions with stronger lighting [S1].
7.  **Loss Computation:**
    *   **Radiance Field Loss:** Compare $C_{\text{RF}}$ with ground truth. Weight $\alpha_{RF} = 1.0$ [S1].
    *   **Physically-Based Loss:** Compare $C_{\text{PB}}$ with ground truth. Weight $\alpha_{PB} = 0.2$ [S1].
    *   **BRDF Smoothness Loss ($\ell_\beta$):** Encourage spatial coherence of material properties.
        $$ \ell_\beta = \sum_{j, \mathbf{x}=\mathbf{r}(t_j)} w_j \left\| \frac{\beta_{\mathbf{x}} - \beta_{\mathbf{x}+\xi}}{\max(\beta_{\mathbf{x}}, \beta_{\mathbf{x}+\xi})} \right\|_2^2 $$
        where $\xi$ is a random translation vector from a normal distribution (mean 0, variance 0.01) [S1]. Weight: 0.001 [S1].
    *   **Normal Back-Facing Loss ($\ell_d$):** Penalize normals facing away from the camera.
        $$ \ell_d = \sum_j w_j \max(0, \mathbf{n}_j \cdot \mathbf{d}) $$
        Weight $\alpha_n \in [4 \times 10^{-4}, 6 \times 10^{-3}]$ [S1].
8.  **Optimization:** Use Adam optimizer [S1]. Initial learning rate: 0.02 for tensor factors, 0.001 for MLPs [S1]. Total iterations: 80,000 [S1]. Coarse-to-fine reconstruction: start from $128^3$, upsample vectors linearly and matrices bilinearly at steps 10000, 20000, 30000, 40000 to final resolution ($300^3$ or $400^3$), with voxels interpolated linearly in logarithmic space [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import math

class TwoLayerMLP(nn.Module):
    def __init__(self, hidden_channels=128):
        super().__init__()
        self.fc1 = nn.Linear(hidden_channels, hidden_channels)
        self.fc2 = nn.Linear(hidden_channels, hidden_channels)
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(self.fc2(self.relu(self.fc1(x))))

def tensoir_training(scene_data, num_iterations=80000):
    # Initialization
    density_tensor = nn.Parameter(torch.randn(16, 16, 16, 128))
    appearance_tensor = nn.Parameter(torch.randn(48, 48, 48, 128))
    mlp_decoder = TwoLayerMLP(hidden_channels=128)
    optimizer = torch.optim.Adam(list(density_tensor.parameters()) + list(appearance_tensor.parameters()) + list(mlp_decoder.parameters()), lr=0.02)
    mlp_optimizer = torch.optim.Adam(mlp_decoder.parameters(), lr=0.001)
    alpha_mask = None
    current_resolution = 128
    final_resolution = 300

    # Phase 1: AlphaMask Generation (First 10k iterations)
    for step in range(10000):
        rays = sample_camera_rays(batch_size=4096)
        colors_rf = render_radiance_field(rays, density_tensor, appearance_tensor, mlp_decoder, current_resolution)
        loss = torch.mean((colors_rf - scene_data.gt_images) ** 2)
        loss.backward()
        optimizer.step()
        mlp_optimizer.step()
        optimizer.zero_grad()
        mlp_optimizer.zero_grad()

        if step % 1000 == 0:
            alpha_mask = generate_alpha_mask(density_tensor, resolution=current_resolution)

    # Phase 2: Coarse-to-Fine Upsampling and PBR Training
    upsampling_steps = [10000, 20000, 30000, 40000]
    points_per_ray = 1000 # For 300^3 grid

    for step in range(10000, num_iterations):
        # Coarse-to-fine upsampling
        if step in upsampling_steps:
            current_resolution = interpolate_resolution(current_resolution, final_resolution, step, upsampling_steps)
            density_tensor = upsample_tensor(density_tensor, current_resolution, mode='linear')
            appearance_tensor = upsample_tensor(appearance_tensor, current_resolution, mode='bilinear')

        rays = sample_camera_rays(batch_size=4096, alpha_mask=alpha_mask)
        samples = sample_points_along_rays(rays, points_per_ray)

        # Radiance Field Rendering
        sigma, c = query_radiance_field(samples, density_tensor, appearance_tensor, mlp_decoder)
        delta = samples.delta
        T = torch.exp(-torch.cumsum(sigma * delta, dim=1)[:, :-1])
        T = torch.cat([torch.ones_like(T[:, :1]), T], dim=1)
        w = T[:, 1:] * (1.0 - torch.exp(-sigma * delta))
        colors_rf = torch.sum(w * c, dim=1)

        # Surface Point Estimation
        surface_points = torch.sum(w.unsqueeze(-1) * samples.positions, dim=1)

        # Physically-Based Rendering
        normals, brdf_params = query_material_properties(surface_points, appearance_tensor, mlp_decoder)

        # Secondary Ray Sampling for Indirect Lighting
        secondary_rays = sample_secondary_rays(surface_points, normals, num_rays=512)
        valid_secondary_rays = filter_upper_hemisphere(secondary_rays, normals)

        with torch.no_grad():
            visibility = compute_visibility(valid_secondary_rays, density_tensor)
            indirect_lighting = compute_indirect_lighting(valid_secondary_rays, density_tensor, appearance_tensor)

        colors_pb = compute_pbr_color(surface_points, normals, brdf_params, visibility, indirect_lighting)

        # Loss Computation
        loss_rf = torch.mean((colors_rf - scene_data.gt_images) ** 2) * 1.0
        loss_pb = torch.mean((colors_pb - scene_data.gt_images) ** 2) * 0.2
        loss_beta = compute_brdf_smoothness_loss(brdf_params, w) * 0.001
        loss_d = compute_normal_backfacing_loss(normals, rays.direction, w) * alpha_n

        total_loss = loss_rf + loss_pb + loss_beta + loss_d
        total_loss.backward()
        optimizer.step()
        mlp_optimizer.step()
        optimizer.zero_grad()
        mlp_optimizer.zero_grad()

# Helper functions (standard operations)
def sample_camera_rays(batch_size, alpha_mask=None):
    # Generate batch_size camera rays from scene_data.cameras
    # Apply alpha_mask to filter rays passing through empty space
    pass

def render_radiance_field(rays, density_tensor, appearance_tensor, mlp_decoder, resolution):
    # Standard volume rendering loop using query_radiance_field and compositing
    pass

def generate_alpha_mask(density_tensor, resolution):
    # Render density field, threshold transmittance to create binary mask
    pass

def interpolate_resolution(current, final, step, steps):
    # Linear interpolation of resolution between current and final based on step index
    pass

def upsample_tensor(tensor, new_res, mode='linear'):
    # Interpolate tensor factors: linear for vectors, bilinear for matrices
    # Voxels interpolated linearly in logarithmic space
    pass

def sample_points_along_rays(rays, num_points):
    # Uniformly sample num_points along each ray's near/far bounds
    pass

def query_radiance_field(samples, density_tensor, appearance_tensor, mlp_decoder):
    # Decode density and color from tensor factors + MLP decoder
    pass

def query_material_properties(points, appearance_tensor, mlp_decoder):
    # Decode normals and BRDF parameters from intrinsic features + MLP
    pass

def filter_upper_hemisphere(secondary_rays, normals):
    # Keep rays where dot(ray_dir, normal) > 0
    pass

def compute_visibility(secondary_rays, density_tensor):
    # Render transmittance along secondary rays
    pass

def compute_indirect_lighting(secondary_rays, density_tensor, appearance_tensor):
    # Render color along secondary rays for indirect illumination
    pass

def compute_pbr_color(surface_points, normals, brdf_params, visibility, indirect_lighting):
    # Evaluate rendering equation integral using visibility and indirect_lighting
    pass

def compute_brdf_smoothness_loss(brdf_params, weights):
    # Compute relative difference loss with random perturbation xi
    pass

def compute_normal_backfacing_loss(normals, ray_dirs, weights):
    # Compute max(0, dot(normal, ray_dir)) loss
    pass
```

## Subtopics

### [TensoIR Incident Illumination Calculation](22914-tensoir-incident-illumination-calculation.md)
This method computes the incident illumination $L_i$ at a surface point $\hat{\mathbf{x}}$ for a specific direction $\boldsymbol{\omega}_i$ by combining direct lighting with physically-based indirect effects. It solves the problem of accurately modeling secondary shading (bounces) in inverse rendering without the prohibitive computational cost of traditional neural radiance field (NeRF) methods. It differs from its parent [TensoIR](22896-tensoir.md) by explicitly separating the visibility and indirect components using the radiance field's own transmittance and color outputs, enabling efficient online Monte Carlo integration via tensor factorization.

### TensoIR Surface Point Estimation
This method estimates the 3D surface point $\hat{\mathbf{x}}$ for physically-based rendering by calculating the rendering weight $w_j$ for each sample point $j$ using the transmittance and density, and then computing the expected surface intersection point as the weighted sum of sample positions [S1]. It differs from its siblings by providing a differentiable approximation of surface geometry directly from the volume density, which is then used as the anchor for physically-based shading calculations [S1].

## Operating characteristics
*   **Time Complexity:** Training takes approximately 5 hours on an RTX 2080 Ti (11 GB) for 80k iterations [S1]. The first 10k iterations are fast (~5 minutes) as they only involve radiance field rendering [S1].
*   **Memory Complexity:** The use of tensor factorization (48 components for density, 144 for appearance) significantly reduces memory compared to dense voxel grids [S1]. The alpha mask generation allows increasing the batch size from 1024 to 4096 rays, improving throughput [S1].
*   **Performance:** On synthetic datasets, TensoIR achieves higher PSNR and SSIM for novel view synthesis and relighting compared to baselines like NeRFactor and InvRender [S1]. For example, on the Ficus scene, it achieves a PSNR of 27.130 for novel view synthesis and 24.296 for relighting, outperforming NeRFactor (21.664 and 20.684 respectively) [S1].
*   **Strengths:** Efficient memory usage due to tensor factorization; accurate material and lighting estimation; ability to handle complex thin structures with higher resolution ($400^3$) [S1].
*   **Limitations:** Requires careful tuning of loss weights (e.g., $\alpha_n$) to balance normal accuracy and high-frequency detail; large $\alpha_n$ can damage high-frequency detail prediction [S1].

## Background
TensoIR was introduced in the paper "TensoIR: Tensorial Inverse Rendering" [S1]. It builds upon the TensoRF framework, which uses tensor decomposition for efficient radiance field representation [S1]. The method was developed to address the limitations of previous inverse rendering methods that either lacked efficiency or struggled with accurate material and lighting estimation [S1]. It is used in computer vision and graphics for tasks such as novel view synthesis, relighting, and 3D reconstruction from multi-view images [S1].

## Sources
[S1] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
