# DN-Splatter

Also called: DN-Splatter Regularization and Initialization, Depth and Normal Priors for Gaussian Splatting

## Overview
DN-Splatter is a method that enhances 3D Gaussian Splatting (3DGS) by incorporating depth and normal priors to improve geometric reconstruction and photorealism in challenging indoor scenes [S2]. It addresses the lack of geometric constraints in standard 3DGS, which often leads to artifacts in textureless regions and poor mesh quality [S2]. Unlike sibling methods that may rely solely on implicit geometry or complex SDF alignments, DN-Splatter explicitly regularizes Gaussian positions and orientations using sensor or monocular depth and normal cues, enabling direct mesh extraction via Poisson surface reconstruction [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of training images (RGB), corresponding depth maps (from sensors like iPhone LiDAR or monocular prediction networks), and optionally normal maps (from monocular prediction networks) [S2]. The method builds upon the standard 3DGS representation [S2].
*   **Outputs:** Optimized 3D Gaussian parameters (means $\mu$, covariances $\Sigma$, opacities $\alpha$, colors $c$) and a mesh extracted from the optimized Gaussians [S2].

**Data Structures:**
The method uses the standard 3DGS primitive structure [S2]:
*   Mean position $\mu_i \in \mathbb{R}^3$ [S2]
*   Covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$, decomposed into scaling vector $s_i \in \mathbb{R}^3$ and rotation quaternion $q_i \in \mathbb{R}^4$ [S2]
*   Opacity $\alpha_i \in \mathbb{R}$ [S2]
*   Color $c_i \in \mathbb{R}^3$ (represented as spherical harmonics coefficients in standard 3DGS, but simplified to RGB for loss calculation) [S2]

**Initialization:**
The Gaussian scene is initialized using dense depth information back-projected into 3D space [S2].
1.  Sensor depth readings from the training dataset are back-projected using camera intrinsics and extrinsics to generate 3D points [S2].
2.  A Gaussian is placed at each back-projected point [S2].
3.  The number of initialized Gaussians is typically 1 million (1M) for sensor depth initialization, which outperforms sparse COLMAP SfM initialization (approx. 54.8K points) in both mesh and novel-view synthesis metrics [S2].

**Rendering:**
Depth and color are rendered simultaneously in a single CUDA kernel forward pass to improve speed [S2].
1.  **Depth Rendering:** Per-pixel z-depth estimates $\hat{D}$ are rendered using the discrete volume rendering approximation [S2]:
    $$ \hat{D}_{uv} = \sum_{i \in M} d_i \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j) $$
    where $M$ is the set of Gaussians contributing to pixel $(u,v)$, and $d_i$ is the $i$-th Gaussian's z-depth coordinate in view space [S2].
2.  **Transmittance Normalization:** Since 3DGS uses a single global sort rather than per-pixel sorting, the depth rendering is an approximation [S2]. To correct for pixels where accumulated transmittance $T_i \neq 1$, depth estimates are normalized by the final accumulated transmittance per pixel [S2]:
    $$ \hat{D}_{uv}^{\text{norm}} = \frac{\hat{D}_{uv}}{T_{uv}} $$
    where $T_{uv}$ is the accumulated transmittance for pixel $(u,v)$ [S2].
3.  **Normal Rendering:** Normal directions are extracted from the Gaussians and rendered via alpha compositing to align them with scene geometry [S2]. The rendered normal $\hat{\mathbf{n}}_{uv}$ is computed as:
    $$ \hat{\mathbf{n}}_{uv} = \frac{\sum_{i \in M} \mathbf{n}_i \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)}{\sum_{i \in M} \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)} $$
    where $\mathbf{n}_i$ is the normal vector of Gaussian $i$ [S2].

**Regularization Losses:**
The optimization minimizes a total loss comprising photometric loss and geometric regularization losses [S2].

1.  **Gradient-Aware Depth Loss ($L_{\hat{D}}$):**
    Standard depth losses (MSE, L1, LogL1) struggle with edge uncertainties from raw sensor captures [S2]. DN-Splatter proposes an adaptive depth loss that lowers the penalty in regions with large RGB image gradients (edges) [S2].
    $$ L_{\hat{D}} = \sum_{uv} w_{uv} \left| \log(\hat{D}_{uv}^{\text{norm}}) - \log(D_{\text{gt}, uv}) \right| $$
    where $D_{\text{gt}}$ is the ground truth sensor depth, and $w_{uv}$ is a weight inversely proportional to the RGB image gradient magnitude [S2]. A logarithmic penalty is used instead of linear or quadratic to ensure smoother reconstructions [S2].

2.  **Normal Loss ($L_{\hat{N}}$):**
    This loss aligns the Gaussians along the scene geometry using target normals $\mathbf{n}_{\text{target}}$ (from monocular networks) [S2].
    $$ L_{\hat{N}} = \sum_{uv} \left\| \hat{\mathbf{n}}_{uv} - \mathbf{n}_{\text{target}, uv} \right\|_1 + \left(1 - \hat{\mathbf{n}}_{uv} \cdot \mathbf{n}_{\text{target}, uv}\right) $$
    [S2].

3.  **Normal Smoothing Prior ($L_{\text{smooth}}$):**
    An optional prior added to better align nearby Gaussians and improve normal-completeness for Poisson meshing [S2].
    $$ L_{\text{smooth}} = \sum_{uv} \left\| \hat{\mathbf{n}}_{uv} - \text{mean}(\hat{\mathbf{n}}_{\text{neighbors}}) \right\|_2^2 $$
    [S2].

**Optimization:**
The Gaussian parameters are updated via gradient descent to minimize the total loss [S2].
$$ \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{RGB}} + \lambda_D L_{\hat{D}} + \lambda_N L_{\hat{N}} + \lambda_S L_{\text{smooth}} $$
where $\lambda_D, \lambda_N, \lambda_S$ are scalar hyperparameters [S2]. The method uses 30,000 training iterations [S2].

**Mesh Extraction:**
After optimization, meshes are extracted directly from the Gaussian scene using Poisson surface reconstruction [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch

def back_project_depth(depth_map, pose, intrinsics):
    """Back-project a depth map to 3D points using camera pose and intrinsics."""
    h, w = depth_map.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    fx, fy, cx, cy = intrinsics
    z = depth_map
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    points_cam = np.stack([x, y, z], axis=-1)
    points_world = (pose[:3, :3] @ points_cam.reshape(-1, 3).T).T + pose[:3, 3]
    return points_world.reshape(h, w, 3)

def initialize_gaussians(points_3d, num_target=1000000):
    """Initialize Gaussians at back-projected points with standard 3DGS parameters."""
    # Sample points if more than target, or pad if fewer
    indices = np.random.choice(points_3d.shape[0] * points_3d.shape[1], num_target, replace=False)
    means = points_3d.reshape(-1, 3)[indices]
    # Standard initialization: small scale, unit quaternion, high opacity, white color
    scales = np.tile(np.log(0.1), (num_target, 3))
    quats = np.tile([1.0, 0.0, 0.0, 0.0], (num_target, 1))
    opacities = np.ones(num_target)
    colors = np.ones((num_target, 3))
    return {"means": torch.tensor(means, dtype=torch.float32, requires_grad=True),
            "scales": torch.tensor(scales, dtype=torch.float32, requires_grad=True),
            "quats": torch.tensor(quats, dtype=torch.float32, requires_grad=True),
            "opacities": torch.tensor(opacities, dtype=torch.float32, requires_grad=True),
            "colors": torch.tensor(colors, dtype=torch.float32, requires_grad=True)}

def render_gaussians(gaussians, pose, intrinsics, img_h, img_w):
    """Simulate single-pass rasterization of color and depth with global sort."""
    # Convert to view space
    means_v = (pose[:3, :3] @ gaussians["means"].T).T + pose[:3, 3]
    depths = means_v[:, 2]
    # Global sort by depth
    sort_idx = torch.argsort(depths)
    sorted_means = means_v[sort_idx]
    sorted_opacities = gaussians["opacities"][sort_idx]
    
    # Project to 2D (simplified orthographic for pseudocode clarity)
    u = (sorted_means[:, 0] * intrinsics[0] / sorted_means[:, 2]) + intrinsics[2]
    v = (sorted_means[:, 1] * intrinsics[1] / sorted_means[:, 2]) + intrinsics[3]
    
    # Rasterize
    color_acc = torch.zeros((img_h, img_w, 3))
    depth_acc = torch.zeros((img_h, img_w))
    transmittance = torch.ones((img_h, img_w))
    
    for i in range(len(sort_idx)):
        mu, alpha = u[i], v[i], sorted_opacities[i].item()
        if 0 <= mu < img_w and 0 <= v < img_h:
            t = transmittance[v, mu]
            c = sorted_means[i, :3] # Simplified color lookup
            d = sorted_means[i, 2]
            weight = alpha * t
            color_acc[v, mu] = color_acc[v, mu] * (1 - weight) + c * weight
            depth_acc[v, mu] = depth_acc[v, mu] * (1 - weight) + d * weight
            transmittance[v, mu] *= (1 - alpha)
            
    return color_acc, depth_acc, transmittance

def compute_gradient_magnitude(rgb_img):
    """Compute gradient magnitude using Sobel operators."""
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    rgb = rgb_img.permute(2, 0, 1).unsqueeze(0)
    gx = torch.nn.functional.conv2d(rgb, sobel_x, padding=1)
    gy = torch.nn.functional.conv2d(rgb, sobel_y, padding=1)
    return torch.sqrt(gx**2 + gy**2 + 1e-6)

def render_normals(gaussians, pose, intrinsics, img_h, img_w):
    """Render normals via alpha compositing (simplified)."""
    # In practice, normals are transformed to view space and composited similarly to depth
    # Returns normalized vector field
    return torch.zeros((img_h, img_w, 3)) # Placeholder for actual compositing logic

def smoothness_loss(normals):
    """Compute smoothing prior over local neighborhood."""
    kernel = torch.ones((1, 1, 3, 3)) / 9.0
    n_flat = normals.permute(2, 0, 1).unsqueeze(0)
    local_mean = torch.nn.functional.conv2d(n_flat, kernel, padding=1).permute(0, 2, 3, 1)
    return torch.mean((normals - local_mean)**2)

def adaptive_densification(gaussians, training_images, camera_poses, intrinsics):
    """Standard 3DGS split/prune based on gradient magnitude and opacity thresholds."""
    # Implements gradient-based splitting and opacity-based pruning [G]
    return gaussians

def extract_surface_from_gaussians(gaussians):
    """Sample points on Gaussian surfaces for meshing."""
    # Samples points along Gaussian axes weighted by opacity
    return gaussians["means"], torch.zeros_like(gaussians["means"])

def poisson_reconstruction(points, normals):
    """Standard Poisson surface reconstruction algorithm."""
    return "MeshObject"

def dn_splatter_optimization(training_images, training_depths, training_normals, camera_poses, intrinsics):
    # 1. Initialization
    points_3d = back_project_depth(training_depths[0], camera_poses[0], intrinsics[0])
    gaussians = initialize_gaussians(points_3d, num_target=1000000)
    
    # 2. Optimization Loop
    for iteration in range(30000):
        idx = np.random.randint(len(training_images))
        rgb_gt = training_images[idx]
        depth_gt = training_depths[idx]
        normal_gt = training_normals[idx]
        pose = camera_poses[idx]
        
        # 3. Forward Pass: Render Depth and Color simultaneously
        rgb_pred, depth_pred_raw, transmittance = render_gaussians(gaussians, pose, intrinsics, *training_images[0].shape[:2])
        
        # Normalize depth by transmittance to handle global sort approximation
        depth_pred = depth_pred_raw / (transmittance + 1e-6)
        
        # 4. Compute Losses
        # Photometric Loss (Standard 3DGS L1/SSIM)
        loss_rgb = torch.mean(torch.abs(rgb_pred - rgb_gt))
        
        # Gradient-Aware Depth Loss
        rgb_grad = compute_gradient_magnitude(rgb_pred)
        depth_weight = 1.0 / (1.0 + rgb_grad)
        depth_diff = torch.log(depth_pred + 1e-6) - torch.log(depth_gt + 1e-6)
        loss_depth = torch.sum(depth_weight * torch.abs(depth_diff))
        
        # Normal Loss
        normal_pred = render_normals(gaussians, pose, intrinsics, *training_images[0].shape[:2])
        loss_normal = torch.mean(torch.abs(normal_pred - normal_gt)) + torch.mean(1.0 - torch.sum(normal_pred * normal_gt, dim=-1))
        
        # Normal Smoothing Prior (Optional)
        loss_smooth = smoothness_loss(normal_pred)
        
        # Total Loss
        total_loss = loss_rgb + 0.5 * loss_depth + 0.5 * loss_normal + 0.1 * loss_smooth
        
        # 5. Backward Pass
        total_loss.backward()
        
        # 6. Update Gaussians (Adam optimizer step)
        with torch.no_grad():
            for key in gaussians:
                if gaussians[key].grad is not None:
                    gaussians[key].data -= 0.001 * gaussians[key].grad
                    gaussians[key].grad.zero_()
        
        # 7. Adaptive Densification (Interleaved)
        if iteration % 100 == 0:
            gaussians = adaptive_densification(gaussians, training_images, camera_poses, intrinsics)
            
    return gaussians

def extract_mesh(gaussians):
    points, normals = extract_surface_from_gaussians(gaussians)
    mesh = poisson_reconstruction(points, normals)
    return mesh
```

## Operating characteristics
*   **Time Complexity:** Training takes approximately 17.9 minutes on an Nvidia 4090 GPU for 30,000 iterations on the MuSHRoom dataset [S2]. The simultaneous rasterization of color and depth improves inference and training speed compared to separate rendering steps [S2].
*   **Memory Complexity:** Uses 1M Gaussians for initialization with sensor depth [S2].
*   **Performance:** On the MuSHRoom left test set, DN-Splatter achieves Abs Rel 0.0228, Sq Rel 0.0089, RMSE 0.1280, $\delta<1.25$ 0.9854, PSNR 24.58, and SSIM 0.8558 [S2]. On ScanNet++, it achieves competitive mesh metrics (C-L1 0.0940, NC 0.8316, F1 0.7658) [S2].
*   **Strengths:** Significantly improves reconstruction in ambiguous, textureless regions; enables direct mesh extraction with high normal-completeness; sensor depth initialization outperforms COLMAP SfM [S2].
*   **Limitations:** Relies on the availability of sensor or monocular depth/normal priors; sensor depths suffer from low resolution and inaccuracies at object edges [S2]. Monocular depth supervision is inferior to direct sensor depth supervision [S2].
*   **When to use:** When high-fidelity geometric reconstruction and mesh extraction are required for indoor scenes, especially those with textureless regions, and sensor depth data is available [S2].

## Background
DN-Splatter was introduced by Matias Turkulainen, Xuqian Ren, Iaroslav Melekhov, Otto Seiskari, Esa Rahtu, and Juho Kannala [S2]. It was presented at WACV 2025 (arXiv:2403.17822v3, Nov 2024) [S2]. The method addresses the challenges of reconstructing everyday indoor scenes for VR/AR applications, where standard 3DGS often fails to achieve both photorealism and geometric precision [S2]. It builds on the 3DGS framework [S2] and incorporates insights from prior work on depth and normal regularization [S2].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing, https://doi.org/10.1109/wacv61041.2025.00241, fetched 2026-10-26
