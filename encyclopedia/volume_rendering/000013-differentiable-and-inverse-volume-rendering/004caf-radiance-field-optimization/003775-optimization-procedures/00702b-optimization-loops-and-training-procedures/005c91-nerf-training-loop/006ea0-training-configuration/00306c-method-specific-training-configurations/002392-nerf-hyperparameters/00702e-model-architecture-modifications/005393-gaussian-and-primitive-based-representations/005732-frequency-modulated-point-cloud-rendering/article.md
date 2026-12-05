# Frequency-Modulated Point Cloud Rendering

Also called: AFNet, Adaptive Frequency Net, FreqPCR, Frequency-Modulated Radiance Mapping

## Overview
Frequency-Modulated Point Cloud Rendering is a pipeline that renders point clouds using an Adaptive Frequency Net (AFNet) to modulate implicit radiance signals with local texture frequency encoding, enabling high-fidelity local detail reconstruction, real-time rendering, and user-friendly editing [S1]. It sets itself apart from standard NeRF-based methods by replacing the global spectral bias of ReLU MLPs with local frequency adaptation, allowing it to render sharper textures at 1700× the speed of NeRF [S1]. It differs from other primitive-based representations by explicitly optimizing point cloud geometry via opacity learning and supporting direct point cloud manipulation for editing [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D points, camera parameters, and target images [S1].
*   **Output:** Rendered RGB images, depth maps, and optionally edited point clouds or deformation fields [S1].

**Data Structures:**
*   **Point Cloud:** Each point $p_i$ has a 3D position $\mathbf{p}_i \in \mathbb{R}^3$ [S1].
*   **Feature Vector:** Each point maintains an input feature $\mathbf{X}^{(i)} \in \mathbb{R}^{M \times C}$, where $M$ is the point count and $C$ is the feature dimension [S1].
*   **Opacity:** Each point $i$ has a scalar opacity $\alpha_i \in [0, 1]$ learned during preprocessing [S1].
*   **AFNet Parameters:** For each layer $i$ of the radiance mapping network, the hypernetwork predicts adaptive frequencies $\omega^{(i)} \in \mathbb{R}^{M \times 1}$ and phases $\phi^{(i)} \in \mathbb{R}^{M \times 1}$, one per point [S1].

**Preprocessing: Geometry Optimization**
Standard surface point-based works fail to optimize geometry because they keep only the closest point as a surface estimation for each ray [S1]. To fix this, the method uses volume rendering as a preprocessing module [S1]. It keeps multiple points in the pixel buffer per ray and learns the opacity $\alpha_i$ of each point based on volume rendering [S1]. This optimization improves rendering PSNR by 2-4dB for poorly reconstructed scenes and avoids artifacts [S1].

**Radiance Mapping with AFNet**
The core module is the Adaptive Frequency Net (AFNet) [S1]. It uses a hypernetwork to predict local frequency and phase parameters for each point, which modulate the radiance signal via adaptive activation layers [S1].

1.  **Hypernetwork:** A two-layer MLP takes the spatial coordinates of each point as input and predicts the adaptive frequency $\omega^{(i)}$ and phase $\phi^{(i)}$ for the $i$-th layer of the radiance mapping network [S1].
2.  **Feature Propagation:** The input feature $\mathbf{X}^{(i)}$ for layer $i$ has shape $M \times C$ [S1].
3.  **Frequency Modulation:** The predicted parameters $\omega^{(i)}$ and $\phi^{(i)}$ are broadcast to dimensions $M \times C$ [S1]. The output $\mathbf{Y}^{(i)}$ is computed using the Hadamard product:
    $$
    \mathbf{Y}^{(i)} = \mathbf{X}^{(i)} \circ \sin(\omega^{(i)} \circ \mathbf{X}^{(i)} + \phi^{(i)})
    $$
    where $\circ$ denotes element-wise multiplication [S1].
4.  **Layer Structure:** The first layer uses a linear projection followed by the AF layer [S1]. Subsequent hidden layers use linear projections followed by the AF layer [S1]. The final layer outputs raw RGB values [S1].
5.  **Theoretical Justification:** The local frequency is measured by the derivative of color with respect to spatial coordinates [S1]. The frequency $\omega^{(i)}$ adapts the derivative by multiplying the feature $\mathbf{X}^{(i)}$, and the sine function constrains the numerical range [S1]. The final form $\mathbf{X}^{(i)} \circ \sin(\cdot)$ is borrowed from MFN [S1].

**Rendering**
Points are sorted by depth relative to the camera [G]. For each pixel, points are composited using standard alpha compositing [G]:
$$
C = \sum_{i \in \text{sorted points}} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
where $c_i$ is the RGB color predicted by the network for point $i$ [G].

**Object Editing**
For rigid object editing, the method follows deformation field construction [S1]. The point cloud acts as a bridge between user editing and the deformation field [S1]. Users edit the point cloud directly, and the deformation field between the original 3D space and the deformed space is obtained by querying the corresponding transformations performed on the point cloud [S1].

**Scene Composition**
To combine multiple scenes at the pixel level, a masking strategy based on the depth buffer is used to avoid cross-scene training [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class HyperNetwork(nn.Module):
    """Two-layer MLP hypernetwork to predict frequency and phase per point."""
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(3, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2)

    def forward(self, points):
        x = F.relu(self.fc1(points))
        params = self.fc2(x)
        return params[:, 0:1], params[:, 1:2]

class AdaptiveFrequencyLayer(nn.Module):
    """AFNet layer: Y = X * sin(omega * X + phi)."""
    def forward(self, X, omega, phi):
        return X * torch.sin(omega * X + phi)

class RadianceMappingNetwork(nn.Module):
    """Radiance mapping network with AF layers in hidden layers."""
    def __init__(self, input_dim=3, hidden_dim=256, output_dim=3, num_hidden_layers=3):
        super().__init__()
        self.num_hidden_layers = num_hidden_layers
        self.linears = nn.ModuleList([nn.Linear(input_dim, hidden_dim)])
        for _ in range(num_hidden_layers - 1):
            self.linears.append(nn.Linear(hidden_dim, hidden_dim))
        self.final_linear = nn.Linear(hidden_dim, output_dim)
        self.hypernetworks = nn.ModuleList([HyperNetwork() for _ in range(num_hidden_layers)])
        self.af_layers = nn.ModuleList([AdaptiveFrequencyLayer() for _ in range(num_hidden_layers)])

    def forward(self, points):
        x = self.linears[0](points)
        omega, phi = self.hypernetworks[0](points)
        x = self.af_layers[0](x, omega, phi)
        for i in range(1, self.num_hidden_layers):
            x = self.linears[i](x)
            omega, phi = self.hypernetworks[i](points)
            x = self.af_layers[i](x, omega, phi)
        return self.final_linear(x)

def volume_render_points(points_3d, colors, alphas, camera_matrix, image_width, image_height):
    """Standard volume rendering for point clouds [G]."""
    # Project 3D points to camera space and then to 2D image plane
    points_cam = points_3d @ camera_matrix[:3, :3].T + camera_matrix[:3, 3]
    points_2d = points_cam[:, :2] / points_cam[:, 2:3]
    points_2d = points_2d * torch.tensor([[image_width, image_height]], device=points_2d.device)
    
    # Initialize output buffers
    out_color = torch.zeros((image_height, image_width, 3), device=points_3d.device)
    out_depth = torch.zeros((image_height, image_width), device=points_3d.device)
    
    # Group points by pixel and sort by depth
    pixel_indices = points_2d.long()
    valid_mask = (pixel_indices[:, 0] >= 0) & (pixel_indices[:, 0] < image_width) & \
                 (pixel_indices[:, 1] >= 0) & (pixel_indices[:, 1] < image_height)
    pixel_indices = pixel_indices[valid_mask]
    colors = colors[valid_mask]
    alphas = alphas[valid_mask]
    depths = points_cam[valid_mask, 2]
    
    # Sort points by depth for each pixel
    sorted_indices = torch.argsort(depths, dim=0)
    pixel_indices = pixel_indices[sorted_indices]
    colors = colors[sorted_indices]
    alphas = alphas[sorted_indices]
    depths = depths[sorted_indices]
    
    # Composite using alpha blending
    for y in range(image_height):
        for x in range(image_width):
            mask = pixel_indices[:, 0] == x
            mask = mask & (pixel_indices[:, 1] == y)
            if not mask.any():
                continue
            p_colors = colors[mask]
            p_alphas = alphas[mask]
            p_depths = depths[mask]
            
            accumulated_color = torch.zeros(3, device=points_3d.device)
            accumulated_alpha = 0.0
            final_depth = 0.0
            
            for i in range(len(p_colors)):
                c = p_colors[i]
                a = p_alphas[i]
                accumulated_color = accumulated_color + c * a * (1 - accumulated_alpha)
                accumulated_alpha += a * (1 - accumulated_alpha)
                final_depth = p_depths[i]
                if accumulated_alpha > 0.999:
                    break
            
            out_color[y, x] = accumulated_color
            out_depth[y, x] = final_depth
            
    return out_color, out_depth
```

## Subtopics

### Differentiable Primitive Assembly
Focuses on assembling primitives with differentiable operations. Choose when explicit primitive geometry is required. [Differentiable Primitive Assembly](13657-differentiable-primitive-assembly.md)

### Viewing Direction Gaussian Splatting
Uses Gaussian splats with viewing direction dependence. Choose for high-quality rasterization with directional effects. [Viewing Direction Gaussian Splatting](14273-viewing-direction-gaussian-splatting.md)

### Point-NeRF Representation
Uses point clouds with NeRF-like MLPs but without frequency modulation. Choose for simpler implementations. [Point-NeRF Representation](15538-point-nerf-representation.md)

## Operating characteristics
*   **Time Complexity:** Real-time rendering speed of 39.27 FPS on the NeRF-Synthetic dataset [S1].
*   **Speed Comparison:** 1700× faster than NeRF and 37× faster than CCNeRF [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** High-fidelity local detail reconstruction, real-time rendering, user-friendly editing (object-level), and scene composition [S1].
*   **Limitations:** Standard MLPs with ReLU have strong spectral bias towards low-frequency signals, which this method mitigates but does not eliminate entirely for all frequencies [S1]. Previous surface point-based works could not optimize point cloud geometry, requiring the volume rendering preprocessing step [S1].

## Background
The method was proposed by Zhang et al. in 2023 [S1]. It addresses the limitation of standard MLPs with ReLU activation functions, which have a strong spectral bias towards reconstructing low-frequency signals, limiting high-frequency reconstruction in point cloud rendering [S1]. Previous surface point-based works could not optimize point cloud geometry because they kept only the closest point as a surface estimation for each ray [S1]. The method introduces an Adaptive Frequency Net (AFNet) based on the HyperNetwork architecture to learn local texture frequency encoding [S1]. It is used for VR/AR, video creation, and editable rendering [S1].

## Sources
[S1] Frequency-Modulated Point Cloud Rendering with Easy Editing, https://doi.org/10.1109/cvpr52729.2023.00020, fetched 2026-10-29
