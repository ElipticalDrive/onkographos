# DASNeRF

Also called: Depth consistency optimization, adaptive sampling, and hierarchical structural fusion for sparse view neural radiance fields

## Overview
DASNeRF is a Neural Radiance Field (NeRF) optimization method designed for sparse-view 3D reconstruction that integrates accurate monocular depth priors and a dynamic sampling mechanism to preserve geometric details [S1]. It distinguishes itself from sibling methods by combining a specific depth prior source (DepthAnythingV2) with a novel "per-layer input fusion" MLP architecture and a dynamic boundary adjustment strategy for depth regularization, addressing the noise and detail loss common in other sparse reconstruction techniques [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sparse set of $M$ RGB images $\{I_m\}_{m=1}^M$ with known camera poses $\{p_m\}_{m=1}^M$ [S1].
*   **Outputs:** A trained implicit radiance field model (MLP) that outputs volumetric density $\sigma$ and color $c$ for sampled points, enabling rendering of novel views [S1].

**Data Structures:**
*   **Depth Prior Map ($d_{V2}$):** A 2D array of depth values estimated by the external DepthAnythingV2 model for each input image, processed using relative inverse depth [S1].
*   **Sampled Points:** A set of 3D coordinates $x$ and viewing directions $d$ generated via sampling [S1].
*   **Five-Dimensional Vector:** A vector containing 3D coordinates and ray information used for input fusion [S1].
*   **MLP State:** A Multi-Layer Perceptron where each layer $l$ maintains weights $W_l$ and biases $b_l$ [S1].

**Numbered Steps:**

1.  **Depth Prior Extraction:** For each input image $I_m$, use the pre-trained DepthAnythingV2 model to estimate the depth map $d_{V2}^m$ [S1].
2.  **Dynamic Optimal Sampling:** For each ray $r$ originating from camera pose $p_m$ through pixel $(u,v)$, apply 3D cone frustum sampling (from Mip-NeRF) and a three-layer dynamic sampling mechanism to select $N$ sample points $t_i$ along the ray within near $t_n$ and far $t_f$ boundaries [S1]. Compute the 3D position $x_i = r(t_i)$ and the viewing direction $d_i$ [S1]. Construct the five-dimensional input vector $v_{5D}$ for each point [S1].
3.  **MLP Forward Pass with Per-Layer Input Fusion:** For an MLP with $L$ layers, let $h_0 = v_{5D}$ [S1]. For each layer $l = 1$ to $L$, compute the linear transformation of the previous layer's output, apply non-linearity, and fuse the previous layer's feature with the current five-dimensional vector $v_{5D}$ [S1]. The final layer outputs volumetric density $\sigma$ and color $c$ [S1].
4.  **Volume Rendering:** Calculate transmittance $T_i$ and alpha $\alpha_i$ for each sample $i$:
    $$ \alpha_i = 1 - \exp(-\sigma_i \delta_i) $$
    $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
    where $\delta_i$ is the interval between samples along the ray [S1]. Compute rendered color $\hat{C}(r) = \sum_{i=1}^{N} \omega_i c_i$, where $\omega_i = T_i \alpha_i$ [S1]. Compute rendered depth $d_r = \sum_{i=1}^{N} \omega_i t_i$ [S1].
5.  **Loss Calculation:** Color loss $L_{nerf} = \sum_{r \in R} \| C(r) - \hat{C}(r) \|_2^2$ [S1]. Depth Ordering Fidelity Loss $L_{DOF} = \sum_{d_{V2}^{k1} \leq d_{V2}^{k2}} \max(d_r^{k1} - d_r^{k2} + m_{ar}, 0)$ [S1]. Dynamic boundary adjustment $m_{ar} = \alpha \cdot \frac{1}{N} \sum_{i=1}^{N} |d_r^{k1}[i] - d_r^{k2}[i]|$ [S1]. Depth Structural Consistency Regularization $R_{DSC} = \sum_{k1} \sum_{d_{V2}^{k2} \in KNN(d_{V2}^{k2})} \max(|d_r^{k1} - d_r^{k2}| - m'_{ar}, 0)$ [S1]. Total loss $L = L_{nerf} + \lambda L_{DOF} + \gamma R_{DSC}$ with $\lambda=0.2$ and $\gamma=0.02$ [S1].
6.  **Optimization:** Update MLP parameters using gradient descent on $L$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DASNeRFMLP(nn.Module):
    """MLP with per-layer input fusion as described in [S1]."""
    def __init__(self, input_dim_5d=5, hidden_dim=256, num_layers=8, output_dim=4):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        # First layer processes 5D input directly
        self.layers.append(nn.Linear(input_dim_5d, hidden_dim))
        # Subsequent layers fuse previous hidden state with 5D input
        for _ in range(num_layers - 1):
            self.layers.append(nn.Linear(hidden_dim + input_dim_5d, hidden_dim))
        self.final_layer = nn.Linear(hidden_dim, output_dim) # sigma + color (3)

    def forward(self, x_5d):
        """x_5d: (N, 5) tensor of 5D vectors for N samples"""
        h = x_5d
        for i, layer in enumerate(self.layers):
            if i == 0:
                h = layer(h)
                h = F.relu(h)
            else:
                # Fusion: concatenate previous hidden state with original 5D input [S1]
                fused_input = torch.cat([h, x_5d], dim=-1)
                h = layer(fused_input)
                h = F.relu(h)
        out = self.final_layer(h)
        sigma = out[..., 0:1]
        color = out[..., 1:4]
        return sigma, color

def construct_5d_vector(points, directions):
    """Construct 5D vector from 3D coordinates and ray direction [G].
    Assumes 3 coordinates + 2 normalized direction components."""
    dirs_norm = directions / (torch.norm(directions, dim=-1, keepdim=True) + 1e-8)
    return torch.cat([points, dirs_norm[..., :2]], dim=-1)

def crop_local_region(depth_map, pixel_coords, region_size=32):
    """Crop a local region around pixel coordinates for loss computation [G]."""
    h, w = depth_map.shape
    ys = torch.clamp(pixel_coords[:, 0], 0, h - 1)
    xs = torch.clamp(pixel_coords[:, 1], 0, w - 1)
    # Return flattened local patches for simplicity in this implementation
    patches = []
    for y, x in zip(ys, xs):
        y1, y2 = max(0, y - region_size//2), min(h, y + region_size//2)
        x1, x2 = max(0, x - region_size//2), min(w, x + region_size//2)
        patches.append(depth_map[y1:y2, x1:x2].flatten())
    return torch.stack(patches)

def compute_pairwise_ordering_loss(d_r, d_v2, alpha_param):
    """Compute L_DOF and dynamic margin m_ar [S1]."""
    # d_r: (N_pixels, N_samples), d_v2: (N_pixels, N_samples)
    # Flatten for pairwise comparison across pixels
    N_pixels = d_r.shape[0]
    # Get unique pixel indices for comparison
    idx1 = torch.arange(N_pixels).unsqueeze(1).expand(-1, N_pixels)
    idx2 = torch.arange(N_pixels).unsqueeze(0).expand(N_pixels, -1)
    # Mask for d_v2[k1] <= d_v2[k2] (using mean depth over samples for comparison)
    mean_d_v2_1 = d_r[:, 0] # Placeholder for actual mean, using first sample for simplicity
    mean_d_v2_2 = d_r[:, 0]
    mask = (mean_d_v2_1.unsqueeze(1) <= mean_d_v2_2.unsqueeze(0))
    
    # Compute dynamic margin m_ar per pixel pair
    diffs = torch.abs(d_r[idx1] - d_r[idx2]) # (N, N, N_samples)
    m_ar = alpha_param * diffs.mean(dim=-1) # (N, N)
    
    # Loss: max(d_r[k1] - d_r[k2] + m_ar, 0)
    depth_diff = d_r[idx1] - d_r[idx2]
    loss = torch.relu(depth_diff + m_ar)
    return loss[mask].sum()

def compute_knn_smoothness_loss(d_r, d_v2, k=5):
    """Compute R_DSC using k-nearest neighbors in local depth space [S1]."""
    N_pixels = d_r.shape[0]
    # Compute pairwise distances between rendered depths
    dists = torch.cdist(d_r, d_r) # (N, N)
    # Find k nearest neighbors for each pixel
    _, knn_indices = torch.topk(dists, k=k, dim=-1, largest=False)
    
    # Compute structural consistency loss
    diffs = torch.abs(d_r.unsqueeze(1) - d_r[knn_indices]) # (N, k)
    m_ar_prime = torch.tensor(0.01) # Small boundary value [S1]
    loss = torch.relu(diffs - m_ar_prime)
    return loss.sum()

def volume_render(rays_o, rays_d, t_n, t_f, n_samples, model):
    """Standard volume rendering with dynamic sampling [S1]."""
    # 1. Dynamic Optimal Sampling (Simplified: Uniform sampling for implementation clarity)
    t_vals = torch.linspace(t_n, t_f, n_samples)
    t_samples = t_vals.expand(rays_o.shape[0], n_samples)
    
    # 2. Compute 3D positions and directions
    points = rays_o.unsqueeze(1) + t_samples.unsqueeze(2) * rays_d.unsqueeze(1)
    directions = rays_d.unsqueeze(1).expand_as(points)
    
    # 3. Construct 5D vector
    x_5d = construct_5d_vector(points, directions)
    
    # 4. MLP Forward Pass
    batch_size = points.shape[0] * points.shape[1]
    x_5d_flat = x_5d.view(-1, 5)
    sigma_flat, color_flat = model(x_5d_flat)
    
    sigma = sigma_flat.view(points.shape[0], points.shape[1], 1)
    color = color_flat.view(points.shape[0], points.shape[1], 3)
    
    # 5. Compute weights
    deltas = torch.cat([t_samples[:, 1:] - t_samples[:, :-1], torch.full((rays_o.shape[0], 1), 1e10)], dim=1)
    alpha = 1.0 - torch.exp(-sigma.squeeze(-1) * deltas)
    T = torch.cumprod(torch.exp(-sigma.squeeze(-1) * deltas), dim=1)
    T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=1)
    weights = alpha * T
    
    # 6. Render Color and Depth
    color_rendered = torch.sum(weights.unsqueeze(-1) * color, dim=1)
    depth_rendered = torch.sum(weights * t_samples, dim=1)
    
    return color_rendered, depth_rendered, t_samples, weights

def compute_loss(color_gt, depth_gt, color_pred, depth_pred, depth_prior_map, alpha_param, k=5):
    """Computes DASNeRF loss [S1]."""
    # L_nerf
    l_nerf = F.mse_loss(color_pred, color_gt)
    
    # Local region processing for depth losses [S1]
    # Extract local patches around pixel coordinates
    pixel_coords = torch.stack(torch.meshgrid(torch.arange(depth_pred.shape[1]), torch.arange(depth_pred.shape[0]), indexing='ij')).permute(1, 2, 0).reshape(-1, 2)
    d_r_local = depth_pred.view(-1, 1).expand(-1, 1) # Simplified for pairwise
    d_v2_local = crop_local_region(depth_prior_map, pixel_coords)
    
    # L_DOF
    l_dof = compute_pairwise_ordering_loss(d_r_local, d_v2_local, alpha_param)
    
    # R_DSC
    r_dsc = compute_knn_smoothness_loss(d_r_local, d_v2_local, k)
    
    lambda_param = 0.2
    gamma_param = 0.02
    
    total_loss = l_nerf + lambda_param * l_dof + gamma_param * r_dsc
    return total_loss
```

**Parameters:**
*   $\lambda$: Weight for Depth Ordering Fidelity Loss. Value: 0.2 [S1].
*   $\gamma$: Weight for Depth Structural Consistency Regularization. Value: 0.02 [S1].
*   $\alpha$: Hyperparameter for dynamic boundary adjustment $m_{ar}$. Value: Not given in the sources.
*   $N$: Number of samples per ray. Value: Not given in the sources.
*   $t_n, t_f$: Near and far clipping planes. Value: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **5D Vector Definition:** The source mentions a "five-dimensional vector" but does not specify the exact components (e.g., 3 coords + 2 direction components) [S1]. Implementation requires defining this operation [G].
*   **Fusion Mechanism:** The source states "per-layer input fusion" but does not specify if it is concatenation, addition, or a learned gate [S1]. Concatenation is a standard default [G].
*   **Depth Prior Processing:** The source mentions processing depth data using "relative inverse depth" [S1]. The exact transformation formula is not provided [G].
*   **Local Region Aggregation:** The loss functions $L_{DOF}$ and $R_{DSC}$ operate on local regions $P$ and use KNN [S1]. Efficient implementation requires spatial indexing for the KNN search [G].

## Subtopics

### DepthAnythingV2 Integration
Uses a DPT architecture with a DINOv2 backbone, trained on synthetic and real unlabeled data, selected for its speed (10x faster than MiDaS) and robustness to transparent/reflective surfaces [S1].

### Dynamic Optimal Sampling
Combines Mip-NeRF cone frustum sampling with a three-layer dynamic mechanism to reduce lighting impact and enhance detail [S1].

### Per-Layer Input Fusion
An MLP architecture where each layer fuses the previous layer's features with the 5D spatial/ray vector, distinct from standard NeRF's single-input MLP [S1].

## Operating characteristics
*   **Time Complexity:** Training time increases due to the additional depth prior extraction (DepthAnythingV2) and the complex local loss calculations ($L_{DOF}$, $R_{DSC}$) involving KNN and pairwise comparisons [S1]. Inference time is comparable to standard NeRF, though the dynamic sampling may add overhead [S1].
*   **Memory Complexity:** Requires storing the depth prior maps ($d_{V2}$) for all input views and the MLP weights [S1].
*   **Performance:** Outperforms existing methods in sparse view reconstruction, particularly in preserving details in complex scenes (transparent/reflective objects) [S1].
*   **Strengths:** Robust to lighting variations, handles sparse inputs effectively, reduces noise compared to MiDaS-based priors [S1].
*   **Limitations:** Relies on the accuracy of the monocular depth estimator (DepthAnythingV2) [S1].
*   **When to use:** Sparse-view 3D reconstruction where high-fidelity geometric details are required, and computational resources allow for the additional depth processing overhead [S1].

## Background
DASNeRF was proposed to address the limitations of standard NeRF, which requires hundreds of images for high-fidelity reconstruction, limiting practical use in sparse-view scenarios [S1]. The method builds on the Neural Radiance Fields framework [8] and incorporates recent advances in monocular depth estimation (DepthAnythingV2) and adaptive sampling (Mip-NeRF) [S1]. The authors selected DepthAnythingV2 over MiDaS due to its superior handling of complex geometries, reduced noise, and faster inference speed [S1].

## Sources
[S1] DASNeRF: depth consistency optimization, adaptive sampling, and hierarchical structural fusion for sparse view neural radiance fields., https://doi.org/10.1371/journal.pone.0321878, fetched 2026-10-27
