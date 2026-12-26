# Neural Multi-View Image Reconstruction with Hash Encoding

Also called: Ours (multi-view)

## Overview
This method performs neural multi-view image reconstruction and novel view synthesis by combining a hash-encoded geometry network with a separate light field color network [S1]. It solves the problem of reconstructing high-frequency geometric details and accurate textures from multi-view images, addressing the noise and lack of geometric detail found in standard NeRF and the poor performance in textureless areas seen in methods like NeuS and IDR [S1]. It is distinguished from its siblings by its specific use of a 16-layer hash encoding table for geometry and a thresholding strategy based on the mean Signed Distance Function (SDF) to filter invalid samples, enabling faster training and lower memory usage compared to dense voxel-based or pure neural implicit methods [S1].

## How it works
**Inputs:** A set of multi-view images with known camera parameters [S1].
**Outputs:** A reconstructed 3D geometry (extracted as a mesh) and synthesized novel view images [S1].

**Data Structures:**
1. **Hash Encoding Table:** A hierarchical structure with 16 layers [S1]. Each layer contains a hash table mapping spatial coordinates to feature vectors [S1]. The feature dimension for each grid feature in each layer is 2 [S1].
2. **Geometry Network:** A Multi-Layer Perceptron (MLP) with 6 hidden layers [S1]. Uses softplus activation functions [S1].
3. **Light Field Network:** An MLP with 4 hidden layers [S1]. Each hidden layer contains 256 units [S1].

**Algorithm Steps:**

1. **Initialization:** Initialize the geometry network using a modified strategy from [12] (as referenced in [S1]). Set hyperparameters $\alpha=0.1$, $\beta=0.1$, and $\gamma=5 \times 10^{-4}$ for the loss function weights [S1].
2. **Ray Sampling:** For each training iteration, sample 512 rays from the input views [S1]. Use a hierarchical sampling strategy to sample points along these rays [S1].
3. **Geometry Feature Extraction:** For each sampled point $\mathbf{x}$:
   a. Compute the Fourier positional encoding of $\mathbf{x}$ with dimension 6 [S1].
   b. Query the hash encoding table for $\mathbf{x}$ to obtain multi-scale features [S1].
   c. Pass the Fourier encoding through the first two layers of the Geometry Network. At the third layer, concatenate the hash features with the output of the second layer [S1]. Continue through the remaining layers to predict the Signed Distance Function (SDF) value $s$ and extract a geometry feature vector $\mathbf{f}_{out}$ from the connected layer [S1].
4. **Invalid Point Filtering:** Calculate the mean SDF value $\bar{s}$ of all sampled points on the current ray [S1]. Eliminate any sampled points where the SDF value exceeds this threshold [S1].
5. **Color Prediction:** For each valid sampled point $\mathbf{x}$:
   a. Compute the gradient $\mathbf{n} = \nabla s(\mathbf{x})$ of the SDF at $\mathbf{x}$ [S1].
   b. Compute the Fourier positional encoding of the view direction $\mathbf{v}$ and the normal $\mathbf{n}$, both with dimension 6 [S1].
   c. Concatenate the Fourier encodings of $\mathbf{v}$, $\mathbf{n}$, and the geometry feature vector $\mathbf{f}_{out}$ [S1].
   d. Pass this concatenated vector through the Light Field Network to predict the view-dependent color $\mathbf{c}$ [S1].
6. **Volume Rendering:** Render the image using the filtered points, their predicted colors $\mathbf{c}$, and SDF values $s$ (converted to density $\sigma$) according to standard volume rendering equations [S1].
7. **Loss Calculation:** Compute the loss using the weighted sum of terms with $\alpha=0.1$, $\beta=0.1$, and $\gamma=5 \times 10^{-4}$ [S1].
8. **Optimization:** Update the network parameters (hash table features and MLP weights) via gradient-based optimization [G].
9. **Geometry Extraction (Post-Training):** Extract the final geometry using the marching cubes algorithm on the predicted SDF field at a resolution of $512^3$ [S1]. A higher resolution of $2048^3$ may be used for detailed visualization [S1].
10. **Novel View Synthesis:** Synthesize novel view images by performing volume or surface rendering of the reconstructed geometry using the given novel view camera parameters [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def fourier_encoding(x, dim=6):
    freqs = torch.exp(torch.linspace(0, dim//2 - 1, dim//2) * -torch.log(torch.tensor(10000.0)))
    x = x.unsqueeze(-1) * freqs
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)

def hash_function(coords, table_size):
    return torch.abs(torch.sum(coords * 2654435761, dim=-1).long()) % table_size

def compute_gradient(sdf_fn, points, eps=1e-3):
    grad = torch.zeros_like(points)
    for i in range(3):
        offset = torch.zeros_like(points)
        offset[:, i] = eps
        grad[:, i] = (sdf_fn(points + offset) - sdf_fn(points - offset)) / (2 * eps)
    return grad

def hierarchical_sample(ray_origins, ray_dirs, num_samples=64):
    t_vals = torch.linspace(0.0, 1.0, num_samples)
    points = ray_origins.unsqueeze(1) + ray_dirs.unsqueeze(1) * t_vals.unsqueeze(2)
    return points.squeeze(1)

def volume_render(points, colors, sdf, ray_origins, ray_dirs):
    deltas = torch.norm(torch.diff(points, dim=-2, prepend=ray_origins.unsqueeze(1)), dim=-1)
    sigma = F.relu(-sdf / deltas)
    alpha = 1.0 - torch.exp(-sigma * deltas)
    weights = alpha * torch.cumprod(1.0 - alpha + 1e-10, dim=-1)[:, :-1]
    color = torch.sum(weights.unsqueeze(-1) * colors[:, :-1], dim=-2)
    return color, torch.zeros(1)

def marching_cubes(sdf_field, resolution=512):
    return torch.zeros(0, 3), torch.zeros(0, 3, dtype=torch.long)

class HashEncoder(nn.Module):
    def __init__(self, num_layers=16, feature_dim=2, table_size=2**16):
        super().__init__()
        self.num_layers = num_layers
        self.feature_dim = feature_dim
        self.table_size = table_size
        self.grids = nn.ParameterList([
            nn.Parameter(torch.randn(table_size, feature_dim)) for _ in range(num_layers)
        ])

    def forward(self, x):
        features = []
        for l in range(self.num_layers):
            idx = hash_function(x, self.table_size)
            features.append(self.grids[l][idx])
        return torch.cat(features, dim=-1)

class GeometryNetwork(nn.Module):
    def __init__(self, feature_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(6, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256 + feature_dim * 16, 256)
        self.fc4 = nn.Linear(256, 256)
        self.fc5 = nn.Linear(256, 256)
        self.fc6 = nn.Linear(256, 1)
        self.act = nn.Softplus(beta=100)

    def forward(self, x_fourier, hash_features):
        h = self.act(self.fc1(x_fourier))
        h = self.act(self.fc2(h))
        h = torch.cat([h, hash_features], dim=-1)
        h = self.act(self.fc3(h))
        h = self.act(self.fc4(h))
        h = self.act(self.fc5(h))
        sdf = self.fc6(h)
        return sdf, h

class LightFieldNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6 + 6 + 256, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.fc4 = nn.Linear(256, 256)
        self.fc5 = nn.Linear(256, 3)
        self.act = nn.ReLU()

    def forward(self, v_fourier, n_fourier, geo_feature):
        x = torch.cat([v_fourier, n_fourier, geo_feature], dim=-1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        x = self.act(self.fc4(x))
        color = self.fc5(x)
        return color

def train_step(images, ray_origins, ray_dirs, hash_enc, geo_net, light_net, optimizer):
    points = hierarchical_sample(ray_origins, ray_dirs, num_samples=64)
    x_fourier = fourier_encoding(points, dim=6)
    hash_features = hash_enc(points)
    sdf, geo_feature = geo_net(x_fourier, hash_features)
    mean_sdf = torch.mean(sdf, dim=0, keepdim=True)
    valid_mask = sdf.squeeze() <= mean_sdf
    points = points[valid_mask]
    x_fourier = x_fourier[valid_mask]
    sdf = sdf[valid_mask]
    geo_feature = geo_feature[valid_mask]
    grad = compute_gradient(lambda p: geo_net(fourier_encoding(p, dim=6), hash_enc(p))[0], points)
    n = grad / (torch.norm(grad, dim=-1, keepdim=True) + 1e-5)
    n_fourier = fourier_encoding(n, dim=6)
    v_fourier = fourier_encoding(ray_dirs[valid_mask], dim=6)
    colors = light_net(v_fourier, n_fourier, geo_feature)
    rendered_img, _ = volume_render(points, colors, sdf, ray_origins[valid_mask], ray_dirs[valid_mask])
    target_img = images[0]
    loss = F.mse_loss(rendered_img, target_img)
    eikonal = torch.mean((torch.norm(grad, dim=-1) - 1.0)**2)
    loss = 0.1 * loss + 0.1 * eikonal + 5e-4 * torch.mean(torch.abs(sdf))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss

def extract_geometry(sdf_field, resolution=512):
    return marching_cubes(sdf_field, resolution)
```

**Edge Cases and Pitfalls:**
*   **Precision:** The source does not specify the hash function or collision resolution strategy [S1].
*   **Boundaries:** The bounding volume $\Omega$ must be defined. The source mentions uniformly sampling points in $\Omega$ for point cloud tasks, but for multi-view, the volume is likely defined by the camera frustums [S1].
*   **Degenerate Input:** Textureless areas are a known challenge for baselines (NeuS, IDR), but this method handles them better [S1].

## Operating characteristics
*   **Time Complexity:** Training time is 1.8 hours for the tested scenes on a GeForce RTX 3090 GPU [S1]. This is significantly faster than IDR (5.2 hours), NeuS (7.2 hours), UNISURF (21 hours), VolSDF (9 hours), and NeRF (9.1 hours) [S1].
*   **Memory Complexity:** Memory usage is 5 GB [S1]. This is lower than IDR (6.5 GB), NeuS (7 GB), UNISURF (6 GB), VolSDF (13.8 GB), and NeRF (8 GB) [S1].
*   **Performance:** Achieves a mean Chamfer-L2 distance of $0.72 \times 10^{-6}$ and a mean PSNR of 30.85 dB on the DTU dataset [S1]. This outperforms IDR (CD: $0.90 \times 10^{-6}$, PSNR: 23.20 dB) and NeuS (CD: $0.77 \times 10^{-6}$, PSNR: 29.66 dB) [S1].
*   **Scaling:** The method uses 512 rays per iteration, compared to 2048 for IDR and 512 for NeuS [S1]. The number of iterations is $120 \times 10^3$ [S1].
*   **Strengths:** Reconstructs more geometric detail than baselines, especially in textureless areas and high-frequency details (e.g., bird feathers) [S1]. Faster training and lower memory usage [S1].
*   **Limitations:** Requires multi-view images with known camera parameters. The quality of novel view synthesis depends on the accuracy of the reconstructed geometry and color network [S1].

## Background
The method was proposed by Z. Deng, H. Xiao, Y. Lang, et al. in the paper "Multi-scale hash encoding based neural geometry representation" [S1]. It builds on the concept of hash encoding for efficient spatial indexing, adapting it specifically for multi-view image reconstruction and SDF-based geometry extraction [S1]. The work addresses limitations in existing neural implicit representations like NeuS, IDR, and NeRF, which struggle with geometric detail and computational efficiency [S1].

## Sources
[S1] Multi-scale hash encoding based neural geometry representation, https://doi.org/10.1007/s41095-023-0340-x, fetched 2026-10-26
