# General Radiance Field Rendering via MLP

Also called: Geometry and Radiance Field Network Architecture, MLP Radiance Field with Aggregated Features, Neural Radiance Field MLP, Radiance Field Prediction MLP, Radiance field MLP

## Overview
General Radiance Field Rendering via MLP represents a scene as a continuous mapping from 3D spatial coordinates and viewing directions to volumetric density and RGB color using a Multi-Layer Perceptron (MLP) [S3, S4]. Unlike the original NeRF which maps raw 3D coordinates directly to radiance, the General Radiance Field (GRF) variant utilizes aggregated feature vectors as input to the radiance prediction network, allowing for efficient feature aggregation and generalization to unseen objects [S3]. The implicit surface variant adapts the input representation to use implicit surface distances (SDF), enabling geometry-aware rendering [S1, unofficial]. It solves the problem of novel view synthesis and 3D representation by enabling end-to-end differentiable rendering from 2D images without explicit 3D supervision [S3].

## How it works
**Inputs and Outputs:**
*   **GRF Variant Inputs:** Aggregated point features $\bar{\mathbf{F}}_p$ and viewing direction $\mathbf{v}$ [S3].
*   **Implicit Surface Variant Inputs:** 3D position $\mathbf{x}$, surface normal $\mathbf{n}$, geometry feature vector $\mathbf{z}$, and viewing direction $\mathbf{v}$ [S1, unofficial].
*   **Outputs:** Volumetric density $\sigma$ (or opacity $\alpha$) and RGB color $\mathbf{c}$ [S3, S4].

**Data Structures:**
The method relies on two primary MLP architectures depending on the specific variant:

1.  **General Radiance Field (GRF) Variant [S3]:**
    *   **Input Layer:** Concatenation of aggregated point features $\bar{\mathbf{F}}_p$ and viewing direction $\mathbf{v}$ (processed via positional encoding) [S3].
    *   **MLP Structure:** Follows the design in NeRF [S3].
    *   **Output:** RGB values $\{r_p, g_p, b_p\}$ and volumetric density $d_p$ [S3].

2.  **Neural Implicit Surface Variant [S1, unofficial]:**
    *   **Geometry Network $f_\varphi$:**
        *   **Input:** 3D position $\mathbf{x}$ (encoded with 6 levels of Positional Encoding) [S1, unofficial].
        *   **Architecture:** 8-layer MLP, hidden width 256. Single skip connection from input to the 4th layer [S1, unofficial].
        *   **Output:** Signed Distance Function (SDF) value $d(\mathbf{x})$ and geometry feature vector $\mathbf{z}(\mathbf{x}) \in \mathbb{R}^{256}$ [S1, unofficial]. Total output dimension: $1 + 256$ [S1, unofficial].
    *   **Radiance Field Network $L_\psi$:**
        *   **Input:** 3D position $\mathbf{x}$ (encoded with 6 levels of PE), surface normal $\mathbf{n}$, geometry feature $\mathbf{z}$, and view direction $\mathbf{v}$ (encoded with 4 levels of PE) [S1, unofficial].
        *   **Architecture:** 4-layer MLP, hidden width 256, Sigmoid activation at the output [S1, unofficial].
        *   **Output:** RGB value [S1, unofficial].

**Numbered Steps:**

1.  **Positional Encoding:** Encode the 3D position $\mathbf{x}$ and viewing direction $\mathbf{v}$ using sine/cosine positional encoding [S1, unofficial][S3]. Standard practice uses 6 levels for position and 4 levels for view direction [S1, unofficial].
2.  **Feature/Geometry Query:**
    *   *If using aggregated features:* Concatenate the aggregated feature vector $\bar{\mathbf{F}}_p$ with the encoded view direction [S3].
    *   *If using implicit surfaces:* Query the geometry network $f_\varphi(\mathbf{x})$ to obtain SDF $d(\mathbf{x})$ and feature $\mathbf{z}(\mathbf{x})$ [S1, unofficial]. Compute the surface normal $\mathbf{n}$ as the normalized gradient of the SDF: $\mathbf{n} = \nabla d(\mathbf{x}) / \|\nabla d(\mathbf{x})\|$ [G].
3.  **Radiance Prediction:**
    *   *GRF Variant:* Pass the concatenated features through the MLP to predict RGB and density [S3].
    *   *Implicit Variant:* Pass $\mathbf{x}, \mathbf{n}, \mathbf{z}, \mathbf{v}$ through the radiance network $L_\psi$ to predict RGB [S1, unofficial].
    *   *Density Conversion:* If SDF $d$ is used, convert to density $\sigma$ using a scaling parameter $\beta$ (initialized to 0.1) via a softplus-like function: $\sigma = \beta \cdot \text{softplus}(-d)$ [S1, unofficial].
4.  **Ray Sampling:** Sample points along the camera ray [S3][S2].
    *   *Hierarchical Sampling:* Use coarse and fine sampling strategies as described in NeRF [S3].
    *   *Implicit Surface Sampling:* Identify the first zero-crossing of the SDF along the ray by densely placing 1024 samples between near and far limits [S2]. If a zero-crossing is found, place 24 sparse samples before the crossing, 48 dense samples around the crossing, and 8 sparse samples after [S2]. Otherwise, place 80 samples uniformly between the near and far limits [S2].
5.  **Volume Rendering:** Compute the pixel color $\hat{C}(\mathbf{r})$ using the standard emission-absorption model:
    $$
    \hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
    $$
    where $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the transmittance, $\sigma_i$ is density, $\delta_i$ is step size, and $\mathbf{c}_i$ is color [G].
6.  **Optimization:** Minimize the L2 loss between rendered RGB images and ground truth images using the Adam optimizer [S3][S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, num_freq_bands=6):
        super().__init__()
        self.num_freq_bands = num_freq_bands
    def forward(self, x):
        freq_bands = 2.0 ** torch.linspace(0, self.num_freq_bands - 1, self.num_freq_bands).to(x.device)
        x_expanded = x.unsqueeze(-1)
        freq_expanded = freq_bands.unsqueeze(0).unsqueeze(0)
        scaled_x = x_expanded * freq_expanded
        return torch.cat([torch.sin(scaled_x), torch.cos(scaled_x)], dim=-1)

class GeometryMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # 8 linear layers, width 256. Input dim: 3 * 6 * 2 = 36
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(36, 256))
        for _ in range(7):
            self.layers.append(nn.Linear(256, 256))
        self.layers.append(nn.Linear(256, 257)) # 1 SDF + 256 features
        self.skip_idx = 4 # Skip to 4th layer (0-indexed: 0,1,2,3 -> skip at 4)

    def forward(self, x):
        x_enc = PositionalEncoding(6)(x)
        h = x_enc
        for i in range(self.skip_idx):
            h = self.layers[i](h)
            h = torch.relu(h)
            if i == self.skip_idx - 1:
                h = h + x_enc
        for i in range(self.skip_idx, len(self.layers) - 1):
            h = self.layers[i](h)
            h = torch.relu(h)
        out = self.layers[-1](h)
        return out[:, :1], out[:, 1:]

class RadianceMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # Input: x_enc(36) + n_enc(36) + z(256) + v_enc(24) = 352
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(352, 256))
        for _ in range(3):
            self.layers.append(nn.Linear(256, 256))
        self.layers.append(nn.Linear(256, 3))

    def forward(self, x, n, z, v):
        x_enc = PositionalEncoding(6)(x)
        n_enc = PositionalEncoding(6)(n)
        v_enc = PositionalEncoding(4)(v)
        h = torch.cat([x_enc, n_enc, z, v_enc], dim=-1)
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = torch.relu(h)
            else:
                h = torch.sigmoid(h)
        return h

def render_ray(ray_origin, ray_direction, geometry_mlp, radiance_mlp, near, far):
    # Step 1: Dense sampling to find zero-crossing [S2]
    t_dense = torch.linspace(near, far, 1024)
    points_dense = ray_origin.unsqueeze(1) + ray_direction.unsqueeze(1) * t_dense.unsqueeze(0)
    sdf_dense, _ = geometry_mlp(points_dense)
    sdf_vals = sdf_dense.squeeze(-1)

    # Find first zero-crossing
    crossings = torch.where(sdf_vals[:-1] * sdf_vals[1:] < 0)[0]
    if len(crossings) > 0:
        idx = crossings[0].item()
        t_cross = t_dense[idx]
        # 24 sparse before
        t_sparse_before = torch.linspace(near, t_cross, 24)
        # 48 dense around
        t_dense_around = torch.linspace(t_cross - 0.5, t_cross + 0.5, 48)
        # 8 sparse after
        t_sparse_after = torch.linspace(t_cross, far, 8)
        t_samples = torch.cat([t_sparse_before, t_dense_around, t_sparse_after])
    else:
        # Fallback uniform [S2]
        t_samples = torch.linspace(near, far, 80)

    points = ray_origin.unsqueeze(1) + ray_direction.unsqueeze(1) * t_samples.unsqueeze(0)

    # Compute normal from SDF gradient [G]
    # (Standard numerical gradient omitted for brevity, implemented via finite differences in practice)
    normal = torch.zeros_like(points) # Placeholder for gradient computation

    sdf, z = geometry_mlp(points)
    beta = 0.1
    sigma = beta * torch.nn.functional.softplus(-sdf.squeeze(-1))

    rgb = radiance_mlp(points, normal, z, ray_direction)

    delta = t_samples[1:] - t_samples[:-1]
    delta = torch.cat([delta, torch.tensor([far - t_samples[-1]])], dim=0)
    alpha = 1.0 - torch.exp(-sigma * delta)
    T = torch.cumprod(torch.exp(-sigma * delta), dim=0)
    T = torch.cat([torch.ones(1, device=T.device), T[:-1]])
    weights = alpha * T
    color = torch.sum(weights.unsqueeze(-1) * rgb, dim=0)
    return color
```

**Parameters:**
*   **Geometry MLP:** 8 layers, width 256, skip connection to 4th layer [S1, unofficial].
*   **Radiance MLP:** 4 layers, width 256, Sigmoid activation at the output [S1, unofficial].
*   **Positional Encoding:** 6 levels for position, 4 levels for view direction [S1, unofficial].
*   **Beta ($\beta$):** Scalar parameter for SDF-to-density conversion, initialized to 0.1 [S1, unofficial].
*   **Optimizer:** Adam, learning rate $5 \times 10^{-4}$ decaying to $5 \times 10^{-5}$ [S1, unofficial].
*   **Training Iterations:** 100K for DTU, 200K for BlendedMVS [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero-Crossing Detection:** If the ray does not intersect the object (no SDF zero-crossing), fallback to uniform sampling [S2].
*   **Training Stability:** Weight normalization is applied to ensure stable training [S2].
*   **Boundary Conditions:** The radiance field is limited inside a bounding sphere; a background network (e.g., NeRF++) is used for the exterior [S2].

## Subtopics

### [Visibility and Outgoing Radiance MLP](16668-visibility-and-outgoing-radiance-mlp.md)
Decouples visibility and outgoing radiance into separate MLPs to avoid expensive sphere tracing.

### [Radiance Field Prediction Network](19916-radiance-field-prediction-network.md)
Incorporates per-point latent attributes and masking mechanisms to handle view-dependent effects.

## Operating characteristics
*   **Time Complexity:** Rendering time depends on the number of samples per ray [G].
*   **Memory Complexity:** The MLP weights are stored in memory [G]. The geometry network stores 256-dim features per point implicitly, avoiding large explicit feature grids [S1, unofficial].
*   **Performance:** On ShapeNet chair/car classes, GRF achieves competitive PSNR compared to SRNs and original NeRF [S3]. Training on DTU takes ~12 hours per model on a single V100 [S1, unofficial].
*   **Strengths:** Generalizes well to unseen objects; differentiable; no explicit 3D data required [S3].
*   **Limitations:** Not given in the sources.

## Background
The method originates from the application of Neural Radiance Fields (NeRF) to general 3D representation and rendering, specifically in the context of General Radiance Fields (GRF) [S3]. It builds upon the foundational NeRF architecture but adapts the input representation to use aggregated features for generalization [S3] or implicit surface distances for geometry-aware rendering [S1, unofficial]. The specific architecture details, such as skip connections and SDF initialization, are drawn from the implicit surface variant [S1, unofficial].

## Sources
[S1] Volume Rendering of Neural Implicit Surfaces, https://doi.org/10.48550/arxiv.2106.12052, fetched 2026-10-26 (unofficial)
[S2] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28
[S3] GRF: Learning a General Radiance Field for 3D Representation and Rendering, https://doi.org/10.1109/iccv48922.2021.01490, fetched 2026-10-26
[S4] NeLF-Pro: Neural Light Field Probes for Multi-Scale Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.01875, fetched 2026-10-27
