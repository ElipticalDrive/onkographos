# Ref-NeRF

Also called: Reflective Neural Radiance Fields, Structured View-Dependent Appearance for Neural Radiance Fields

## Overview
Ref-NeRF is a neural radiance field method that improves the representation of specular reflections by replacing NeRF's parameterization of view-dependent outgoing radiance with a representation of reflected radiance [S2]. It structures outgoing radiance into explicit diffuse and specular reflection components and uses reflection directions about local normals as input instead of view directions, allowing smooth interpolation of glossy and reflective appearances even with material and texture variations [S5]. Unlike standard NeRF, which struggles with reflections due to foggy geometry and noisy normals, Ref-NeRF introduces a volume density regularizer to concentrate density around surfaces and uses Integrated Directional Encoding (IDE) to handle view-dependent effects [S2].

## How it works
Ref-NeRF builds on [Mip-NeRF](11061-mip-nerf.md) (or standard NeRF) by modifying the network topology and the radiance composition formula [S3].

### Inputs and Outputs
**Inputs:**
*   3D position $\mathbf{x}$ (encoded via Positional Encoding) [S1, S2].
*   Viewing direction $\mathbf{d}$ [S2].
*   Surface normal $\mathbf{n}'$ (predicted by the spatial MLP) [S1, S3].
*   Bottleneck feature vector $\mathbf{b}$ (predicted by the spatial MLP) [S1].
*   Roughness scalar $\rho$ (predicted by the spatial MLP) [S1].

**Outputs:**
*   Volume density $\sigma$ [S1, S3].
*   Outgoing radiance color $\mathbf{c}$ [S1, S2].
*   Auxiliary physical variables: diffuse color $\mathbf{c}_d$, specular color $\mathbf{c}_s$, tint color $\mathbf{s}$, normal $\mathbf{n}'$, roughness $\rho$ [S1, S3].

### Data Structures
The method uses two Multi-Layer Perceptrons (MLPs): a **Spatial MLP** ($F_{spatial}$) and a **Directional MLP** ($F_{dir}$) [S1, S3].

1.  **Spatial MLP ($F_{spatial}$):**
    *   Input: $\gamma(\mathbf{x})$.
    *   Architecture: Standard MLP with skip connections (as in NeRF/Mip-NeRF) [G].
    *   Output: A vector containing:
        *   Density $\sigma$ [S1, S3].
        *   Bottleneck feature vector $\mathbf{b}$ (dimension 128) [S1].
        *   Diffuse color $\mathbf{c}_d$ [S1].
        *   Tint color $\mathbf{s}$ [S1].
        *   Roughness scalar $\rho$ [S1].
        *   Normal vector $\mathbf{n}'$ [S1, S3].

2.  **Directional MLP ($F_{dir}$):**
    *   Input: $\mathbf{b}$, IDE-encoded reflection direction, and Fresnel term [S1].
    *   Output: Specular color $\mathbf{c}_s$ [S1, S3].

### Numbered Steps

1.  **Positional Encoding:** Encode the 3D position $\mathbf{x}$ using standard positional encoding $\gamma(\mathbf{x})$ [S1, S2].
2.  **Spatial Prediction:** Pass $\gamma(\mathbf{x})$ through the Spatial MLP to obtain $\sigma$, $\mathbf{b}$, $\mathbf{c}_d$, $\mathbf{s}$, $\rho$, and $\mathbf{n}'$ [S1, S3].
3.  **Normal Normalization:** Normalize the predicted normal vector: $\mathbf{n} = \mathbf{n}' / \|\mathbf{n}'\|$ [G].
4.  **Reflection Vector Calculation:** Compute the reflection of the viewing direction $\mathbf{d}$ about the normal $\mathbf{n}$ [S2, S5]. The reflection vector $\mathbf{r}$ is:
    $$
    \mathbf{r} = 2(\mathbf{d} \cdot \mathbf{n})\mathbf{n} - \mathbf{d}
    $$
    where $\mathbf{d}$ points from the camera to the point [S2].
5.  **Integrated Directional Encoding (IDE):** Encode the reflection direction $\mathbf{r}$ and roughness $\rho$ using IDE [S1, S2, S5]. IDE approximates the convolution of spherical harmonics with a von Mises-Fisher (vMF) distribution to capture the distribution of reflection directions towards the environment [S1].
6.  **Fresnel Effect:** Compute the dot product between the normal $\mathbf{n}$ and the viewing direction $\mathbf{d}$ to account for Fresnel effects, which affects the strength of the reflection [S1].
7.  **Directional Prediction:** Pass the bottleneck vector $\mathbf{b}$, the IDE-encoded reflection direction, and the Fresnel term into the Directional MLP to predict the specular color $\mathbf{c}_s$ [S1, S3].
8.  **Radiance Composition:** Combine the diffuse and specular components using the tint color $\mathbf{s}$ and a tone mapping function $\gamma(\cdot)$:
    $$
    \mathbf{c} = \gamma(\mathbf{c}_d + \mathbf{s} \odot \mathbf{c}_s)
    $$
    where $\odot$ denotes element-wise multiplication [S1, S2].
9.  **Rendering:** Compute the pixel color using the standard volumetric rendering integral with the predicted $\sigma$ and $\mathbf{c}$ [S2].

### Formulas

**Reflection Vector:**
$$
\mathbf{r} = 2(\mathbf{d} \cdot \mathbf{n})\mathbf{n} - \mathbf{d}
$$
where $\mathbf{d}$ is the viewing direction and $\mathbf{n}$ is the surface normal [S2].

**Outgoing Radiance:**
$$
\mathbf{c} = \gamma(\mathbf{c}_d + \mathbf{s} \odot \mathbf{c}_s)
$$
where $\mathbf{c}_d$ is diffuse color, $\mathbf{c}_s$ is specular color, $\mathbf{s}$ is tint color, $\odot$ is element-wise multiplication, and $\gamma$ is a tone mapping function [S1].

**IDE Input:**
The Directional MLP takes $\mathbf{b}$ and an IDE representation of $\mathbf{r}$ and $\rho$ as input [S1].

### Parameters
*   **Bottleneck dimension:** 128 [S1].
*   **Roughness $\rho$:** Scalar predicted by Spatial MLP [S1].
*   **Tone mapping $\gamma$:** Predefined function [S1].

### Edge Cases and Pitfalls
*   **Foggy Geometry:** Standard NeRF geometry is "foggy" and not tightly concentrated at surfaces, leading to noisy normal vectors that are useless for computing reflection directions [S2]. Ref-NeRF addresses this with a novel regularizer for volume density [S2].
*   **Specularity on Non-Specular Materials:** Ref-NeRF may erroneously assign specularity to non-specular materials (e.g., bread slices on a toaster), indicating incomplete comprehension of geometric properties [S1].
*   **Relighting Limitation:** Ref-NeRF cannot be used for relighting because it does not disentangle incoming light from reflectance properties [S4, unofficial].
*   **Computational Cost:** The Integrated Directional Encoding is computationally expensive and slower than standard positional encoding [S5].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import math

def positional_encoding(x, num_freq_bands=10):
    """Standard positional encoding for NeRF."""
    scales = torch.tensor([2**i for i in range(num_freq_bands)], dtype=x.dtype, device=x.device)
    xb = torch.reshape(x, (-1, 1, 3)) * math.pi * scales[:, None, None]
    emb = torch.sin(xb).reshape(x.shape[0], -1)
    emb = torch.cat([x, emb], dim=-1)
    return emb

class SpatialMLP(nn.Module):
    def __init__(self, input_dim=15, hidden_dim=256, bottleneck_dim=128):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(input_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        ])
        self.relu = nn.ReLU()
        self.head_sigma = nn.Linear(hidden_dim, 1)
        self.head_b = nn.Linear(hidden_dim, bottleneck_dim)
        self.head_cd = nn.Linear(hidden_dim, 3)
        self.head_s = nn.Linear(hidden_dim, 3)
        self.head_rho = nn.Linear(hidden_dim, 1)
        self.head_n = nn.Linear(hidden_dim, 3)

    def forward(self, x_encoded):
        h = x_encoded
        for i, layer in enumerate(self.layers):
            if i % 4 == 0:
                h = torch.cat([h, x_encoded], dim=-1)
            h = self.relu(layer(h))
        sigma = self.head_sigma(h)
        b = self.head_b(h)
        cd = self.head_cd(h)
        s = self.head_s(h)
        rho = torch.sigmoid(self.head_rho(h))
        n_prime = self.head_n(h)
        return sigma, b, cd, s, rho, n_prime

class DirectionalMLP(nn.Module):
    def __init__(self, input_dim=128, ide_dim=48, fresnel_dim=1, hidden_dim=256):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(input_dim + ide_dim + fresnel_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        ])
        self.relu = nn.ReLU()
        self.head_cs = nn.Linear(hidden_dim, 3)

    def forward(self, b, ide_encoding, fresnel):
        h = torch.cat([b, ide_encoding, fresnel], dim=-1)
        for layer in self.layers:
            h = self.relu(layer(h))
        cs = self.head_cs(h)
        return cs

def integrated_directional_encoding(r, rho, num_freq_bands=16):
    """
    Computes IDE by convolving spherical harmonics with a von Mises-Fisher distribution.
    Note: The closed-form implementation details are not provided in the sources.
    This stub returns a placeholder tensor matching expected dimensions.
    """
    ide_dim = num_freq_bands * 3
    return torch.zeros(r.shape[0], ide_dim, device=r.device)

def tone_mapping(c):
    """Predefined tone mapping function (e.g., Reinhard)."""
    return c / (1 + c)

def render_refnerf(ray_origins, ray_directions, spatial_mlp, directional_mlp,
                  num_samples, near, far, ide_num_freq_bands=16):
    # Sample points along the ray
    t_vals = torch.linspace(near, far, num_samples)
    xyz = ray_origins.unsqueeze(1) + ray_directions.unsqueeze(1) * t_vals.unsqueeze(0)
    xyz_encoded = positional_encoding(xyz, num_freq_bands=10)

    # Spatial MLP predicts density, features, and auxiliary variables
    sigma, b, cd, s, rho, n_prime = spatial_mlp(xyz_encoded)
    sigma = torch.relu(sigma)  # Ensure density is non-negative
    n = n_prime / (torch.norm(n_prime, dim=-1, keepdim=True) + 1e-6)

    # Compute reflection vector r = 2(d . n)n - d
    dot_dn = torch.sum(ray_directions.unsqueeze(1) * n, dim=-1, keepdim=True)
    r = 2 * dot_dn * n - ray_directions.unsqueeze(1)

    # Fresnel term
    fresnel = dot_dn

    # IDE encoding
    ide_encoding = integrated_directional_encoding(r, rho, ide_num_freq_bands)

    # Directional MLP predicts specular color
    cs = directional_mlp(b, ide_encoding, fresnel)

    # Radiance composition
    c_raw = cd.unsqueeze(1) + s.unsqueeze(1) * cs
    c = tone_mapping(c_raw)

    # Volumetric rendering
    deltas = torch.cat([torch.diff(t_vals), torch.tensor([far - t_vals[-1]], device=t_vals.device)])
    alpha = 1 - torch.exp(-sigma.squeeze(-1) * deltas)
    T = torch.cumprod(1 - alpha, dim=-1)
    T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=-1)
    weights = alpha * T
    color = torch.sum(weights.unsqueeze(-1) * c, dim=1)
    return color, sigma, n, cd, cs, s, rho
```

## Subtopics

### NRFF (Neural Reflectance Field)
Uses an 8x16x2 REE vector instead of roughness and IDE, and includes a sparsity regularizer [S1].

### NeRFLight
Disentangles incoming light from reflectance to enable relighting, whereas Ref-NeRF cannot [S4, unofficial].

## Operating characteristics
*   **Performance:** On the evaluated dataset, Ref-NeRF achieves 35.6dB PSNR and 11.5 degrees Mean Angular Error (MAE) for normals, compared to mip-NeRF's 30.3dB PSNR and 59.5 degrees MAE [S2].
*   **Strengths:** Significantly improves the realism and accuracy of specular reflections on glossy surfaces. Enables scene editing due to structured output radiation (diffuse/specular separation) [S5].
*   **Limitations:** Computationally expensive due to IDE. Cannot be used for relighting as it does not disentangle incoming light [S4, unofficial][S5]. May erroneously assign specularity to non-specular materials [S1].
*   **When to use:** When rendering scenes with glossy/reflective surfaces and scene editing of material properties is desired [S5].
*   **When not to use:** When relighting is required or computational resources are limited [S4, unofficial][S5].

## Background
Ref-NeRF was introduced by Dor Verbin, Peter Hedman, Ben Mildenhall, Todd Zickler, Jonathan T. Barron, and Pratul P. Srinivasan from Harvard University and Google Research [S2]. It was published as arXiv:2112.03907v1 on December 7, 2021 [S2]. The method was built on Mip-NeRF to better model reflective surfaces [S3].

## Sources
[S1] Specularity in NeRFs: A Comparative Study of Ref-NeRF and NRFF, https://doi.org/10.5201/ipol.2025.562, fetched 2026-10-26
[S2] Ref-NeRF: Structured View-Dependent Appearance for Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00541, fetched 2026-10-26
[S3] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S4] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S5] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
