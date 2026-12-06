# RING-NeRF

Also called: Distance-Aware Coarse-To-Fine, RING-NeRF pipeline, Residual Implicit Neural Grids

## Overview
RING-NeRF is a neural field architecture designed for robust 3D scene reconstruction in unconstrained environments, specifically addressing the challenges of varying observation distances and sparse viewpoints [S1, unofficial][S2]. It bridges robustness gaps by introducing two structural inductive biases: a continuous multi-scale representation of the scene and a strictly enforced invariance of the decoder’s latent space across spatial and scale domains [S1, unofficial][S2]. Unlike methods that require explicit LOD supervision or heavy volume-integrating computations, RING-NeRF decouples LOD from the decoder, enabling intrinsic continuous Level of Detail (LOD) and dynamic resolution extension without retraining [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $M$ images with known camera poses $\{P_m\}$ and intrinsics. The method supports both density-based and SDF-based reconstruction [S2].
*   **Outputs:** A hierarchical 3D grid structure representing the scene, and a rendered image $\hat{C}(r)$ for a given ray $r$ [S2].

**Data Structures:**
1.  **Unbounded Hierarchical 3D Grid:** A pyramid of $K$ latent feature grids $\{\delta_0, \delta_1, \dots, \delta_{K-1}\}$ [S2].
    *   $\delta_i$ is a 3D tensor of latent features [G].
    *   Resolution of $\delta_i$ is $R_i = b \cdot g^i$, where $b$ is the base resolution and $g$ is the growth factor [S2].
    *   Feature dimension is $D_f$ (typically 8) [S2].
2.  **Scene Contraction:** A mapping function $\text{contract}(\cdot)$ that maps infinite 3D space to a bounded unit cube $[-1, 1]^3$ [S1, unofficial].
3.  **Decoder:** A small MLP consisting of:
    *   A standard, non-learnable normalization layer [S1, unofficial][S2].
    *   A Random Fourier Feature (RFF) mapping (sinusoidal filter) [S1, unofficial].
    *   A linear layer outputting density/SDF and color features [S1, unofficial].
    *   A 3-layer MLP for radiance prediction [S1, unofficial].

**Formulas and Definitions:**
*   **Scene Contraction:** Uses the $L_\infty$ norm to bound position to a cube [S1, unofficial][S2].
    $$
    \text{contract}(x) = \begin{cases} 
    x & \text{if } \|x\|_\infty \le 1 \\
    \frac{1}{\|x\|_\infty} \left( 2 - \frac{1}{\|x\|_\infty} \right) x & \text{if } \|x\|_\infty > 1 
    \end{cases}
    $$
*   **Jacobian of Contraction:** The determinant of the Jacobian matrix $J(x)$ of the contraction function at point $x$ is required for LOD calculation. For $\|x\|_\infty > 1$, the analytical derivation is used [S1, unofficial].
*   **Recursive Grid Definition:** The mapping function at level $N$ is defined recursively [S1, unofficial][S2]:
    $$
    G_0 \leftarrow \delta_0
    $$
    $$
    G_N \leftarrow S(G_{N-1}) + \delta_N
    $$
    where $S$ is a subdivision scheme (tri-linear interpolation) increasing the resolution of $G_{N-1}$ to match $G_N$ [S2].
*   **Continuous LOD Feature:** To obtain the latent vector for a point at continuous LOD $L$, interpolate linearly the point in the cell for each level $i \le L$ and sum the results [S2].
*   **Distance-Aware Forward Mapping (LOD Calculation):** The LOD $L$ for a sample at distance $d$ is calculated by equating the cone volume in contracted space to the virtual grid cell volume [S1, unofficial][S2]:
    $$
    (dc)^3 \det(J(p)) = \left( \frac{1}{g^L b} \right)^3
    $$
    Solving for $L$:
    $$
    L = - \frac{\log \left( d c b \sqrt[3]{\det(J(p))} \right)}{\log (g)}
    $$
    Where:
    *   $d$: Distance from camera to sample.
    *   $c$: Pixel size at distance 1 (depends on image resolution and FOV) [S2].
    *   $b$: Base grid resolution [S1, unofficial].
    *   $g$: Growth factor [S1, unofficial].
    *   $J(p)$: Jacobian of the contraction function at sample location $p$ [S2].
    
    Explicitly, for $\|x\|_\infty > 1$ (contracted space):
    $$
    L = - \frac{\log(dc b) + 2\log\left(2 - \frac{1}{\|x\|_\infty}\right) - 4\log(\|x\|_\infty)}{\log(g)}
    $$
    For $\|x\|_\infty \le 1$ (uncontracted space), $L$ depends only on distance [S1, unofficial].
*   **Volume Rendering:** Standard NeRF volume rendering equation [S2]:
    $$
    \hat{C}(r) = \sum_{i=0}^{N-1} T_i (1 - \exp(-\sigma_i \delta_i)) c_i, \quad T_i = \exp\left(\sum_{j=0}^{i-1} \sigma_j \delta_j\right)
    $$
    Where $\sigma_i$ is density, $c_i$ is color, and $\delta_i$ is sample spacing [S2].
*   **Loss Function:** Mean Squared Error (MSE) [S2]:
    $$
    \mathcal{L} = ||\hat{C}(r) - C(r)||_2
    $$
    For SDF-based reconstruction, an Eikonal loss is also applied [S2].

**Numbered Steps:**

1.  **Initialization:** Initialize the hierarchical grid $\{\delta_i\}$ and decoder parameters. Set initial coarse-to-fine level $l_0$ [S2].
2.  **Ray Casting & Cone Casting:** For each pixel, cast a ray. Instead of sampling points, sample cubes (cones) along the ray. Calculate the volume of each cone in contracted space [S1, unofficial][S2].
3.  **LOD Determination:** For each sample/cube, calculate the continuous LOD $L$ using the Distance-Aware Forward Mapping formula based on the sample's distance and contracted position [S1, unofficial][S2].
4.  **Feature Aggregation (Forward Mapping):** Compute the latent feature $f$ for the sample by performing a weighted sum of features from the grid hierarchy up to level $L$.
    *   Interpolate $\delta_i$ at the sample position for all $i \le L$.
    *   Sum these interpolated features. Note: Summation is used instead of concatenation to maintain scale invariance [S1, unofficial][S2].
5.  **Normalization:** Pass the aggregated feature $f$ through a standard, non-learnable normalization layer to improve convergence stability [S1, unofficial][S2].
6.  **RFF Mapping:** Apply a sinusoidal Random Fourier Feature mapping: $y = \sin(W f)$, where $W$ is a learnable linear matrix without bias [S1, unofficial].
7.  **Density/Color Decoding:** Pass $y$ through a linear layer to produce density $\sigma$ (or SDF) and a color feature $c_{feat}$ [S1, unofficial][S2].
    *   *SDF Mode:* If using SDF, convert the SDF output to density using a NEUS-like approach before volume rendering [S1, unofficial][S2].
8.  **Radiance Prediction:** Encode the view direction using Spherical Harmonics (S.H.). Concatenate the S.H. encoded direction with the color feature $c_{feat}$. Feed this combined vector into a 3-layer MLP to predict the final radiance $c_i$ [S1, unofficial][S2].
9.  **Volume Rendering:** Combine $\sigma_i$ and $c_i$ for all samples along the ray using the volume rendering equation to produce $\hat{C}(r)$ [S2].
10. **Optimization (Continuous Coarse-To-Fine):**
    *   Clamp the maximum LOD $l$ used for optimization. Grids at level $l$ and above are set to zero and not optimized [S2].
    *   Update the maximal LOD $l$ continuously using a scheduler: $l = (l_0 + n_{ctf}^n)$, where $n$ is the current epoch, $l_0$ is the initial number of grids, and $n_{ctf}$ is a hyperparameter controlling the speed of refinement [S2].
    *   Minimize the MSE loss (and Eikonal loss if SDF) using gradient descent [S2].
11. **Resolution Extension (Optional):** To increase resolution, add a new grid $\delta_K$ to the hierarchy. Train the new grid while freezing the existing grids and the decoder [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def sh_encode(direction, degree=3):
    """Standard spherical harmonics encoding (degree 3, 16 coefficients)."""
    x, y, z = direction[..., 0:1], direction[..., 1:2], direction[..., 2:3]
    xx, yy, zz = x*x, y*y, z*z
    xy, yz, xz = x*y, y*z, x*z
    x2, y2, z2 = 2*xx, 2*yy, 2*zz
    return torch.cat([
        0.282095 * torch.ones_like(x),
        0.488603 * y, 0.488603 * z, 0.488603 * x,
        1.092548 * yz, -1.092548 * xz, 0.315392 * (3*zz - 1),
        -1.092548 * xy, 0.546274 * (x2 - y2),
        0.590044 * y * (3*xx - yy), -2.387508 * x * y * z,
        0.590044 * x * (y2 - zz), 2.890611 * xz,
        -0.457046 * y * (4*zz - 1), 1.445306 * z * (2*zz - 3*xx - yy),
        -0.457046 * x * (4*zz - 1), 2.890611 * yz,
        0.546274 * (x2 - y2), 0.590044 * y * (6*zz - x2 - y2),
        -2.387508 * x * y * z, 0.590044 * x * (y2 - 6*zz + x2),
        1.092548 * xz, -1.092548 * yz, 0.315392 * (3*xx - 1),
        -1.092548 * xy, 0.546274 * (x2 - y2)
    ], dim=-1)

def calculate_pixel_size(image_width, fov_rad):
    """Pixel size at distance 1, c = 2 * tan(fov/2) / width."""
    return 2.0 * torch.tan(fov_rad / 2.0) / image_width

class RINGNeRF:
    def __init__(self, base_res=32, growth_factor=2, num_grids=5, feature_dim=8, hidden_dim=64):
        self.b = base_res
        self.g = growth_factor
        self.num_grids = num_grids
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        
        # Hierarchical Grids: List of 3D tensors (1, C, D, H, W)
        self.grids = nn.ParameterList([
            nn.Parameter(torch.randn(1, feature_dim, base_res * (growth_factor**i), 
                                    base_res * (growth_factor**i), base_res * (growth_factor**i)))
            for i in range(num_grids)
        ])
        
        # Decoder Components
        self.norm = nn.LayerNorm(feature_dim)
        self.rff_weight = nn.Parameter(torch.randn(feature_dim, feature_dim))
        self.linear_to_feat = nn.Linear(feature_dim, 2 * hidden_dim)
        self.radiance_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 16, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )
        
        self.l0 = 0
        self.n_ctf = 1.0

    def contract(self, x):
        x_inf = torch.norm(x, dim=-1, p=float('inf'))
        x_inf = torch.clamp(x_inf, min=1e-6)
        inside = x_inf <= 1.0
        outside = ~inside
        x_contracted = x.clone()
        factor = (1.0 / x_inf) * (2.0 - 1.0 / x_inf)
        x_contracted[outside] = x[outside] * factor[outside].unsqueeze(-1)
        return x_contracted

    def compute_lod(self, x_contracted, distance, pixel_size_c):
        x_inf = torch.norm(x_contracted, dim=-1, p=float('inf'))
        x_inf = torch.clamp(x_inf, min=1e-6)
        inside = x_inf <= 1.0
        outside = ~inside
        
        log_gb = torch.log(torch.tensor(self.g))
        log_dcb = torch.log(torch.clamp(distance * pixel_size_c * self.b, min=1e-6))
        
        L = torch.zeros_like(distance)
        L[inside] = - log_dcb[inside] / log_gb
        
        term2 = 2.0 * torch.log(torch.clamp(2.0 - 1.0 / x_inf[outside], min=1e-6))
        term3 = -4.0 * torch.log(torch.clamp(x_inf[outside], min=1e-6))
        L[outside] = - (log_dcb[outside] + term2 + term3) / log_gb
        
        return L

    def get_feature(self, x_contracted, lod):
        total_feature = torch.zeros_like(x_contracted[..., :self.feature_dim])
        lod_floor = torch.floor(lod)
        lod_ceil = torch.ceil(lod)
        alpha = lod - lod_floor
        
        for i in range(self.num_grids):
            res = self.b * (self.g ** i)
            coords = (x_contracted + 1.0) / 2.0
            grid_feat = self.grids[i]
            interp = F.grid_sample(grid_feat, coords.unsqueeze(1).unsqueeze(1), mode='trilinear', align_corners=True)
            interp = interp.squeeze(1).squeeze(1)
            
            if i == lod_floor.long():
                total_feature += interp
            elif i == lod_ceil.long() and i < self.num_grids:
                total_feature += alpha.unsqueeze(-1) * interp
            elif i < lod_floor.long():
                total_feature += interp
                
        return total_feature

    def decode(self, feature, view_direction):
        feature = self.norm(feature)
        rff_out = torch.sin(feature @ self.rff_weight.T)
        dense_color_feat = self.linear_to_feat(rff_out)
        sigma_feat = dense_color_feat[..., :self.hidden_dim]
        color_feat = dense_color_feat[..., self.hidden_dim:]
        
        sh_dir = sh_encode(view_direction)
        radiance_input = torch.cat([color_feat, sh_dir], dim=-1)
        radiance = self.radiance_mlp(radiance_input)
        
        return sigma_feat, radiance

    def forward(self, rays_o, rays_d, image_size, fov):
        N_samples = 128
        pixel_size_c = calculate_pixel_size(image_size, fov)
        
        t_vals = torch.linspace(0, 1, N_samples)
        t = t_vals.unsqueeze(-1)
        x = rays_o + t * rays_d
        
        x_contracted = self.contract(x)
        distances = torch.norm(x - rays_o, dim=-1)
        lod = self.compute_lod(x_contracted, distances, pixel_size_c)
        lod = torch.clamp(lod, max=self.l0 + self.n_ctf)
        
        features = self.get_feature(x_contracted, lod)
        sigma, radiance = self.decode(features, rays_d)
        density = torch.relu(sigma)
        
        deltas = t_vals[1:] - t_vals[:-1]
        deltas = torch.cat([deltas, torch.tensor([1e3]).to(deltas)], dim=-1)
        sigma_delta = density * deltas
        alpha_mask = 1.0 - torch.exp(-sigma_delta)
        transmittance = torch.cumprod(torch.exp(-sigma_delta[:-1]), dim=0)
        transmittance = torch.cat([torch.ones_like(transmittance[:1]), transmittance], dim=0)
        weights = alpha_mask * transmittance
        color = torch.sum(weights.unsqueeze(-1) * radiance, dim=0)
        
        return color
```

**Parameters:**
*   $b$ (base resolution): Not given in the sources.
*   $g$ (growth factor): 2 [S2].
*   $N$ (samples per ray): 128 [S2].
*   Feature size: 8 [S2].
*   MLP hidden dimension: 64 (few-view setup) [S2].
*   $l_0$ (initial coarse-to-fine level): Not given in the sources.
*   $n_{ctf}$ (coarse-to-fine speed): Not given in the sources.
*   Appearance embedding: Disabled [S2].
*   Scene contraction: Enabled [S2].
*   Distortion loss: Disabled [S2].

**Edge Cases and Pitfalls:**
*   **Aliasing:** Standard NeRF assumes constant distance, leading to aliasing when observation distance varies. RING-NeRF avoids this via distance-aware forward mapping and cone casting [S1, unofficial].
*   **Concatenation vs. Summation:** Using concatenation for multi-resolution features decreases generalization to novel observation distances. Summation is required [S2].
*   **SDF Initialization:** SDF-based fields are sensitive to initialization. RING-NeRF avoids scene-specific initialization (like spheres) by using the grid structure and contraction [S1, unofficial].
*   **Dynamic Resolution:** Classic architectures (vanilla NeRF, I-NGP) cannot increase resolution during reconstruction. RING-NeRF supports this by adding grids [S1, unofficial].
*   **Unbounded Scenes:** Requires scene contraction to map infinite space to a bounded volume [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is comparable to mono-scale setups. RING-NeRF is the fastest anti-aliasing method in multi-scale evaluations [S1, unofficial].
*   **Memory Complexity:** Supports dynamic resolution extension, allowing memory usage to scale with scene complexity [S1, unofficial].
*   **Performance:** On the 360 Dataset Mono-Scale setup (Full Res): PSNR 28.09, SSIM 0.799, LPIPS 0.157, Training Time 0.45h on one Nvidia-A100 GPU [S2].
    *   At 1/2 Res: PSNR 27.18, SSIM 0.804, LPIPS 0.138 [S2].
    *   At 1/4 Res: PSNR 25.82, SSIM 0.786, LPIPS 0.142 [S2].
    *   At 1/8 Res: PSNR 24.38, SSIM 0.737, LPIPS 0.167 [S2].
    *   With Distance-Aware Coarse-To-Fine: PSNR 28.26, SSIM 0.803, LPIPS 0.155 [S2].
*   **Strengths:** Robust to varying observation distances, sparse viewpoints, and initialization. Supports dynamic resolution extension. No LOD-specific supervision required.
*   **Limitations:** Requires careful tuning of coarse-to-fine scheduler parameters. SDF mode may still require careful handling of density conversion [S1, unofficial][S2].
*   **When to Use:** Embodied AI agents, real-world 3D mapping, unconstrained robotic data, few-view reconstruction, anti-aliasing requirements.
*   **When Not to Use:** When strict LOD supervision is available and fixed resolution is sufficient, or when computational resources are extremely limited and dynamic resolution is not needed.

## Background
RING-NeRF was introduced to address the limitations of standard Neural Fields in unconstrained robotic data, such as varying observation distances and sparse viewpoints [S1, unofficial]. It builds on the concept of grid-based NeRFs and space contraction [S1, unofficial]. The architecture was designed to provide a versatile and simple solution that bridges robustness gaps without requiring complex task-specific supervision [S1, unofficial][S2]. It extends the progressive coarse-to-fine philosophy to grid-based neural fields, providing stabilization benefits without relying on vanilla architectures [S1, unofficial]. The method is particularly relevant for embodied AI agents that need to build and maintain accurate 3D models for perception, navigation, and interaction in real-world environments [S1, unofficial].

## Sources
[S1] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S2] RING-NeRF : Rethinking Inductive Biases for Versatile and Efficient Neural Fields, https://doi.org/10.1007/978-3-031-72761-0_9, fetched 2026-10-30
