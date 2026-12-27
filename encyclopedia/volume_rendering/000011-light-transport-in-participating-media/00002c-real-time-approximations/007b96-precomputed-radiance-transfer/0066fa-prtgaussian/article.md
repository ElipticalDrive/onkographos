# PRTGaussian


## Overview
PRTGaussian is a real-time relightable novel-view synthesis method that combines 3D Gaussian Splatting for explicit scene representation with Precomputed Radiance Transfer (PRT) for appearance modeling [S1]. It solves the problem of efficient, high-quality relighting from multi-view One-Light-At-A-Time (OLAT) data by decoupling geometry and light transport [S1]. Unlike implicit representations like NeRF or field-based methods like NRHints, PRTGaussian uses an explicit Gaussian representation that allows for significantly faster training and rendering speeds while maintaining high visual fidelity [S1]. It is specifically designed for diffuse materials, approximating light transport using high-order spherical harmonics to balance detail and computational efficiency [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Multi-view OLAT dataset consisting of images of an object under varying directional lighting [S1]. The dataset typically includes 25 camera positions and 200 lighting positions uniformly sampled on the upper hemisphere [S1].
*   **Output:** A set of 3D Gaussians with learned radiance transfer coefficients, enabling real-time rendering under arbitrary lighting conditions including environment maps [S1].

**Data Structures:**
Each Gaussian $g_k$ is defined by the following fields [S1]:
*   $\mu \in \mathbb{R}^3$: 3D position.
*   $R \in SO(3)$: Rotation matrix.
*   $s \in \mathbb{R}^3$: Per-axis scale factors.
*   $\sigma \in \mathbb{R}$: Opacity value.
*   $\rho \in \mathbb{R}^3$: Albedo (diffuse reflectance).

The radiance transfer for each Gaussian is not stored directly but is regressed by a neural network based on the encoded position $\mu$ [S1].

**Neural Network Architecture:**
*   **Encoder:** Multiresolution hash encoding $\phi(\mu)$ [S1].
    *   Number of levels: 32 [S1].
    *   Features per level: 8 [S1].
    *   Hash table size: $2^{20}$ [S1].
*   **Decoder:** Four-layer fully connected Multi-Layer Perceptron (MLP) [S1].
    *   Each layer has 256 neurons [S1].
    *   Input: Encoded position vector $\phi(\mu)$.
    *   Output: Radiance transfer term $T_i$ (coefficients in SH space) [S1].

**Spherical Harmonics (SH) Basis:**
*   Order $n = 9$ (up to 8th order, totaling 9 bands) [S1].
*   Basis functions $B_j(i)$ where $j$ ranges from $1$ to $n^2$ [S1].
*   Light coefficients $l_j \in \mathbb{R}^{n^2}$ are obtained by projecting the input lighting into SH space [S1].

**Algorithm Steps:**

1.  **Initial Geometry Reconstruction (Stage 1):**
    *   Sum and average the illumination from the multi-view OLAT dataset to create uniformly illuminated multi-view images [S1].
    *   Use vanilla 3D Gaussian Splatting to reconstruct coarse geometry from these images [S1].
    *   Generate a point cloud from the reconstructed geometry to initialize the positions $\mu$ of the 3D Gaussians [S1].

2.  **Gaussian Initialization (Stage 2):**
    *   Initialize the 3D Gaussians using the point cloud from Stage 1 [S1].
    *   Initialize other Gaussian properties (rotation $R$, scale $s$, opacity $\sigma$, albedo $\rho$) [S1].

3.  **Radiance Transfer Learning (Stage 2):**
    *   For each Gaussian $k$, compute the encoded position $\phi(\mu_k)$ using the hash encoder [S1].
    *   Pass $\phi(\mu_k)$ through the decoder MLP to obtain the radiance transfer term $T_k$ [S1].
    *   The radiance transfer term $T_k$ represents the integral of visibility and diffuse reflection for the Gaussian's position and normal, precomputed in SH space [S1].

4.  **Rendering:**
    *   Project each 3D Gaussian onto the 2D image plane [S1]. The 3D covariance matrix $\Sigma$ is transformed to 2D covariance $\Sigma'$ [S1]:
        $$ \Sigma' = J V \Sigma V^T J^T $$
        where $J \in \mathbb{R}^{2 \times 3}$ is the Jacobian of the projective transformation, $V \in \mathbb{R}^{3 \times 3}$ is the viewing transformation, and $\Sigma = R \text{diag}(s) \text{diag}(s)^T R^T$ [S1].
    *   Compute the opacity $\alpha_k$ for each Gaussian by estimating it from the projected 2D covariance matrix $\Sigma'$ and the stored opacity parameter $\sigma$ [S1].
    *   Calculate the color $c_k$ for each Gaussian using the PRT equation [S1]:
        $$ c_k = \rho_k \sum_{j=1}^{n^2} l_j T_{k,j} $$
        where $\rho_k$ is the albedo, $l_j$ are the SH coefficients of the current lighting, and $T_{k,j}$ are the regressed transfer coefficients [S1].
    *   Render the final pixel color $C_p$ using alpha compositing over the sorted list of Gaussians $N$ [S1]:
        $$ C_p = \sum_{k \in N} c_k \alpha_k \prod_{j=1}^{k-1} (1 - \alpha_j) $$

5.  **Training Optimization:**
    *   Compute the loss $L$ between the rendered image and the ground truth image [S1]:
        $$ L = (1 - \lambda)L1 + \lambda L_{D-SSIM} $$
        where $\lambda = 0.2$ [S1].
    *   Update the parameters of the encoder and decoder, as well as all Gaussian properties ($\mu, R, s, \sigma, \rho$), using the gradient of the loss [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class HashEncoder(nn.Module):
    def __init__(self, num_levels=32, num_features=8, table_size=2**20):
        super().__init__()
        self.num_levels = num_levels
        self.num_features = num_features
        self.table_size = table_size
        self.embeddings = nn.Embedding(table_size, num_features)
        self.embeddings.weight.data.uniform_(0.0, 1.0)

    def forward(self, x):
        # x: (N, 3) positions in normalized space
        out = []
        for level in range(self.num_levels):
            scale = 2 ** level
            shifted = x * scale
            shifted -= shifted.floor()
            x0 = shifted.floor().long()
            x1 = (x0 + 1) % (2 ** (self.num_levels + level))
            h0 = (x0[:, 0] * 73856093 ^ x0[:, 1] * 19349663 ^ x0[:, 2] * 83492791) % self.table_size
            h1 = (x1[:, 0] * 73856093 ^ x1[:, 1] * 19349663 ^ x1[:, 2] * 83492791) % self.table_size
            w0 = (shifted - x0.float()).prod(dim=1, keepdim=True)
            w1 = 1.0 - w0
            v0 = self.embeddings(h0)
            v1 = self.embeddings(h1)
            out.append((w0 * v0 + w1 * v1).flatten(1))
        return torch.cat(out, dim=1)

class DecoderMLP(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=256, num_layers=4, output_dim=81):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

def compute_sh_basis(order):
    # Returns basis functions B_j(i) for order n
    # Standard SH implementation up to order 9 (81 coefficients) [G]
    return torch.ones(81)

def project_light_to_sh(lighting_samples, order=9):
    # Projects directional lighting samples to SH coefficients
    # l_j = integral(L(i) * B_j(i) di) approximated by Monte Carlo [G]
    n_coeffs = order ** 2
    basis = compute_sh_basis(order)
    coeffs = torch.mean(lighting_samples * basis, dim=0)
    return coeffs

def compute_dssim(pred, target, window_size=11):
    # Differentiable SSIM implementation
    mu_pred = F.avg_pool2d(pred, window_size, stride=1, padding=window_size//2)
    mu_target = F.avg_pool2d(target, window_size, stride=1, padding=window_size//2)
    var_pred = F.avg_pool2d(pred**2, window_size, stride=1, padding=window_size//2) - mu_pred**2
    var_target = F.avg_pool2d(target**2, window_size, stride=1, padding=window_size//2) - mu_target**2
    cov = F.avg_pool2d(pred*target, window_size, stride=1, padding=window_size//2) - mu_pred*mu_target
    C1, C2 = 0.01**2, 0.03**2
    ssim_map = ((2*mu_pred*mu_target + C1) * (2*cov + C2)) / ((mu_pred**2 + mu_target**2 + C1) * (var_pred + var_target + C2))
    return 1.0 - torch.mean(ssim_map)

class PRTGaussian:
    def __init__(self, sh_order=9):
        self.sh_order = sh_order
        self.sh_coeffs = sh_order ** 2
        self.encoder = HashEncoder()
        self.decoder = DecoderMLP(input_dim=32*8, output_dim=self.sh_coeffs)
        self.gaussians = None

    def initialize_from_point_cloud(self, point_cloud):
        self.gaussians = {
            'mu': point_cloud.clone().detach().requires_grad_(True),
            'R': torch.eye(3).unsqueeze(0).repeat(point_cloud.shape[0], 1, 1).requires_grad_(True),
            's': torch.ones(point_cloud.shape[0], 3).requires_grad_(True),
            'sigma': torch.ones(point_cloud.shape[0], 1).requires_grad_(True),
            'rho': torch.ones(point_cloud.shape[0], 3).requires_grad_(True)
        }

    def render(self, gaussians, lighting_sh_coeffs, camera_params):
        mu = gaussians['mu']
        R = gaussians['R']
        s = gaussians['s']
        sigma = gaussians['sigma']
        rho = gaussians['rho']

        encoded_mu = self.encoder(mu)
        T = self.decoder(encoded_mu)

        # c_k = rho_k * sum(l_j * T_kj)
        transfer_sum = torch.sum(T * lighting_sh_coeffs.unsqueeze(0), dim=1)
        colors = rho * transfer_sum.unsqueeze(1)

        # Compute 2D covariance and alpha
        diag_s = torch.diag_embed(s)
        Sigma = torch.bmm(torch.bmm(R, diag_s), torch.bmm(diag_s, R.transpose(1, 2)))
        V = camera_params['view_matrix']
        J = camera_params['proj_jacobian']
        Sigma_2d = torch.bmm(torch.bmm(J, torch.bmm(V, Sigma)), torch.bmm(V.transpose(1, 2), J.transpose(1, 2)))

        # Alpha estimated from 2D covariance and opacity sigma
        alpha = sigma * torch.exp(-0.5 * torch.sum(torch.bmm(Sigma_2d.inverse(), mu.unsqueeze(2)).squeeze(2) * mu, dim=1, keepdim=True))

        # Alpha compositing
        depths = torch.bmm(V, torch.cat([mu, torch.ones_like(mu[:, :1])], dim=1).unsqueeze(2)).squeeze(2)[:, 2]
        order = torch.argsort(depths)
        alpha_sorted = alpha[order]
        colors_sorted = colors[order]

        C_p = torch.zeros_like(colors_sorted[0])
        T_alpha = torch.ones_like(alpha_sorted[0])
        for k in range(len(order)):
            C_p = C_p + colors_sorted[k] * alpha_sorted[k] * T_alpha
            T_alpha = T_alpha * (1.0 - alpha_sorted[k])
        return C_p

    def train_step(self, images, lighting_sh_coeffs, camera_params, optimizer):
        optimizer.zero_grad()
        rendered_images = self.render(self.gaussians, lighting_sh_coeffs, camera_params)
        l1_loss = torch.mean(torch.abs(rendered_images - images))
        d_ssim_loss = compute_dssim(rendered_images, images)
        lambda_val = 0.2
        loss = (1 - lambda_val) * l1_loss + lambda_val * d_ssim_loss
        loss.backward()
        optimizer.step()
        return loss.item()
```

**Edge Cases and Pitfalls:**
*   **Hard Shadows:** The low-frequency nature of the SH basis makes it inherently difficult to capture high-frequency effects such as hard shadows [S1].
*   **Specular Highlights:** The method currently only considers diffuse materials and does not account for specular highlights or other view-dependent effects [S1].
*   **Initialization:** Random initialization of Gaussians in a cube leads to poor results due to high ambiguity in inverse rendering; initial geometry reconstruction is critical [S1].

## Operating characteristics
*   **Training Time:** Approximately 15 minutes per scene on an NVIDIA RTX 4090 [S1]. This is significantly faster than field-based methods like NRHints, which take approximately 28 hours [S1].
*   **Rendering Speed:** Real-time performance, with rendering times of approximately 0.0030 seconds per frame on the same hardware [S1]. This is orders of magnitude faster than NRHints (17.95s per frame) [S1].
*   **Quality:** Achieves a PSNR of 33.63 and SSIM of 0.9438 on synthetic data, compared to NRHints' PSNR of 30.77 and SSIM of 0.9729 [S1]. The method trades a slight decrease in SSIM for a significant gain in PSNR and speed [S1].
*   **Memory:** Memory usage is determined by the number of Gaussians and the hash table size ($2^{20}$ entries) [S1].
*   **Strengths:** Explicit representation allows for efficient forward rendering; fast training and inference; high-quality relighting for diffuse objects [S1].
*   **Limitations:** Limited to diffuse materials; struggles with high-frequency details like hard shadows due to SH basis limitations; requires multi-view OLAT data for training [S1].

## Background
PRTGaussian was introduced by Libo Zhang, Yuxuan Han, Wenbin Lin, Jingwang Ling, and Feng Xu from Tsinghua University in 2024 [S1]. The method builds upon the principles of Precomputed Radiance Transfer (PRT) and 3D Gaussian Splatting (3DGS) [S1]. It addresses the challenges of inverse rendering, specifically the ill-posed nature of decoupling lighting and reflectance, by leveraging the efficiency of explicit Gaussian representations [S1]. The work was presented at the Asia-Pacific Signal and Information Processing Association Annual Summit and Conference (APSIPA ASC) in 2025 [S1].

## Sources
[S1] PRTGaussian: Efficient Relighting Using 3D Gaussians with Precomputed Radiance Transfer, https://doi.org/10.1109/apsipaasc63619.2025.10849016, fetched 2026-10-26
