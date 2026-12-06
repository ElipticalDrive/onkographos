# PixelNeRF

Also called: Few-shot pixelNeRF, Image-conditioned NeRF, NeRF from one or few images, Pixel-NeRF, Pixel-aligned Neural Radiance Field, Single-Image pixelNeRF, spatial CNN feature

## Overview
PixelNeRF is a learning framework that predicts a continuous neural scene representation (NeRF) conditioned on one or a few input images, enabling novel view synthesis in a feed-forward manner without per-scene optimization [S1]. Unlike standard NeRF, which requires many calibrated views and lengthy optimization for each scene, PixelNeRF uses spatial image features aligned to each pixel to learn a scene prior, allowing it to generalize to unseen scenes and categories from sparse inputs [S1]. It operates in the camera coordinate system of the input view rather than a canonical space, making it applicable to scenes with multiple objects or real-world settings where a canonical frame is undefined [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** One or more input images $\{I^{(i)}\}$ with known relative camera poses $\{P^{(i)}\}$ (rotation $R^{(i)}$ and translation $t^{(i)}$) [S1]. For a target view, the camera ray is defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ in the world or input view coordinate system [G].
*   **Outputs:** For each ray, a rendered color $\mathbf{C}(\mathbf{r})$ and depth, derived from predicted density $\sigma$ and color $\mathbf{c}$ at sampled points [S1].

**Data Structures:**
1.  **Feature Volume ($W$):** A 3D tensor (or set of tensors for multi-view) representing the image feature grid. For a single image $I$, $W = E(I)$, where $E$ is a fully convolutional encoder [S1]. The spatial dimensions correspond to the image plane, and the channel dimension is the feature size (typically 512) [S1].
2.  **NeRF Network ($f$):** A Multi-Layer Perceptron (MLP) or ResNet-based architecture [S1]. It takes positional encoding $\gamma(\mathbf{x})$, view direction $\mathbf{d}$, and image features as input [S1]. It outputs density $\sigma \in \mathbb{R}$ and color $\mathbf{c} \in \mathbb{R}^3$ [S1].
3.  **Sampling Points:** A set of 3D points $\mathbf{x}$ along the ray, sampled between near and far bounds [G].

**Numbered Steps:**

1.  **Feature Extraction:** Encode each input image $I^{(i)}$ into a feature volume $W^{(i)}$ using a pretrained CNN backbone (e.g., ResNet34) [S1]. Features are extracted prior to the first 4 pooling layers, upsampled via bilinear interpolation, and concatenated to form 512-dimensional latent vectors aligned to each pixel [S1].
2.  **Coordinate Transformation (Multi-View Only):** For a query point $\mathbf{x}$ and direction $\mathbf{d}$ in the target view, transform them into the coordinate system of each input view $i$:
    $$ \mathbf{x}^{(i)} = \mathbf{P}^{(i)}\mathbf{x} $$
    $$ \mathbf{d}^{(i)} = \mathbf{R}^{(i)}\mathbf{d} $$
    where $\mathbf{P}^{(i)}$ is the world-to-camera transform matrix and $\mathbf{R}^{(i)}$ is the rotation component [S1]. In the single-view case, $\mathbf{x}^{(1)} = \mathbf{x}$ and $\mathbf{d}^{(1)} = \mathbf{d}$ [S1].
3.  **Ray Sampling:** Sample points $\mathbf{x}$ along the ray [S5, unofficial].
    *   Calculate step size: $step = 1.0 / n_{coarse}$ [S5, unofficial].
    *   Generate normalized depths: $z_{steps} = \text{linspace}(0, 1 - step, n_{coarse})$ [S5, unofficial].
    *   Add stratified noise: $z_{steps} += \text{rand}() \cdot step$ [S5, unofficial].
    *   Compute 3D positions $z$ based on near ($near$) and far ($far$) bounds:
        *   If `lindisp` is False (linear in distance): $z = near \cdot (1 - z_{steps}) + far \cdot z_{steps}$ [S5, unofficial].
        *   If `lindisp` is True (linear in disparity): $z = \frac{1}{\frac{1}{near} \cdot (1 - z_{steps}) + \frac{1}{far} \cdot z_{steps}}$ [S5, unofficial].
    *   Convert $z$ to 3D coordinates $\mathbf{x}$ using the ray origin and direction [G].
4.  **Feature Query:** For each sampled point $\mathbf{x}^{(i)}$ in view $i$'s coordinate system:
    *   Project $\mathbf{x}^{(i)}$ onto the image plane to obtain 2D coordinates $\pi(\mathbf{x}^{(i)})$ using the camera intrinsics [S1].
    *   Bilinearly interpolate the feature volume $W^{(i)}$ at $\pi(\mathbf{x}^{(i)})$ to extract the feature vector $\mathbf{F}^{(i)} = W^{(i)}(\pi(\mathbf{x}^{(i)}))$ [S1].
5.  **NeRF Forward Pass (Single View):**
    *   Apply positional encoding $\gamma(\mathbf{x})$ to $\mathbf{x}$ using 6 exponentially increasing frequencies [S1].
    *   Input $\gamma(\mathbf{x})$, $\mathbf{d}$, and $\mathbf{F}$ into the NeRF network $f$ [S1].
    *   The image feature $\mathbf{F}$ is incorporated as a residual at each layer of the network. Specifically, for each ResNet block, an independent linear layer transforms $\mathbf{F}$, which is then added as a residual to the block's output (similar to AdaIn/SPADE) [S1].
    *   Output: $(\sigma, \mathbf{c}) = f(\gamma(\mathbf{x}), \mathbf{d}; \mathbf{F})$ [S1].
6.  **NeRF Forward Pass (Multi-View):**
    *   Process inputs for each view $i$ independently through the initial layers $f_1$ to obtain intermediate vectors:
        $$ \mathbf{V}^{(i)} = f_1 \left( \gamma(\mathbf{x}^{(i)}), \mathbf{d}^{(i)}; \mathbf{F}^{(i)} \right) $$
        [S1].
    *   Aggregate the intermediate vectors $\mathbf{V}^{(1)}, \dots, \mathbf{V}^{(n)}$ using average pooling $\psi$:
        $$ \mathbf{V}_{agg} = \psi \left( \mathbf{V}^{(1)}, \dots, \mathbf{V}^{(n)} \right) $$
        [S1].
    *   Pass $\mathbf{V}_{agg}$ through the final layers $f_2$ to obtain density and color:
        $$ (\sigma, \mathbf{c}) = f_2 \left( \mathbf{V}_{agg} \right) $$
        [S1].
7.  **Volume Rendering:** Render the color $\mathbf{C}(\mathbf{r})$ along the ray using the predicted $\sigma$ and $\mathbf{c}$ values and the standard NeRF volume rendering equation [S1].
8.  **Loss Computation:** Train the model by minimizing the reconstruction loss between the rendered pixel values $\hat{\mathbf{C}}(\mathbf{r})$ and the ground truth target image $\mathbf{C}(\mathbf{r})$:
    $$ \mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}(\mathbf{P})} \left\| \hat{\mathbf{C}}(\mathbf{r}) - \mathbf{C}(\mathbf{r}) \right\|_2^2 $$
    where $\mathcal{R}(\mathbf{P})$ is the set of all camera rays for the target pose $\mathbf{P}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PixelNeRF:
    def __init__(self, image_encoder, nerf_network, n_coarse=128, n_fine=0, lindisp=False, white_bkgd=False):
        self.image_encoder = image_encoder
        self.nerf_network = nerf_network
        self.n_coarse = n_coarse
        self.n_fine = n_fine
        self.lindisp = lindisp
        self.white_bkgd = white_bkgd

    def extract_features(self, images):
        """Extracts feature volumes from input images."""
        features = []
        for i in range(images.shape[1]):
            img = images[:, i]
            W = self.image_encoder(img)
            features.append(W)
        return features

    def sample_points(self, rays, near, far):
        """Samples points along rays using stratified uniform sampling."""
        near = rays[:, -2:-1]
        far = rays[:, -1:]
        step = 1.0 / self.n_coarse
        z_steps = torch.linspace(0, 1 - step, self.n_coarse, device=rays.device)
        z_steps = z_steps.repeat(rays.shape[0], 1)
        z_steps += torch.rand_like(z_steps) * step
        if not self.lindisp:
            z_vals = near * (1 - z_steps) + far * z_steps
        else:
            z_vals = 1.0 / (1.0/near * (1 - z_steps) + 1.0/far * z_steps)
        xyz = rays[:, :3] + rays[:, 3:6] * z_vals.unsqueeze(-1)
        return z_vals, xyz

    def query_features(self, xyz, features, intrinsics, view_transforms=None):
        """Projects 3D points to image plane and interpolates features."""
        all_features = []
        for i, W in enumerate(features):
            if view_transforms is not None:
                P = view_transforms[i]
                ones = torch.ones_like(xyz[..., :1])
                xyz_h = torch.cat([xyz, ones], dim=-1)
                x_i = torch.matmul(xyz_h, P.T)[:, :, :3]
            else:
                x_i = xyz
            uv = torch.matmul(x_i, intrinsics[i].T)
            uv = uv[..., :2] / uv[..., 2:]
            uv = (uv / torch.tensor([W.shape[-1], W.shape[-2]], device=uv.device) * 2 - 1)
            F_i = F.grid_sample(W, uv.unsqueeze(1), mode='bilinear', align_corners=True)
            F_i = F_i.squeeze(2).permute(0, 2, 1)
            all_features.append(F_i)
        return all_features

    def positional_encoding(self, x, num_frequencies=6):
        """Standard NeRF positional encoding [G]."""
        scales = 2 ** torch.arange(num_frequencies, device=x.device).float()
        scaled_x = x.unsqueeze(-1) * scales
        return torch.cat([torch.sin(scaled_x), torch.cos(scaled_x)], dim=-1)

    def forward_single_view(self, xyz, d, F):
        """Forward pass for single view."""
        gamma_x = self.positional_encoding(xyz)
        sigma, c = self.nerf_network(gamma_x, d, F)
        return sigma, c

    def forward_multi_view(self, xyz, d, features, view_transforms):
        """Forward pass for multi-view."""
        F_list = self.query_features(xyz, features, intrinsics=None, view_transforms=view_transforms)
        V_list = []
        for i, F_i in enumerate(F_list):
            P = view_transforms[i]
            ones = torch.ones_like(xyz[..., :1])
            xyz_h = torch.cat([xyz, ones], dim=-1)
            x_i = torch.matmul(xyz_h, P.T)[:, :, :3]
            R = P[:, :3, :3]
            d_i = torch.matmul(d.unsqueeze(1), R.T).squeeze(1)
            gamma_x_i = self.positional_encoding(x_i)
            V_i = self.nerf_network.f1(gamma_x_i, d_i, F_i)
            V_list.append(V_i)
        V_agg = torch.stack(V_list, dim=1).mean(dim=1)
        sigma, c = self.nerf_network.f2(V_agg)
        return sigma, c

    def volume_render(self, z_vals, sigma, c):
        """Standard NeRF volume rendering [G]."""
        dists = z_vals[..., 1:] - z_vals[..., :-1]
        dists = torch.cat([dists, torch.tensor([1e10], device=z_vals.device).expand(dists[..., :1].shape)], dim=-1)
        alpha = 1.0 - torch.exp(-sigma * dists)
        T = torch.cumprod(1.0 - alpha + 1e-10, dim=-2)
        weights = alpha * T[..., :-1]
        rgb = torch.sum(weights.unsqueeze(-1) * c, dim=-2)
        depth = torch.sum(weights * z_vals, dim=-2)
        return rgb, depth

    def render(self, rays, images, intrinsics, view_transforms=None):
        """Main rendering function."""
        if rays.shape[0] == 0:
            return torch.zeros((0, 3), device=rays.device), torch.zeros((0,), device=rays.device)
        features = self.extract_features(images)
        z_vals, xyz = self.sample_points(rays, near=rays[:, -2:-1], far=rays[:, -1:])
        if view_transforms is None:
            F = self.query_features(xyz, features, intrinsics)
            sigma, c = self.forward_single_view(xyz, rays[:, 3:6], F)
        else:
            sigma, c = self.forward_multi_view(xyz, rays[:, 3:6], features, view_transforms)
        rgb, depth = self.volume_render(z_vals, sigma, c)
        return rgb, depth
```

**Parameters:**
*   `n_coarse`: Number of coarse samples. Default: 128 [S5, unofficial].
*   `n_fine`: Number of fine samples. Default: 0 [S5, unofficial].
*   `lindisp`: If true, sample linearly in disparity. Default: False [S5, unofficial].
*   `white_bkgd`: If true, background is white. Default: False [S5, unofficial].
*   `R`: Batch size of rendered rays. Default: 50,000 (eval), 128 (train) [S5, unofficial].
*   Positional encoding: 6 exponentially increasing frequencies [S1].
*   Feature vector size: 512 [S1].
*   CNN Backbone: ResNet34 pretrained on ImageNet [S1].

**Edge Cases and Pitfalls:**
*   **Overfitting:** On datasets like DTU, the model can overfit significantly to the training set. It is recommended to use the validation set for testing if the dataset is small [S5, unofficial].
*   **Sparse View Artifacts:** With very sparse inputs, the learned surface can be inconsistent, leading to ghost-like or blurry artifacts in novel views [S7].
*   **Training Configuration:** Training with random numbers of views (e.g., 1 or 2) per batch can degrade performance, especially for 1-view synthesis. Using a fixed number of views during training is preferable [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering is feed-forward, so it is significantly faster than standard NeRF which requires per-scene optimization [S1]. Rendering time depends on the number of samples and network depth [G]. For example, rendering times were reported as 2.189 s for the Feet dataset and 5.493 s for the Chest dataset [S6].
*   **Memory Complexity:** Requires storing the feature volumes for input images and the neural network weights [S1]. The feature volume size depends on the input image resolution and feature dimension (512) [S1]. Ray batching (`R`) controls GPU memory usage during rendering [S5, unofficial].
*   **Strengths:** Enables novel view synthesis from a single or few images without test-time optimization. Generalizes to unseen scenes and categories [S1]. Preserves fine details and textures better than global latent code methods [S1].
*   **Limitations:** Performance may be lower than methods like Instant-NGP on some metrics (e.g., 3D SSIM) [S6]. Inconsistent geometry with very sparse views [S7]. Requires known camera poses for multi-view inputs [S1].

## Background
PixelNeRF was introduced by Alex Yu, Vickie Ye, Matthew Tancik, and Angjoo Kanazawa from UC Berkeley [S1]. It addresses the limitation of standard NeRF, which requires per-scene optimization and many views, by conditioning the NeRF on spatial image features. This allows the network to learn a scene prior across multiple scenes, enabling few-shot novel view synthesis [S1]. It differs from concurrent work like GRF by operating in view space rather than canonical space [S1].

## Sources
[S1] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S4] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S5] sxyu/pixel-nerf, https://github.com/sxyu/pixel-nerf, fetched 2026-10-26 (unofficial)
[S6] The Adaption of Recent New Concepts in Neural Radiance Fields and Their Role for High-Fidelity Volume Reconstruction in Medical Images., https://doi.org/10.3390/s24185923, fetched 2026-10-26
[S7] DoubleField: Bridging the Neural Surface and Radiance Fields for High-fidelity Human Reconstruction and Rendering, https://doi.org/10.1109/cvpr52688.2022.01541, fetched 2026-10-29
[S8] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
