# PixelNeRF

Also called: Few-shot pixelNeRF, Image-conditioned NeRF, NeRF from one or few images, Pixel-NeRF, Pixel-aligned Neural Radiance Field, Single-Image pixelNeRF, spatial CNN feature

## Overview
PixelNeRF is a learning framework that predicts a continuous neural scene representation conditioned on one or a few input images, enabling novel view synthesis in a feed-forward manner without test-time optimization [S1]. Unlike standard NeRF, which requires per-scene optimization and many calibrated views, PixelNeRF uses spatial image features aligned to each pixel to learn a scene prior, allowing it to generalize to unseen scenes and categories from sparse inputs [S1]. It differs from concurrent methods like GRF by operating in view space rather than canonical space, making it applicable to scenes with multiple objects or real-world settings where a canonical coordinate system is undefined [S1].

## How it works
PixelNeRF consists of two main components: a fully convolutional image encoder $E$ that extracts a pixel-aligned feature volume from input images, and a NeRF network $f$ that outputs density and color conditioned on these features [S1]. The model operates in the camera coordinate system of the input view(s) [S1].

### Inputs and Outputs
**Inputs:**
- One or more input images $I^{(i)}$ with known relative camera poses $P^{(i)}$ (world-to-camera transforms) [S1].
- For rendering: A target camera ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ in the world coordinate system, or directly in view space if single-view [S1].
- **Parameters:**
    - $n_{coarse}$: Number of coarse samples. Default: 128 [S5, unofficial].
    - $n_{fine}$: Number of fine samples. Default: 0 (if not using fine sampling) [S5, unofficial].
    - $lindisp$: If true, sample positions linear in disparity; else linear in distance. Default: False [S5, unofficial].
    - $white\_bkgd$: Background color assumption. Default: False [S5, unofficial].

**Outputs:**
- Rendered RGB image $\hat{\mathbf{C}}$ and depth map for the target view [S5, unofficial].

### Data Structures
1.  **Feature Volume ($W$):** A 3D tensor (or set of tensors for multi-view) of shape $(H, W, C)$, where $H, W$ are image dimensions and $C=512$ is the feature vector size [S1].
2.  **NeRF Network ($f$):** A multi-layer perceptron (MLP) with residual connections [S1].
    -   **Encoder Backbone:** ResNet34 pretrained on ImageNet [S1].
    -   **Feature Extraction:** Features are extracted prior to the first 4 pooling layers of ResNet34, upsampled via bilinear interpolation, and concatenated to form the 512-dim latent vectors [S1].
    -   **NeRF Architecture:** ResNet-style blocks. Each block has an independent linear layer for residual modulation (similar to AdaIn/SPADE) [S1].
    -   **Positional Encoding:** $\gamma(\mathbf{x})$ uses 6 exponentially increasing frequencies [S1].

### Steps
1.  **Feature Extraction (Single View):** Given input image $I$, compute the feature volume $W = E(I)$ using the pretrained ResNet34 encoder [S1].
2.  **Ray Sampling:** For a target ray with near $near$ and far $far$ distances:
    -   Generate normalized depth steps $z_{steps} \in [0, 1]$ of size $K$ (where $K = n_{coarse}$ or $n_{fine}$) [S5, unofficial].
    -   Add uniform noise for stratified sampling: $z_{steps} \leftarrow z_{steps} + \text{rand}() \cdot \text{step}$ [S5, unofficial].
    -   Compute sample positions $z$:
        -   If $lindisp$ is False: $z = near \cdot (1 - z_{steps}) + far \cdot z_{steps}$ [S5, unofficial].
        -   If $lindisp$ is True: $z = \frac{1}{\frac{1}{near} \cdot (1 - z_{steps}) + \frac{1}{far} \cdot z_{steps}}$ [S5, unofficial].
3.  **Feature Query (Single View):** For each query point $\mathbf{x}$ on the ray:
    -   Project $\mathbf{x}$ onto the input image plane to get coordinates $\pi(\mathbf{x})$ using camera intrinsics [S1].
    -   Bilinearly interpolate the feature volume $W$ at $\pi(\mathbf{x})$ to obtain the feature vector $\mathbf{w} = W(\pi(\mathbf{x}))$ [S1].
4.  **NeRF Forward Pass (Single View):**
    -   Apply positional encoding $\gamma(\mathbf{x})$ to the spatial position [S1].
    -   Input the view direction $\mathbf{d}$ at the beginning of the network to signal view similarity [S1].
    -   Pass $\gamma(\mathbf{x})$, $\mathbf{d}$, and $\mathbf{w}$ through the NeRF network $f$ [S1].
    -   The image feature $\mathbf{w}$ is incorporated as a residual at each layer of the NeRF network using independent linear layers for each block [S1].
    -   Output density $\sigma$ and color $\mathbf{c}$:
        $$ (\sigma, \mathbf{c}) = f(\gamma(\mathbf{x}), \mathbf{d}; \mathbf{w}) $$
        [S1]
5.  **Volume Rendering:** Render the output $(\sigma, \mathbf{c})$ along the ray using standard volume rendering (alpha compositing) to produce the pixel color $\hat{\mathbf{C}}(\mathbf{r})$ [S1].
6.  **Multi-View Extension:** If $n > 1$ input images are available:
    -   For each input view $i$ with image $I^{(i)}$ and transform $P^{(i)}$:
        -   Transform query point $\mathbf{x}$ and direction $\mathbf{d}$ to view $i$'s coordinate system: $\mathbf{x}^{(i)} = P^{(i)}\mathbf{x}$, $\mathbf{d}^{(i)} = R^{(i)}\mathbf{d}$ [S1].
        -   Extract feature volume $W^{(i)} = E(I^{(i)})$ [S1].
        -   Query feature $\mathbf{w}^{(i)} = W^{(i)}(\pi(\mathbf{x}^{(i)}))$ [S1].
        -   Process through initial NeRF layers $f_1$: $\mathbf{V}^{(i)} = f_1(\gamma(\mathbf{x}^{(i)}), \mathbf{d}^{(i)}; \mathbf{w}^{(i)})$ [S1].
    -   Aggregate intermediate vectors using average pooling: $\bar{\mathbf{V}} = \psi(\mathbf{V}^{(1)}, \dots, \mathbf{V}^{(n)})$ [S1].
    -   Pass aggregated features through final layers $f_2$: $(\sigma, \mathbf{c}) = f_2(\bar{\mathbf{V}})$ [S1].

### Training
The model is trained using a reconstruction loss between the rendered image and the ground truth target image $\mathbf{C}(\mathbf{r})$ for all rays $\mathbf{r}$ in the target pose $\mathbf{P}$:
$$ \mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}(\mathbf{P})} \left\| \hat{\mathbf{C}}(\mathbf{r}) - \mathbf{C}(\mathbf{r}) \right\|_2^2 $$
[S1]
No explicit 3D supervision is required [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def positional_encoding(x, num_frequencies=6):
    """Standard NeRF positional encoding with 6 exponentially increasing frequencies [G]."""
    scales = torch.tensor([2**i for i in range(num_frequencies)], dtype=x.dtype, device=x.device)
    xb = torch.reshape((x * scales[:, None]), (x.shape[0], -1))
    return torch.cat([torch.sin(xb), torch.cos(xb)], dim=1)

class PixelNeRF:
    def __init__(self, encoder, nerf_net, n_coarse=128, n_fine=0, lindisp=False, simple_output=True):
        self.encoder = encoder
        self.nerf_net = nerf_net
        self.n_coarse = n_coarse
        self.n_fine = n_fine
        self.lindisp = lindisp
        self.simple_output = simple_output

    def extract_features(self, images):
        """Extracts feature volumes from input images using the pretrained encoder [S1].
        images: Tensor of shape (B, N, C_img, H, W)
        Returns: List of feature volumes W_i, each of shape (B, 512, H, W)
        """
        features = []
        for i in range(images.shape[1]):
            W = self.encoder(images[:, i])
            features.append(W)
        return features

    def sample_rays(self, near, far, n_samples):
        """Samples points along rays [S5, unofficial].
        near, far: Tensors of shape (B, 1)
        n_samples: int
        Returns: z_steps of shape (B, n_samples) and z positions
        """
        step = 1.0 / n_samples
        z_steps = torch.linspace(0, 1 - step, n_samples, device=near.device)
        z_steps = z_steps.unsqueeze(0).repeat(near.shape[0], 1)
        z_steps += torch.rand_like(z_steps) * step

        if self.lindisp:
            inv_near = 1.0 / near
            inv_far = 1.0 / far
            z = 1.0 / (inv_near * (1 - z_steps) + inv_far * z_steps)
        else:
            z = near * (1 - z_steps) + far * z_steps
        return z_steps, z

    def query_feature_single(self, x, intrinsics, W):
        """Projects 3D point x to 2D image plane and interpolates feature [S1].
        x: Tensor of shape (B, 3) in view coordinates
        intrinsics: Camera intrinsic matrix of shape (B, 3, 3)
        W: Feature volume of shape (B, 512, H, W)
        Returns: Feature vector of shape (B, 512)
        """
        x_proj = torch.bmm(intrinsics, x.unsqueeze(2)).squeeze(2)
        u = x_proj[:, 0] / x_proj[:, 2]
        v = x_proj[:, 1] / x_proj[:, 2]
        h, w = W.shape[2], W.shape[3]
        u_norm = 2.0 * (u / w) - 1.0
        v_norm = 2.0 * (v / h) - 1.0
        coords = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(1)
        W_feat = F.grid_sample(W, coords, align_corners=False)
        return W_feat.squeeze(-1).squeeze(-1)

    def forward_single(self, x, d, W, intrinsics):
        """Forward pass for single view [S1].
        x: Query points (B, 3)
        d: View directions (B, 3)
        W: Feature volume (B, 512, H, W)
        intrinsics: Camera intrinsics (B, 3, 3)
        """
        w = self.query_feature_single(x, intrinsics, W)
        x_enc = positional_encoding(x, num_frequencies=6)
        sigma, c = self.nerf_net(x_enc, d, w)
        return sigma, c

    def forward_multi(self, x, d, images, poses, intrinsics):
        """Forward pass for multi-view [S1].
        x: Query points (B, 3) in world coordinates
        d: View directions (B, 3) in world coordinates
        images: Input images (B, N, C, H, W)
        poses: World-to-camera transforms (B, N, 4, 4)
        intrinsics: Camera intrinsics (B, N, 3, 3)
        """
        B, N = images.shape[:2]
        intermediate_vectors = []
        for i in range(N):
            P_i = poses[:, i]
            R_i = P_i[:, :3, :3]
            T_i = P_i[:, :3, 3]
            x_i = torch.bmm(R_i, x.unsqueeze(2)).squeeze(2) + T_i
            d_i = torch.bmm(R_i, d.unsqueeze(2)).squeeze(2)
            W_i = self.extract_features(images[:, i:i+1])[0]
            w_i = self.query_feature_single(x_i, intrinsics[:, i], W_i)
            x_enc = positional_encoding(x_i, num_frequencies=6)
            V_i = self.nerf_net.f1(x_enc, d_i, w_i)
            intermediate_vectors.append(V_i)
        V_agg = torch.stack(intermediate_vectors, dim=1)
        V_mean = V_agg.mean(dim=1)
        sigma, c = self.nerf_net.f2(V_mean)
        return sigma, c

    def render(self, rays, images, poses, intrinsics):
        """Full rendering pipeline [S5, unofficial].
        rays: (B, 8) where rays[:, -2:-1] is near, rays[:, -1:] is far
        """
        if rays.shape[0] == 0:
            return torch.zeros((0, 3), device=rays.device), torch.zeros((0,), device=rays.device)
        near = rays[:, -2:-1]
        far = rays[:, -1:]
        origins = rays[:, :3]
        directions = rays[:, 3:6]
        
        z_steps_coarse, z_coarse = self.sample_rays(near, far, self.n_coarse)
        origins_coarse = origins.unsqueeze(1).repeat(1, z_coarse.shape[1], 1)
        directions_coarse = directions.unsqueeze(1).repeat(1, z_coarse.shape[1], 1)
        x_coarse = origins_coarse + z_coarse.unsqueeze(2) * directions_coarse
        
        # Assume single view for simplicity, or pass first view
        W = self.extract_features(images)[0]
        sigma_coarse, c_coarse = self.forward_single(x_coarse, directions_coarse, W, intrinsics)
        
        # Volume rendering
        T = torch.cumprod(torch.cat([torch.ones_like(sigma_coarse[:, :1]), 1 - sigma_coarse + 1e-10], dim=1), dim=1)[:, :-1]
        weights = sigma_coarse * T
        rgb = torch.sum(weights.unsqueeze(2) * c_coarse, dim=1)
        depth = torch.sum(weights * z_coarse, dim=1)
        
        if self.simple_output:
            return rgb, depth
        else:
            return {"coarse": {"rgb": rgb, "depth": depth}}
```

### Edge Cases and Pitfalls
-   **Sparse View Artifacts:** With sparse-view inputs, the surface learned can be inconsistent, leading to ghost-like or blurry artifacts in novel view rendering [S7].
-   **Overfitting:** On datasets like DTU, the model may overfit significantly to the training set; using validation sets for testing is recommended [S5, unofficial].
-   **Training Configuration:** Training with random numbers of views (e.g., 1 or 2) per batch can degrade performance, especially for 1-view synthesis; using a fixed number of views is preferable [S5, unofficial].
-   **Coordinate System:** The model predicts NeRF in the camera coordinate system of the input image, not a canonical frame. This is crucial for generalization to unseen categories and multi-object scenes [S1].

## Operating characteristics
-   **Time Complexity:** Rendering is feed-forward, so it is significantly faster than per-scene optimization NeRF [S1]. Rendering time depends on the number of samples and network depth; for example, on the Feet dataset, rendering took 2.189 s, and on the Chest dataset, 5.493 s [S6].
-   **Memory Complexity:** Requires storing the feature volume $W$ for each input image [S1]. The feature vector size is 512 [S1]. Batch size $R$ (rays per object) defaults to 50,000 for evaluation and 128 for training, adjustable based on GPU memory (up to 100,000 on large-memory GPUs) [S5, unofficial].
-   **Strengths:** Enables novel view synthesis from a single or few images without test-time optimization. Generalizes to unseen object categories and real scenes [S1]. Preserves fine details and textures better than global latent codes [S1].
-   **Limitations:** Performance margins may be smaller compared to methods like Instant-NGP (e.g., 3D SSIM 0.031 vs 0.058 in Chest dataset) [S6]. Inconsistent geometry with very sparse views [S7].
-   **When to Use:** When only a few calibrated images are available and fast inference is required [S1]. Suitable for single-view or few-shot novel view synthesis [S1].
-   **When Not to Use:** When high-fidelity geometry is critical and many views are available (standard NeRF or Instant-NGP may perform better) [S6]. When a canonical coordinate system is well-defined and known [S1].

## Background
PixelNeRF was introduced by Alex Yu, Vickie Ye, Matthew Tancik, and Angjoo Kanazawa from UC Berkeley [S5, unofficial]. The method was presented at CVPR 2021 [S1]. It addresses the limitation of standard NeRF, which requires per-scene optimization and many views, by conditioning the neural network on spatial image features. This allows the network to learn a scene prior across multiple scenes, enabling feed-forward inference [S1]. It differs from concurrent work GRF by operating in view space rather than canonical space [S1]. The method has been evaluated on ShapeNet benchmarks (chair, car classes), DTU MVS dataset, and real car images [S5, unofficial]. It has also been applied in medical imaging for high-fidelity volume reconstruction [S6].

## Sources
[S1] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S4] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S5] sxyu/pixel-nerf, https://github.com/sxyu/pixel-nerf, fetched 2026-10-26 (unofficial)
[S6] The Adaption of Recent New Concepts in Neural Radiance Fields and Their Role for High-Fidelity Volume Reconstruction in Medical Images., https://doi.org/10.3390/s24185923, fetched 2026-10-26
[S7] DoubleField: Bridging the Neural Surface and Radiance Fields for High-fidelity Human Reconstruction and Rendering, https://doi.org/10.1109/cvpr52688.2022.01541, fetched 2026-10-29
[S8] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
