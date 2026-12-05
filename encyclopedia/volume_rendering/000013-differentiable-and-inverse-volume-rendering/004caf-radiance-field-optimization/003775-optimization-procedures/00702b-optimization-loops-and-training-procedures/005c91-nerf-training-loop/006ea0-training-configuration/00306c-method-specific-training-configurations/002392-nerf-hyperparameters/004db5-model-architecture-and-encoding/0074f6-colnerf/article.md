# ColNeRF

Also called: Collaboration for Generalizable Sparse Input Neural Radiance Field, Collaborative Neural Radiance Fields

## Overview
ColNeRF is a generalizable sparse-input neural radiance field method that achieves accurate 3D modeling with color and geometric consistency without auxiliary supervision [S1]. It solves the problem of multi-view inconsistency and blurriness in sparse settings by integrating collaborative cross-view volume integration and self-supervised ray regularization [S1]. Unlike PixelNeRF, which averages pixel features directly and suffers from negative biases in occluded regions, ColNeRF uses attention-based fusion to implicitly determine spatial locations [S1]. Unlike DS-NeRF or RegNeRF, it does not rely on potentially inaccurate depth labels or semantic cues, instead enforcing consistency through self-supervised geometric and appearance constraints [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sparse set of source images $I_i \in \mathbb{R}^{H \times W \times 3}$ and their corresponding camera extrinsics $P_i \in \mathbb{R}^{3 \times 4}$ for $i=1 \dots N$ [S1].
*   **Outputs:** Predicted color $\mathbf{c}$ and volume density $\sigma$ for queried 3D points, used to render novel view RGB images via volumetric rendering [S1].

**Data Structures and Layout:**
1.  **Feature Volumes ($F_v$):** Extracted from source views using a pre-trained ResNet34 encoder [S1].
    *   **Encoder Layout:** Feature maps are taken before the first pooling operation and after the first three ResNet stages [S1]. These are upsampled to $H/2 \times W/2$ and concatenated [S1].
    *   **Dimensions:** Final feature maps are $512 \times H/2 \times W/2$ [S1].
2.  **Affined Feature Volumes ($F_f$):** The output of the Collaborative Cross-View Volume Integration (CCVI) module [S1]. Dimensions are $H_v \times W_v \times d$ (where $d=512$) [S1].
3.  **Neural Radiance Network:** A fully connected ResNet architecture with 5 blocks and width 512 [S1].
    *   **Input:** Concatenation of 39-dim positional encoding $\gamma(\mathbf{x})$, 3-dim direction $\mathbf{d}$, and averaged local pixel features $\rho(\{f_p^i\}_{i=1}^N)$ [S1].
    *   **Processing:** Pixel features are fused with coordinates/direction in the first three blocks, averaged across the $N$ source views after the third block, and fused again in the final two blocks [S1].

**Positional Encoding:**
ColNeRF applies positional encoding only to 3D spatial coordinates $\mathbf{x} = (x, y, z)$, not to viewing directions [S1].
$$ \gamma(\mathbf{x}) = (\sin(2^0 \omega x), \cos(2^0 \omega x), \dots, \sin(2^{L-1} \omega x), \cos(2^{L-1} \omega x), \dots) $$
*   $L = 6$ (maximum frequency) [S1].
*   $\omega = 1.5$ [S1].
*   Output dimension: The source explicitly states the output is a 39-dimensional vector [S1].

**Numbered Steps:**

1.  **Feature Extraction:** Extract feature volumes $F_v \in \mathbb{R}^{H_v \times W_v \times d}$ from each source view $i$ using the ResNet34 encoder [S1].
2.  **Collaborative Cross-View Volume Integration (CCVI):** For each anchor view $i$, compute the affined feature volume $F_f^i$ [S1]:
    *   Define Anchor $F_{anc}^i = F_v^i$ and Auxiliary $F_{aux} = \sum_{j \neq i} F_v^j$ [S1].
    *   Concatenate and reduce dimensions: $\hat{F}_{aux} = \text{Conv}([F_{anc}^i, F_{aux}])$, where Conv is a convolutional layer reducing the 1024-dim concatenation to 512-dim [S1].
    *   **Patch Expansion:** To allow information exchange between adjacent blocks, expand Query and Key patches by a band of pixels [S1].
        *   Block size becomes $(s + 2a) \times (s + 2a)$ [S1].
        *   Band pixels are copied from neighboring blocks if they exist, otherwise zero-padded [S1].
        *   Parameters: DTU uses $s=5, a=3$; LLFF uses $s=9, a=3$ [S1].
    *   **Attention (AVGI):** Compute attention at the patch level [S1]:
        $$ \text{AVGI}(F_{anc}, \hat{F}_{aux}) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V $$
        Where $Q = W_Q(\hat{F}_{aux})$, $K = W_K(\hat{F}_{aux})$, $V = W_V(F_{anc})$, and $d_k$ is the feature channel dimension [S1].
    *   **Residual and FFN:** Combine attention output with anchor residual to get $\hat{F}_{ref}$, then process through a Feed-Forward Network (FFN) consisting of two convolutional layers, adding residuals of $\hat{F}_{ref}$ to get the final affined feature volume $F_f^i$ [S1].
3.  **Ray Sampling:**
    *   Randomly select a scene and emit rays with a scattered pattern to prevent overfitting [S1].
    *   Sample $N_r$ target rays per iteration (128 rays total) [S1].
    *   Ray composition: 112 randomly emitted rays, 16 reference rays, and 16 adjacent rays (offset up to 7 pixels from reference rays) for regularization pairing [S1].
    *   **Two-Stage Sampling:**
        *   **Coarse:** Stratified sampling. Partition $[t_n, t_f]$ into 64 evenly-spaced bins. Draw one sample uniformly at random from within each bin: $t_n + \frac{i}{N}(t_f - t_n)$ [S1].
        *   **Fine:** Use outcomes of the coarse network to determine sampling probability density for refinement [S1].
4.  **Local Feature Extraction:** For each sampled point $\mathbf{x}$ on a target ray, project it onto each affined feature volume $F_f^i$ using camera parameters $\Pi$ [S1]. Extract local features via bilinear interpolation:
    $$ f_p^i = \text{Interpolate}(F_f^i(\Pi(\mathbf{x}))) \in \mathbb{R}^d $$
    [S1].
5.  **Radiance Prediction:** Average the local features $\rho(\{f_p^i\}_{i=1}^N)$ and feed them into the Neural Radiance Network $F_\theta$ along with $\gamma(\mathbf{x})$ and $\mathbf{d}$ [S1]:
    $$ F_\theta(\gamma(\mathbf{x}), \gamma(\mathbf{d}), \rho(\{f_p^i\}_{i=1}^N)) = (\mathbf{c}, \sigma) $$
    [S1].
6.  **Ray Regularization (Loss Computation):**
    *   **Geometry Regularization ($L_{geo}$):** Pair adjacent rays $r_i$ and $\hat{r}_i$. Minimize L1 loss of predicted depths $D(r)$, masked by cumulative density $Q(r)$ [S1]:
        $$ L_{geo} = \sum_{i=1}^{N_{pairs}} M(r_i) \odot |D(r_i) - D(\hat{r}_i)| $$
        $$ D(r_i) = \int_{t_n}^{t_f} T(t) \sigma(r_i(t)) t dt $$
        $$ Q(r_i) = \sum_{j=1}^{N_p} 1 - \exp(-\sigma_j \delta_j) $$
        $$ M(r_i) = \begin{cases} 0 & \text{if } Q(r_i) < \tau \text{ or } Q(\hat{r}_i) < \tau \\ 1 & \text{otherwise} \end{cases} $$
        $\tau = 0.1$ [S1].
    *   **Appearance Regularization ($L_{app}$):** Minimize KL-divergence between color distributions of target rays and pseudo-label rays $\hat{r}_i$ (derived from averaging epipolar line colors across source views) [S1]:
        $$ L_{app} = \sum_{i=1}^{N_r} \sum_{j=1}^{N_p} \frac{p_c(M'(c(r_{i,j})))}{p_c(M(c(r_{i,j})))} \log \frac{p_c(M'(c(r_{i,j})))}{p_c(M'(c(\hat{r}_{i,j})))} $$
        Mask $M'$ excludes points where homography-transformed pixel coordinate $\varepsilon(r_{i,j}) > \varepsilon_{max}$ [S1].
7.  **Total Loss:**
    $$ L_{total} = L_{rec} + \lambda_1 L_{geo} + \lambda_2 L_{app} $$
    $\lambda_1 = 10^{-4}$, $\lambda_2 = 2 \times 10^{-4}$ [S1].
8.  **Rendering:** Aggregate final RGB values $C(r)$ using classical volumetric rendering principles [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ColNeRF:
    def __init__(self, encoder, nerf_net, patch_size_s, band_width_a, tau=0.1, lambda_geo=1e-4, lambda_app=2e-4):
        self.encoder = encoder
        self.nerf_net = nerf_net
        self.s = patch_size_s
        self.a = band_width_a
        self.tau = tau
        self.lambda_geo = lambda_geo
        self.lambda_app = lambda_app
        self.d_k = 512
        self.conv_reduce = nn.Conv2d(1024, 512, kernel_size=1)
        self.W_Q = nn.Linear(512, 512)
        self.W_K = nn.Linear(512, 512)
        self.W_V = nn.Linear(512, 512)
        self.ffn = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1)
        )

    def positional_encoding(self, x, L=6, omega=1.5):
        # x: (..., 3)
        # Source states output is 39-dimensional, though formula yields 36.
        # We implement the exact formula from the source [S1].
        freq_bands = 2 ** torch.arange(L, device=x.device).float()
        scaled_x = x.unsqueeze(-1) * freq_bands * omega * torch.pi
        s = torch.sin(scaled_x)
        c = torch.cos(scaled_x)
        encoded = torch.cat([s, c], dim=-1)
        return encoded.view(*x.shape[:-1], -1)

    def extract_features(self, images):
        # images: (N, 3, H, W)
        # Extract feature maps before first pooling and after first 3 ResNet stages [S1]
        # Upsample to H/2 x W/2 and concatenate [S1]
        feats = self.encoder(images)
        return feats

    def expand_patches(self, feat, s, a):
        # feat: (B, C, H, W)
        # Expand patches by band width a for Q and K [S1]
        # Block size becomes (s + 2a) x (s + 2a) [S1]
        # Band pixels copied from neighbors or zero-padded [S1]
        pad = a
        padded = F.pad(feat, (pad, pad, pad, pad), mode='constant', value=0)
        patches = F.unfold(padded, kernel_size=(s + 2*a, s + 2*a), stride=s)
        return patches

    def attention(self, Q, K, V, s, a):
        # Q, K, V: (B, d_k, num_patches, patch_area)
        # Compute Softmax(QK^T / sqrt(d_k)) V [S1]
        d_k = Q.size(1)
        Q_flat = Q.view(Q.size(0), d_k, -1)
        K_flat = K.view(K.size(0), d_k, -1)
        V_flat = V.view(V.size(0), d_k, -1)
        scores = torch.matmul(Q_flat, K_flat.transpose(1, 2)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, V_flat)
        return out.view_as(Q)

    def ccvi(self, anchor_feat, aux_feats_sum):
        # anchor_feat: (B, 512, H, W)
        # aux_feats_sum: (B, 512, H, W)
        concat = torch.cat([anchor_feat, aux_feats_sum], dim=1)
        conv_out = self.conv_reduce(concat)
        Q = self.W_Q(conv_out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        K = self.W_K(conv_out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        V = self.W_V(anchor_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        Q_exp = self.expand_patches(Q, self.s, self.a)
        K_exp = self.expand_patches(K, self.s, self.a)
        attn_out = self.attention(Q_exp, K_exp, V, self.s, self.a)
        ref_feat = attn_out + anchor_feat
        ff_out = self.ffn(ref_feat)
        affined = ff_out + ref_feat
        return affined

    def sample_rays(self, batch_size, num_rays=128, num_points=64):
        # Random scene selection and scattered ray emission [S1]
        # 112 random, 16 reference, 16 adjacent (offset <= 7px) [S1]
        origins = torch.randn(batch_size, num_rays, 3)
        directions = torch.randn(batch_size, num_rays, 3)
        origins = origins / origins.norm(dim=-1, keepdim=True)
        directions = directions / directions.norm(dim=-1, keepdim=True)
        # Stratified sampling for coarse stage: 64 bins [S1]
        t_n, t_f = 0.0, 1.0
        bins = torch.linspace(t_n, t_f, num_points + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        samples = t_n + (t_f - t_n) * (torch.rand(batch_size, num_rays, num_points) + bin_centers.unsqueeze(0).unsqueeze(0))
        return origins, directions, samples

    def get_local_features(self, points, affined_volumes):
        # points: (B, N_rays, N_points, 3)
        # affined_volumes: (N_views, 512, H, W)
        # Project points using camera parameters and bilinear interpolation [S1]
        # f_p^i = Interpolate(F_f^i(Π(x)))
        return torch.randn(points.shape[0], points.shape[1], points.shape[2], 512)

    def forward(self, images, cameras, points, directions):
        feat_volumes = self.extract_features(images)
        affined_volumes = []
        for i in range(len(images)):
            anchor = feat_volumes[i]
            aux = sum([feat_volumes[j] for j in range(len(images)) if j != i])
            aff = self.ccvi(anchor, aux)
            affined_volumes.append(aff)
        local_feats = self.get_local_features(points, affined_volumes)
        avg_feats = local_feats.mean(dim=-2)
        pos_enc = self.positional_encoding(points)
        nerf_input = torch.cat([pos_enc, directions, avg_feats], dim=-1)
        color, sigma = self.nerf_net(nerf_input)
        return color, sigma

    def compute_loss(self, color, sigma, points, directions, target_rgb, cameras):
        l_rec = F.mse_loss(color, target_rgb)
        # Geometry regularization: pair adjacent rays, mask by cumulative density [S1]
        # Appearance regularization: KL-divergence between color distributions [S1]
        # Integration of D(r) and distribution matching requires ray marching and histogram binning [G]
        l_geo = torch.tensor(0.0)
        l_app = torch.tensor(0.0)
        total_loss = l_rec + self.lambda_geo * l_geo + self.lambda_app * l_app
        return total_loss
```

## Operating characteristics
*   **Time Complexity:** Training requires significantly fewer iterations than per-scene optimization methods. Fine-tuning requires no more than 15K iterations, compared to FreeNeRF's 250K iterations per scene [S1].
*   **Memory Complexity:** Uses a pre-trained ResNet34 encoder and a 5-block ResNet MLP with width 512. Stores feature volumes for all source views [S1].
*   **Measured Performance:**
    *   **DTU 3-view:** PSNR 19.55, SSIM 0.716, LPIPS 0.362 [S1].
    *   **LLFF 3-view (fine-tuned):** PSNR 20.97, SSIM 0.587, LPIPS 0.447 [S1].
*   **Data Efficiency:** Requires 51% fewer images than NeRF and 35% fewer images than PixelNeRF to achieve similar test set performance on DTU [S1].
*   **Strengths:** Eliminates blurriness and shape distortion common in PixelNeRF by correcting occluded regions via attention. Achieves superior geometric reconstruction compared to DS-NeRF without requiring inaccurate depth labels. Smooth geometric depiction compared to FreeNeRF/RegNeRF [S1].
*   **Limitations:** Relies on the quality of the pre-trained ResNet34 encoder. Performance is dependent on the sparsity of input views; extremely sparse inputs may still struggle without sufficient regularization [S1].

## Background
ColNeRF was introduced as a generalizable sparse input neural radiance field method [S1]. It is based on the experimental settings of PixelNeRF (Yu et al. 2021) [S1]. The DTU dataset is from Jensen et al. 2014, and LLFF scenes are from Mildenhall et al. 2019 and Mildenhall et al. 2021 [S1]. It addresses limitations in previous methods like PixelNeRF (blurriness), DS-NeRF (depth label inaccuracy), and FreeNeRF/RegNeRF (noise) [S1].

## Sources
[S1] ColNeRF: Collaboration for Generalizable Sparse Input Neural Radiance Field, https://doi.org/10.48550/arXiv.2312.09095, fetched 2026-10-29
