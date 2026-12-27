# NeO 360

Also called: Neural Fields for Sparse View Synthesis of Outdoor Scenes

## Overview
NeO 360 is a generalizable neural field method designed for few-shot novel view synthesis of unbounded, 360-degree outdoor scenes [S1]. Unlike standard NeRF which optimizes a latent code per scene, NeO 360 operates in a zero-shot manner, taking one or a few input images to render novel viewpoints without inference-time GAN inversion or per-scene latent optimization [S1]. It distinguishes itself by combining image-conditional tri-planar global features with local residual features, enabling strong scene priors for sparse view inputs [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $V$ source images (typically 1, 3, or 5) with known camera poses [S1].
*   **Outputs:** RGB color $\mathbf{c}$ and volume density $\sigma$ for sampled points along rays [S1].

**Data Structures:**
1.  **Encoder Feature Map ($F_I$):** Output of the ResNet32 encoder, dimensions $512 \times H/2 \times W/2$ [S1].
2.  **3D Feature Volume ($V_F$):** Volumetric projection of $F_I$, dimensions $K \times K \times K \times 512$ [S1].
3.  **Depth-Encoded Volume ($V_Z$):** Output of depth-encoding MLP, dimensions $K \times K \times K \times 512$ [S1].
4.  **Tri-Planar Features ($S$):** Three 2D feature maps, each $128 \times 120 \times 160$ (spatial) $\times 128$ (channels) [S1].
5.  **Rendering MLP:** Comprises 4 shared fully-connected layers (hidden dim 128), followed by a density output layer and two dedicated color output layers (hidden dim 128) [S1].

**Algorithm Steps:**

1.  **Encoder Feature Extraction:**
    Extract features from the initial convolutional layer and layers 1–3 of a pre-trained ResNet32 [S1]. Upsample all to spatial resolution $H/2 \times W/2$ and concatenate along the channel dimension to form $F_I$ ($512 \times H/2 \times W/2$) [S1].

2.  **Volumetric Projection:**
    Back-project $F_I$ along every ray into a world grid $V$ to create the 3D feature volume $V_F$ with dimensions $K \times K \times K \times 512$ [S1].

3.  **Depth Encoding:**
    Pass $V_F$ through a 2-layer MLP (hidden dim 512) to learn the depth of each feature, outputting $V_Z$ ($K \times K \times K \times 512$) [S1].

4.  **Feature Aggregation (Tri-Planar Construction):**
    Use three separate 2-layer MLPs (hidden dim 512) to output learned weights $w_{xy}, w_{xz}, w_{yz}$, each of size $K \times K \times K \times 1$ [S1].
    Apply softmax and sum over the $z, y,$ and $x$ dimensions respectively to obtain three 2D feature maps of size $K \times K \times 512$ [S1].

5.  **2D Convolutional Refinement:**
    Transform the planar features to spatial resolution $H/2 \times W/2$ and channel dimension 128 using a series of convolutions and upsampling [S1]:
    *   Conv 1: $512 \to 256$ channels, kernel 3, stride 2, padding 1, followed by BatchNorm and ReLU.
    *   Conv 2: $256 \to 128$ channels, kernel 3, stride 2, padding 1, followed by BatchNorm and ReLU.
    *   Conv 3: $128 \to 128$ channels, kernel 3, stride 2, padding 1, followed by BatchNorm and ReLU.
    *   Upsample by scale 2.
    *   Conv 4: $128 \to 128$ channels, kernel 3, stride 1, padding 1, followed by BatchNorm and ReLU.
    *   Upsample to $H/2 \times W/2$.
    *   Conv 5: $128 \to 128$ channels, kernel 3, stride 1, padding 1, followed by BatchNorm and ReLU.
    The output of the convolutional block is the tri-planar feature set $S$ [S1].

6.  **Tri-Planar and Residual Sampling:**
    For a 3D point $\mathbf{x}$:
    *   Project $\mathbf{x}$ onto the three planes (absolute $xy, xz, yz$ coordinates) [S1].
    *   Concatenate and sum over the channel dimension to retrieve tri-planar feature $\mathbf{f}_{tp}$ ($N \times 128$) [S1].
    *   Sample into $F_I$ to get residual local feature $\mathbf{f}_r$ ($N \times 512$) [S1].

7.  **Rendering MLP Forward Pass:**
    *   Apply hierarchical positional encoding $\gamma(\cdot)$ to position $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S1].
    *   Concatenate positions $\mathbf{x}$, $\mathbf{f}_{tp}$, and $\mathbf{f}_r$ as input to the first layer of the Rendering MLP [S1].
    *   Supply the conditioning feature (from the encoder) as a skip connection to the third layer [S1].
    *   If multiple images are input, mean pool features along the viewing dimension in the fourth MLP layer [S1].
    *   The first 4 layers output features of size $N \times 128$ [S1].
    *   **Density:** A final density MLP outputs 1 channel value for each point [S1].
    *   **Color:** Two additional dedicated MLP layers (hidden dim 128) output 3-channel color $\mathbf{c}$, conditioned on $\gamma(\mathbf{d})$ and the output of the fourth MLP layer [S1].

8.  **Ray Sampling:**
    Scale dataset so cameras lie inside a unit hemisphere [S1]. Use near plane $0.02$ and far plane $3.0$ [S1]. Sample 64 coarse and 64 fine samples per ray [S1].

9.  **Background Modeling:**
    Sample two different sets of points for near and far background MLPs based on the intersection between the ray origin and the unit sphere [S1].

10. **Rendering Equation:**
    Composite color using:
    $$
    \mathbf{c} = \sum_i w^b_i \mathbf{c}^b_i + \sum_i w^{nb}_i \mathbf{c}^{nb}_i + \sum_i w^o_i\mathbf{c}^o_i
    $$
    where $b$ denotes background, $nb$ denotes near-background, and $o$ denotes object/foreground [S1].

11. **Regularization Loss:**
    Apply regularization to encourage sparse weights for near and far background MLPs:
    $$
    \mathcal{L}_{\mathrm{reg}}(s, w)=\sum _{i=0}^{N-1} \sum _{j=0}^{N-1} w_i w_j\left|\frac {s_i+s_{i+1}}{2}-\frac {s_j+s_{j+1}}{2}\right| +\frac {1}{3} \sum _{i=0}^{N-1} w_i^2 (s_{i+1}-s_i)
    $$
    where $s$ represents samples and $w$ represents weights [S1].

**Training Procedure:**
1.  **Phase 1:** Sample 3 source images from training scenes [S1]. Sample 20 random destination views [S1]. Sample 1000 rays from these views [S1]. Decode color and density [S1]. Optimize using MSE loss on predicted color and target pixels, plus $\mathcal{L}_{\mathrm{reg}}$ [S1].
2.  **Phase 2:** Select a single destination view [S1]. Sample $40 \times 40$ patches of target RGB [S1]. Train using perceptual similarity loss with $\lambda=0.3$ [S1]. Enforce only after 30 epochs [S1].
3.  **Optimization:** Optimize for 100 epochs total [S1]. Use Adam optimizer [S1]. Initial LR $5.0 \times 10^{-4}$ [S1]. Ramp-up from $5.0 \times 10^{-5}$ to $5.0 \times 10^{-4}$, then exponential decrease to final LR $5.0 \times 10^{-6}$ [S1].
4.  **Optional Fine-Tuning:** Freeze encoder $E$ [S1]. Optimize only the tri-planar network using source views (1, 3, or 5) with LR $5.0 \times 10^{-6}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(x, L):
    """Hierarchical positional encoding [G]."""
    freq_bands = [2.0 ** i for i in range(L)]
    encoded = []
    for p in x:
        for f in freq_bands:
            encoded.extend([math.sin(f * p), math.cos(f * p)])
    return encoded

def linear_layer(input_dim, output_dim, weight, bias):
    return [sum(w * x for w, x in zip(row, inp)) + b for row, inp, b in zip(weight, input_dim, bias)]

class NeO360:
    def __init__(self, K=64, H=240, W=320):
        self.K = K
        self.H, self.W = H, W
        # Depth Encoding MLP (2 layers, hidden 512) [S1]
        self.depth_mlp = LinearMLP(512, 512, 512)
        # Feature Aggregation MLPs (3 planes, 2 layers, hidden 512) [S1]
        self.weight_mlp_xy = LinearMLP(512, 512, 1)
        self.weight_mlp_xz = LinearMLP(512, 512, 1)
        self.weight_mlp_yz = LinearMLP(512, 512, 1)
        # 2D Convolutional Blocks [S1]
        self.conv_block = ConvBlock()
        # Rendering MLP: 4 shared layers, 1 density layer, 2 color layers [S1]
        self.shared_mlp = LinearMLP(3 + 128 + 512, 128, 128, 128, 128)
        self.density_mlp = LinearMLP(128, 1)
        self.color_mlp = LinearMLP(128 + 27, 128, 3)
        # Background MLPs [S1]
        self.near_mlp = LinearMLP(128, 128, 1)
        self.far_mlp = LinearMLP(128, 128, 1)

    def forward(self, source_images, ray_origins, ray_directions, conditioning_features):
        # 1. Encoder [S1]
        FI = self.encoder(source_images) # B x 512 x H/2 x W/2

        # 2. Volumetric Projection [S1]
        VF = back_project(FI, self.K) # B x K x K x K x 512

        # 3. Depth Encoding [S1]
        VZ = self.depth_mlp(VF) # B x K x K x K x 512

        # 4. Feature Aggregation [S1]
        W_xy = self.weight_mlp_xy(VZ)
        W_xz = self.weight_mlp_xz(VZ)
        W_yz = self.weight_mlp_yz(VZ)
        P_xy = softmax(W_xy, dim=2).sum(dim=2) # B x K x K x 512
        P_xz = softmax(W_xz, dim=1).sum(dim=1) # B x K x K x 512
        P_yz = softmax(W_yz, dim=0).sum(dim=0) # B x K x K x 512

        # 5. 2D Convolution [S1]
        S_xy = self.conv_block(P_xy)
        S_xz = self.conv_block(P_xz)
        S_yz = self.conv_block(P_yz) # Each: B x 128 x H/2 x W/2

        # 6. Sampling [S1]
        ftp = sample_triplanar(S_xy, S_xz, S_yz, ray_origins) # N x 128
        fr = sample_residual(FI, ray_origins) # N x 512

        # 7. Rendering MLP [S1]
        x_enc = positional_encoding(ray_origins, 10) # N x 63
        d_enc = positional_encoding(ray_directions, 4) # N x 27

        input_features = concat([ray_origins, ftp, fr], dim=1) # N x (3+128+512)
        h = self.shared_mlp(input_features) # N x 128

        # Skip connection to 3rd layer & mean pooling in 4th layer handled by architecture design [G]
        # First 4 layers output h (N x 128) [S1]

        # Density [S1]
        sigma = self.density_mlp(h) # N x 1

        # Color [S1]
        color_input = concat([h, d_enc], dim=1) # N x 155
        color = self.color_mlp(color_input) # N x 3

        # Background Modeling [S1]
        bg_features = h
        near_sigma = self.near_mlp(bg_features)
        far_sigma = self.far_mlp(bg_features)

        return color, sigma, near_sigma, far_sigma
```

## Operating characteristics
*   **Performance:** On the NeRDS 360 dataset (Single Map, 3 views, zero-shot), NeO 360 achieves PSNR 19.35, SSIM 0.59, LPIPS 0.50 [S1]. It outperforms PixelNeRF and MVSNeRF in zero-shot and fine-tuning scenarios [S1].
*   **Strengths:** Zero-shot generalization to novel scenes; effective combination of local and global features; handles unbounded 360-degree scenes [S1].
*   **Limitations:** Larger model size than NeRF; naive use of triplanes without generative losses hurts performance; pooling strategy timing is critical (mean pool in 4th MLP layer, not earlier) [S1].

## Background
NeO 360 was introduced in 2023 as a generalizable extension to NeRF for unbounded 360-degree scenes [S1]. It was developed to address the challenges of few-shot novel view synthesis in outdoor environments, leveraging a large-scale dataset called NeRDS 360 [S1]. The method builds on the principles of generalizable NeRF variants like PixelNeRF but introduces image-conditional tri-planar representations and local residual features to improve zero-shot performance [S1].

## Sources

[S1] NeO 360: Neural Fields for Sparse View Synthesis of Outdoor Scenes, https://doi.org/10.1109/iccv51070.2023.00843, fetched 2026-10-26
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
